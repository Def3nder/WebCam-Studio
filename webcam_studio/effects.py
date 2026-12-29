"""Background, lighting and overlay effects. All images are RGB."""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .framing import manual_crop

FONT_DIR = Path("C:/Windows/Fonts")


# --- background -------------------------------------------------------------

def to_rgb_float(frame_bgr: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return rgb.astype(np.float32) * np.float32(1.0 / 255.0)


def blurred_background(frame_bgr: np.ndarray, alpha: np.ndarray, strength: int) -> np.ndarray:
    """The scene blurred without letting the person bleed into it, as a small RGB uint8 image.

    Normalized convolution: blur (frame * background-mask) and divide by the blurred mask, so the
    area behind the person is filled from its surroundings. A blurred picture has no fine detail, so
    an eighth (weak blur: a quarter) of the size is enough; the caller enlarges it once, to the output.
    The mask may have any size.
    """
    h, w = frame_bgr.shape[:2]
    shrink = 8 if strength >= 12 else 4
    size = max(w // shrink, 1), max(h // shrink, 1)
    sigma = max(strength, 1) / shrink
    small = cv2.cvtColor(cv2.resize(frame_bgr, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    room = 1.0 - cv2.resize(alpha, size, interpolation=cv2.INTER_AREA)
    num = cv2.GaussianBlur(cv2.multiply(small, cv2.merge([room] * 3), dtype=cv2.CV_32F), (0, 0), sigma)
    den = cv2.GaussianBlur(room, (0, 0), sigma)
    blurred = cv2.convertScaleAbs(cv2.divide(num, cv2.merge([den] * 3)))
    # Deep inside the person there is no background nearby; a plain average keeps those pixels sane.
    reach = 2 * int(np.ceil(2 * sigma)) + 1
    cv2.copyTo(cv2.blur(small, (reach, reach)), cv2.compare(den, 0.05, cv2.CMP_LE), blurred)
    return blurred


def soft_blur(image: np.ndarray, strength: int) -> np.ndarray:
    """Plain blur matching blurred_background's look (same quarter-size scale and sigma)."""
    h, w = image.shape[:2]
    small = cv2.resize(image, (max(w // 4, 1), max(h // 4, 1)), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), max(strength, 1) / 4.0)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


class ImageBackground:
    """Background picture, cut to the chosen part, scaled to the requested size and optionally blurred.

    The picture is static, so the result is computed once and reused until the
    file, size, framing or blur strength changes.
    """

    def __init__(self):
        self._path: str | None = None
        self._source: np.ndarray | None = None
        self._key: tuple | None = None
        self._image: np.ndarray | None = None
        self.source_size: tuple[int, int] | None = None  # (width, height) of the loaded picture

    def get(self, path: Path, width: int, height: int, blur: int = 0, zoom: float = 1.0, cx: float = 0.5,
            cy: float = 0.5, shift: tuple[float, float] = (0.0, 0.0)) -> np.ndarray | None:
        """shift moves the chosen part, in widths and heights of that part, as far as the picture reaches."""
        if self._path != str(path):
            self._path, self._key = str(path), None
            bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
            self._source = None if bgr is None else cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            self.source_size = None if bgr is None else (bgr.shape[1], bgr.shape[0])
        if self._source is None:
            return None
        (W, H), aspect = self.source_size, width / height
        _, _, w, h = manual_crop(W, H, aspect, zoom, cx, cy)
        x, y, w, h = manual_crop(W, H, aspect, zoom, cx + shift[0] * w / W, cy + shift[1] * h / H)
        x, y, w, h = int(round(x)), int(round(y)), int(round(w)), int(round(h))
        key = (width, height, blur, x, y, w, h)  # whole pixels: a resting picture is computed only once
        if self._key != key:
            part = self._source[y:y + h, x:x + w]
            shrinking = part.shape[1] > width
            image = cv2.resize(part, (width, height), interpolation=cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR)
            if blur > 0:
                image = soft_blur(image, blur)
            self._key, self._image = key, image
        return self._image


def composite(foreground: np.ndarray, background: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Per-pixel mix: alpha * foreground + (1 - alpha) * background (multi-threaded in OpenCV)."""
    return cv2.blendLinear(foreground, background, alpha, 1.0 - alpha)


# --- lighting ---------------------------------------------------------------

class LightEnhancer:
    """Brighten a dark person towards a target brightness with a smoothed gamma curve."""

    def __init__(self):
        self.gamma = 1.0

    def update(self, frame_bgr: np.ndarray, alpha: np.ndarray, target: float, strength: float) -> None:
        """Meter the whole person even when only a crop will be rendered."""
        small_fg = to_rgb_float(frame_bgr[::8, ::8])
        person = cv2.resize(alpha, (small_fg.shape[1], small_fg.shape[0]), interpolation=cv2.INTER_LINEAR) > 0.5
        if person.sum() > 50:
            luma = small_fg[..., 0] * 0.299 + small_fg[..., 1] * 0.587 + small_fg[..., 2] * 0.114
            mean = float(np.clip(luma[person].mean(), 0.02, 0.98))
            wanted = np.log(np.clip(target, 0.05, 0.95)) / np.log(mean)
            wanted = float(np.clip(wanted, 0.45, 1.0))  # only brighten, never darken
            wanted = 1.0 + (wanted - 1.0) * float(np.clip(strength, 0.0, 1.0))
            self.gamma += (wanted - self.gamma) * 0.05  # slow, flicker-free adaptation

    def apply(self, frame_bgr: np.ndarray) -> np.ndarray:
        """The frame as brightened RGB uint8."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        if abs(self.gamma - 1.0) < 0.01:
            return rgb
        # The camera has only 256 possible channel values. Apply gamma once per value.
        levels = np.arange(256, dtype=np.float32) * np.float32(1.0 / 255.0)
        table = np.rint(cv2.pow(levels, self.gamma).ravel() * 255.0).astype(np.uint8)
        return cv2.LUT(rgb, table)


# --- overlays ---------------------------------------------------------------

def blend_rgba(dst: np.ndarray, rgba: np.ndarray, x: int, y: int, opacity: float = 1.0) -> None:
    """Alpha-blend an RGBA uint8 image onto an RGB uint8 image in place."""
    h, w = rgba.shape[:2]
    H, W = dst.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if x0 >= x1 or y0 >= y1:
        return
    patch = rgba[y0 - y:y1 - y, x0 - x:x1 - x].astype(np.float32)
    a = patch[..., 3:4] * (opacity / 255.0)
    mixed = dst[y0:y1, x0:x1].astype(np.float32)
    mixed += a * (patch[..., :3] - mixed)
    dst[y0:y1, x0:x1] = (mixed + 0.5).astype(np.uint8)


def place(cx: float, cy: float, w: int, h: int, W: int, H: int) -> tuple[int, int]:
    """Top-left corner for an item of size w x h centred at (cx, cy) (fractions of W x H), kept inside the frame."""
    x = int(round(cx * W - w / 2))
    y = int(round(cy * H - h / 2))
    return min(max(x, 0), max(W - w, 0)), min(max(y, 0), max(H - h, 0))


class Logo:
    def __init__(self):
        self._key = None
        self._rgba: np.ndarray | None = None

    def get(self, path: Path, out_width: int, fraction: float) -> np.ndarray | None:
        key = (str(path), out_width, fraction)
        if self._key != key:
            self._key = key
            self._rgba = None
            if path.is_file():
                img = Image.open(path).convert("RGBA")
                width = max(int(out_width * fraction), 8)
                height = max(int(img.height * width / img.width), 1)
                self._rgba = np.array(img.resize((width, height), Image.LANCZOS))
        return self._rgba


class NameTag:
    def __init__(self):
        self._key = None
        self._rgba: np.ndarray | None = None

    def get(self, name: str, title: str, out_height: int) -> np.ndarray:
        key = (name, title, out_height)
        if self._key != key:
            self._key = key
            self._rgba = self._render(name, title, out_height)
        return self._rgba

    @staticmethod
    def _font(names: list[str], size: int) -> ImageFont.ImageFont:
        for n in names:
            path = FONT_DIR / n
            if path.exists():
                return ImageFont.truetype(str(path), size)
        return ImageFont.load_default()

    def _render(self, name: str, title: str, out_height: int) -> np.ndarray:
        name_font = self._font(["segoeuib.ttf", "arialbd.ttf"], max(out_height // 22, 12))
        title_font = self._font(["segoeui.ttf", "arial.ttf"], max(out_height // 34, 10))
        pad = max(out_height // 60, 6)
        bar = max(out_height // 160, 3)
        probe = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
        nb = probe.textbbox((0, 0), name, font=name_font)
        tb = probe.textbbox((0, 0), title, font=title_font) if title else (0, 0, 0, 0)
        width = max(nb[2], tb[2]) + 3 * pad + bar
        height = (nb[3] - nb[1]) + ((tb[3] - tb[1]) + pad // 2 if title else 0) + 2 * pad
        img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        draw.rounded_rectangle((0, 0, width - 1, height - 1), radius=pad, fill=(20, 24, 32, 200))
        draw.rectangle((pad // 2, pad, pad // 2 + bar, height - pad), fill=(64, 156, 255, 255))
        x = pad + bar + pad // 2
        draw.text((x, pad - nb[1]), name, font=name_font, fill=(255, 255, 255, 255))
        if title:
            ty = pad + (nb[3] - nb[1]) + pad // 2 - tb[1]
            draw.text((x, ty), title, font=title_font, fill=(200, 208, 220, 255))
        return np.array(img)
