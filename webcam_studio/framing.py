"""Auto-zoom on head and shoulders, driven by the person mask.

Principle:
1. Find the bounding box of the person in the alpha mask.
2. Derive a crop: its height shrinks with the zoom setting and is anchored
   just above the top of the head; it is centred horizontally on the person
   and keeps the output aspect ratio.
3. Only move the target when the person leaves a dead zone, so small
   movements do not cause camera motion.
4. Follow the target with a moving average for smooth panning and zooming.
"""
from collections import deque

import cv2
import numpy as np


def person_box(alpha: np.ndarray, threshold: float = 0.5) -> tuple[int, int, int, int] | None:
    """Return (x0, y0, x1, y1) of the largest connected person region, in mask coordinates.

    Using only the largest region keeps the frame on you when someone else
    walks through the background.
    """
    fg = (alpha > threshold).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    if count < 2:
        return None
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h, area = stats[largest]
    if area < 0.01 * fg.size:
        return None
    return int(x), int(y), int(x + w), int(y + h)


def window_for_speed(speed: int) -> int:
    """Number of frames to average: low speed = long window = slow, smooth motion."""
    speed = int(np.clip(speed, 0, 100))
    return max(1, int(round(2 + (100 - speed) ** 1.5 / 10)))  # 100 -> 2, 40 -> ~48, 0 -> 102


MAX_VIEW_ZOOM = 4.0


def manual_crop(W: int, H: int, out_aspect: float, zoom: float, cx: float, cy: float) -> tuple[float, ...]:
    """The part (x, y, w, h) of a W×H frame chosen by hand: `zoom` times closer, centred at the fractions
    (cx, cy) as far as the frame allows. Keeps the output aspect ratio."""
    base_w = min(float(W), H * out_aspect)
    zoom = float(np.clip(zoom, 1.0, MAX_VIEW_ZOOM))
    w, h = base_w / zoom, base_w / out_aspect / zoom
    x = float(np.clip(cx * W - w / 2, 0.0, W - w))
    y = float(np.clip(cy * H - h / 2, 0.0, H - h))
    return x, y, w, h


class AutoZoom:
    def __init__(self):
        self.target: np.ndarray | None = None
        self.history: deque[np.ndarray] = deque()

    def reset(self) -> None:
        self.target = None
        self.history.clear()

    def start_at(self, crop, speed: int) -> None:
        """Glide from this crop to the person instead of jumping there."""
        self.target = np.array(crop, dtype=np.float64)
        self.history = deque([self.target] * window_for_speed(speed))

    def target_crop(self, box, W: int, H: int, out_aspect: float, zoom: int) -> np.ndarray:
        x0, y0, x1, y1 = box
        zoom = float(np.clip(zoom, 0, 100))
        bottom = y1
        # Crop height: 100% of the person's extent at zoom 0, about half at zoom 100.
        crop_h = bottom * 100.0 / (zoom + 100.0)
        # Head room: keep a share of the space above the head (less with more zoom).
        top = y0 * min(zoom, 50.0) / 50.0
        top = max(0.0, top - 0.08 * crop_h)  # a little air above the hair
        crop_h = min(crop_h, H - top)
        crop_w = crop_h * out_aspect
        if crop_w > W:
            crop_w = W
            crop_h = W / out_aspect
        cx = (x0 + x1) / 2.0
        left = float(np.clip(cx - crop_w / 2.0, 0.0, W - crop_w))
        top = float(np.clip(top, 0.0, H - crop_h))
        return np.array([left, top, crop_w, crop_h], dtype=np.float64)

    def update(self, alpha: np.ndarray, W: int, H: int, out_aspect: float, zoom: int, speed: int) -> np.ndarray:
        """alpha may be a downscaled mask; returns crop (x, y, w, h) in full-frame pixels."""
        scale_x, scale_y = W / alpha.shape[1], H / alpha.shape[0]
        box = person_box(alpha)
        full = np.array([0.0, 0.0, float(W), float(H)])
        if box is None:
            new_target = full if self.target is None else self.target
        else:
            box = (box[0] * scale_x, box[1] * scale_y, box[2] * scale_x, box[3] * scale_y)
            candidate = self.target_crop(box, W, H, out_aspect, zoom)
            new_target = candidate if self._outside_dead_zone(candidate) else self.target
        self.target = new_target

        window = window_for_speed(speed)
        self.history.append(self.target)
        while len(self.history) > window:
            self.history.popleft()
        return np.mean(self.history, axis=0)

    def _outside_dead_zone(self, candidate: np.ndarray) -> bool:
        if self.target is None:
            return True
        cx_old = self.target[0] + self.target[2] / 2
        cy_old = self.target[1] + self.target[3] / 2
        cx_new = candidate[0] + candidate[2] / 2
        cy_new = candidate[1] + candidate[3] / 2
        moved = abs(cx_new - cx_old) > self.target[2] / 7 or abs(cy_new - cy_old) > self.target[3] / 10
        resized = abs(candidate[2] - self.target[2]) > 0.12 * self.target[2]
        return bool(moved or resized)
