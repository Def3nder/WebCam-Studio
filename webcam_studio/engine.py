"""Processing: the per-frame pipeline and the Studio that runs it on camera, AI and render threads."""
import queue
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

from .cameras import FrameGrabber
from .config import Config
from .effects import ImageBackground, LightEnhancer, Logo, NameTag, blend_rgba, blurred_background, composite, place, \
    to_rgb_float
from .framing import AutoZoom
from .matting import Matting


class Pipeline:
    """Turns one camera frame into one output frame. Reads its settings from the shared Config on every frame,
    so changes made in the settings window take effect immediately."""

    def __init__(self, config: Config):
        self.config = config
        self.matting = Matting(config.resolve(config.model_path), config.dml_device_id, config.downsample_ratio)
        self.light = LightEnhancer()
        self.zoom = AutoZoom()
        self.background_image = ImageBackground()
        self.logo = Logo()
        self.nametag = NameTag()
        # Where logo and name tag were drawn in the last output frame (x, y, w, h), for dragging them.
        self.overlay_boxes: dict[str, tuple[int, int, int, int]] = {}

    def set_device(self, device_id: int) -> None:
        """Run the AI on another graphics adapter (replaces the model session)."""
        self.matting = Matting(self.config.resolve(self.config.model_path), device_id, self.config.downsample_ratio)

    def reset_motion(self) -> None:
        """Forget the model's memory of earlier frames and the zoom position (after a camera or mirror change)."""
        self.matting.reset()
        self.zoom.reset()

    def process(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Matting and rendering in one step (used for single images)."""
        frame_bgr = self.prepare(frame_bgr)
        return self.render(frame_bgr, self.matte(frame_bgr))

    def prepare(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Mirror the camera image if requested. Only the camera image is flipped: the background
        picture, logo and name tag are added later and stay as they are."""
        return cv2.flip(frame_bgr, 1) if self.config.mirror else frame_bgr

    def matte(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Person mask at the reduced matting resolution (like VCam, which matts at 180-360 px height)."""
        H, W = frame_bgr.shape[:2]
        mh = self.config.matting_height
        if 0 < mh < H:
            mw = max(2, int(round(W * mh / H / 2)) * 2)
            frame_bgr = cv2.resize(frame_bgr, (mw, mh), interpolation=cv2.INTER_AREA)
        return self.matting(frame_bgr)

    def render(self, frame_bgr: np.ndarray, small_alpha: np.ndarray) -> np.ndarray:
        """Return the finished output frame as RGB uint8. The person itself stays at full camera resolution."""
        c = self.config
        H, W = frame_bgr.shape[:2]
        alpha = small_alpha
        if alpha.shape != (H, W):
            alpha = cv2.resize(alpha, (W, H), interpolation=cv2.INTER_LINEAR)

        if c.light:
            self.light.update(frame_bgr, alpha, c.light_target, c.light_strength)

        out_size = (c.output_width, c.output_height)
        out_w, out_h = out_size
        view = None  # camera -> output transform of the auto-zoom
        if c.autozoom:
            x, y, w, h = self.zoom.update(small_alpha, W, H, out_w / out_h, c.autozoom_zoom, c.autozoom_speed)
            view = np.array([[out_w / w, 0, -x * out_w / w], [0, out_h / h, -y * out_h / h]], dtype=np.float32)

        # The active background is the picture (mode "image") or the camera's own room; blur applies to either.
        blur = c.blur_strength if c.background_blur else 0
        picture = None
        if c.background_mode == "image" and c.background_image:
            # A static picture is laid out at output size when only the person is zoomed.
            size = (out_w, out_h) if not c.autozoom_background_image else (W, H)
            picture = self.background_image.get(c.resolve(c.background_image), *size, blur=blur)

        static_picture = picture is not None and not c.autozoom_background_image
        if view is not None and (picture is not None or not blur):
            # Keep a pixel of padding for bilinear sampling. Camera blur needs the full scene.
            left, top = max(0, int(x) - 1), max(0, int(y) - 1)
            right, bottom = int(np.ceil(x + w)) + 1, int(np.ceil(y + h)) + 1
            crop = np.s_[top:bottom, left:right]
            frame_bgr = frame_bgr[crop]
            alpha = alpha[crop]
            if picture is not None and not static_picture:
                picture = picture[crop]
            # Translate the crop origin without rounding the sub-pixel zoom position.
            view[:, 2] += view[:, :2] @ np.array([left, top], dtype=np.float32)

        foreground = self.light.apply(frame_bgr) if c.light else to_rgb_float(frame_bgr)
        if static_picture:
            # Zoom only the person: transform person and mask, then lay them over the unzoomed picture.
            image = composite(self._to_output(foreground, view, out_size), picture,
                              self._to_output(alpha, view, out_size))
        else:
            background = picture
            if background is None and blur:
                background = blurred_background(frame_bgr, alpha, blur)
            if background is None and c.light:
                background = to_rgb_float(frame_bgr)
            image = composite(foreground, background, alpha) if background is not None else foreground
            image = self._to_output(image, view, out_size)

        image = np.ascontiguousarray(image)
        boxes: dict[str, tuple[int, int, int, int]] = {}
        if c.logo and c.logo_image:
            rgba = self.logo.get(c.resolve(c.logo_image), out_w, c.logo_width)
            if rgba is not None:
                x, y = place(c.logo_x, c.logo_y, rgba.shape[1], rgba.shape[0], out_w, out_h)
                blend_rgba(image, rgba, x, y, c.logo_opacity)
                boxes["logo"] = (x, y, rgba.shape[1], rgba.shape[0])
        if c.nametag:
            rgba = self.nametag.get(c.nametag_name, c.nametag_title, out_h)
            x, y = place(c.nametag_x, c.nametag_y, rgba.shape[1], rgba.shape[0], out_w, out_h)
            blend_rgba(image, rgba, x, y)
            boxes["nametag"] = (x, y, rgba.shape[1], rgba.shape[0])
        self.overlay_boxes = boxes

        return cv2.convertScaleAbs(image, alpha=255.0)  # saturating float -> uint8

    @staticmethod
    def _to_output(image: np.ndarray, view: np.ndarray | None, out_size: tuple[int, int]) -> np.ndarray:
        """Map a camera-sized image to the output: crop and scale for auto-zoom, else plain resize."""
        if view is not None:
            # Sub-pixel crop and scale in one step for smooth motion.
            return cv2.warpAffine(image, view, out_size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        if image.shape[1::-1] != out_size:
            return cv2.resize(image, out_size, interpolation=cv2.INTER_AREA)
        return image


@dataclass
class Status:
    output_fps: float = 0.0
    camera_fps: float = 0.0
    camera_ok: bool = False
    camera_size: str = ""
    message: str = ""


class Studio:
    """Runs the pipeline continuously and sends the result to the virtual camera.

    Three overlapping threads: the camera thread keeps the newest frame, the AI
    thread computes the mask for it, and the render thread composes the output.
    ONNX Runtime and OpenCV release the GIL, so the stages run in parallel.
    The camera can be switched while running.
    """

    def __init__(self, config: Config):
        self.config = config
        self.pipeline = Pipeline(config)
        self.status = Status()
        self.latest_output: np.ndarray | None = None
        self.virtual_cam = None
        self.virtual_cam_error = ""
        self._virtual_format: tuple[int, int, float] | None = None
        self._camera_lock = threading.Lock()
        self._grabber: FrameGrabber | None = None
        self._matted: queue.Queue = queue.Queue(maxsize=1)
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []

    @property
    def ai_on_gpu(self) -> bool:
        return self.pipeline.matting.provider == "DmlExecutionProvider"

    def start(self) -> None:
        self.reopen_camera()
        self._configure_output(self.config.output_width, self.config.output_height, self.config.fps)
        for target, name in ((self._matte_loop, "matting"), (self._render_loop, "render")):
            thread = threading.Thread(target=target, name=name, daemon=True)
            thread.start()
            self._threads.append(thread)

    def _configure_output(self, width: int, height: int, fps: float) -> None:
        """Only the render thread changes the virtual camera once streaming starts."""
        if not self.config.virtual_camera or self._virtual_format == (width, height, fps):
            return
        import pyvirtualcam
        if self.virtual_cam is not None:
            self.virtual_cam.close()
            self.virtual_cam = None
        self._virtual_format = (width, height, fps)
        self.virtual_cam_error = ""
        try:
            self.virtual_cam = pyvirtualcam.Camera(width, height, fps, fmt=pyvirtualcam.PixelFormat.RGB, backend="obs")
        except (RuntimeError, ValueError) as error:
            self.virtual_cam_error = str(error)

    def set_camera(self, index: int) -> None:
        """Switch to another camera while running."""
        self.config.camera_index = index
        self.reopen_camera()

    def stop(self) -> None:
        self._stop.set()
        for thread in self._threads:
            thread.join(timeout=2.0)
        with self._camera_lock:
            self._close_camera()
        if self.virtual_cam is not None:
            self.virtual_cam.close()
            self.virtual_cam = None

    # --- camera -------------------------------------------------------------

    def reopen_camera(self) -> None:
        """Apply the latest camera choice and resolution, including rapid GUI changes."""
        with self._camera_lock:
            if self._stop.is_set():
                return
            self._close_camera()
            self.status.camera_ok = False
            self._grabber = FrameGrabber(self.config.camera_index, self.config.camera_width, self.config.camera_height,
                                         self.config.fps, self.config.camera_backend)
            self.status.message = ""

    def _close_camera(self) -> None:
        if self._grabber is not None:
            self._grabber.stop()
            self._grabber = None

    # --- worker threads -----------------------------------------------------

    def _matte_loop(self) -> None:
        seq, grabber = 0, None
        while not self._stop.is_set():
            current = self._grabber
            if current is None:
                time.sleep(0.1)
                continue
            if current is not grabber:  # camera was switched
                grabber, seq = current, 0
                self.pipeline.matting.reset()
            got = grabber.next_frame(seq, timeout=1.0)
            if grabber is not self._grabber or self._stop.is_set():
                continue
            if got is None:
                self.status.camera_ok = False
                self.status.camera_fps = self.status.output_fps = 0.0
                self.status.message = grabber.message or "Die Kamera liefert keine Bilder."
                continue
            seq, frame = got
            if not self.status.camera_ok:
                self.status.camera_size = f"{frame.shape[1]} × {frame.shape[0]}"
            self.status.camera_ok, self.status.message = True, ""
            try:
                frame = self.pipeline.prepare(frame)
                result = (grabber, frame, self.pipeline.matte(frame))
            except Exception as error:  # noqa: BLE001 - keep running; show the problem in the window
                self.status.message = f"Fehler bei der KI: {error}"
                time.sleep(0.5)
                continue
            try:
                self._matted.put(result, timeout=1.0)
            except queue.Full:
                pass  # renderer is behind: drop this frame instead of adding delay

    def _render_loop(self) -> None:
        frames, started, camera_mark = 0, time.perf_counter(), 0
        last_camera = None
        last_size = None
        while not self._stop.is_set():
            try:
                source, frame, alpha = self._matted.get(timeout=0.5)
            except queue.Empty:
                continue
            if source is not self._grabber:
                continue
            size = (self.config.output_width, self.config.output_height)
            if source is not last_camera or size != last_size:
                self.pipeline.zoom.reset()
                last_camera, last_size = source, size
                frames, started, camera_mark = 0, time.perf_counter(), 0
            try:
                out = self.pipeline.render(frame, alpha)
            except Exception as error:  # noqa: BLE001 - keep running; show the problem in the window
                self.status.message = f"Fehler beim Zusammensetzen: {error}"
                continue
            self.latest_output = out
            self._configure_output(out.shape[1], out.shape[0], self.config.fps)
            if self.virtual_cam is not None:
                self.virtual_cam.send(out)
            frames += 1
            now = time.perf_counter()
            if now - started >= 1.0:  # current rates over the last second
                grabber = self._grabber
                read = grabber.frames_read if grabber is not None else 0
                self.status.output_fps = frames / (now - started)
                self.status.camera_fps = max(read - camera_mark, 0) / (now - started)
                frames, started, camera_mark = 0, now, read
