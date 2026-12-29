"""Processing: the per-frame pipeline and the Studio that runs it on camera, AI and render threads."""
import queue
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

from .cameras import FrameGrabber
from .config import PROJECT_DIR, Config
from .effects import ImageBackground, LightEnhancer, Logo, NameTag, blend_rgba, blurred_background, composite, place
from .framing import AutoZoom, manual_crop, person_box
from .matting import load_matting
from .models import Model, active_model

ROOM_FILE = PROJECT_DIR / "raumbild.png"  # not in config.json: it belongs to this computer's camera
ROOM_FRAMES = 20  # averaged for the picture of the empty room, against camera noise


class Pipeline:
    """Turns one camera frame into one output frame. Reads its settings from the shared Config on every frame,
    so changes made in the settings window take effect immediately."""

    def __init__(self, config: Config):
        self.config = config
        self.room: np.ndarray | None = None  # the empty room, unmirrored, for models that compare with it
        self._room_used: tuple | None = None  # what the model was last given
        self._loading = threading.Lock()
        self._loaded: tuple | None = None  # the running model and graphics card
        self.model_error = ""
        self.load_room()
        self.load_model()
        self.light = LightEnhancer()
        self.zoom = AutoZoom()
        self.background_image = ImageBackground()
        self.logo = Logo()
        self.nametag = NameTag()
        # Where logo and name tag were drawn in the last output frame (x, y, w, h), for dragging them.
        self.overlay_boxes: dict[str, tuple[int, int, int, int]] = {}
        self._crop = None  # last auto-zoom crop (x, y, w, h), kept while the picture is paused
        self._crop_zoom = 0
        self.frame_size: tuple[int, int] | None = None  # (width, height) of the last rendered camera frame
        # What the last output frame shows, as fractions (x, y, w, h) of the camera picture.
        self.visible = (0.0, 0.0, 1.0, 1.0)
        self._area = None  # hand-picked area the auto-zoom last worked in
        self._show_area_until = 0.0
        # How far the camera crop (automatic or by hand) moved the person, in output widths and heights.
        self.follow = (0.0, 0.0)

    def load_model(self) -> None:
        """Run the model for the current settings, files and room picture on the chosen graphics card.
        Does nothing if it is already running, so it can be called after any change."""
        c = self.config
        with self._loading:  # one after the other, so that the last choice wins
            model = active_model(c, self.room is not None)
            if (model, c.dml_device_id) == self._loaded:
                return
            error = ""
            try:
                matting = load_matting(model.path, c.dml_device_id, c.downsample_ratio)
            except Exception as problem:  # noqa: BLE001 - an unusable optional file must not stop the program
                error = f"{model.path.name} ist nicht nutzbar: {problem}"
                if self._loaded is not None:
                    self.model_error = error
                    return  # keep the model that is running
                model = Model(c.resolve(type(c).model_path))
                matting = load_matting(model.path, c.dml_device_id, c.downsample_ratio)
            matting.uses_room = matting.uses_room and model.uses_room
            self.matting, self._loaded, self.model_error = matting, (model, c.dml_device_id), error

    def load_room(self) -> None:
        self.room = None
        if ROOM_FILE.is_file():
            self.room = cv2.imdecode(np.fromfile(ROOM_FILE, np.uint8), cv2.IMREAD_COLOR)

    def set_room(self, room_bgr: np.ndarray | None) -> None:
        """Store or remove the picture of the empty room."""
        if room_bgr is None:
            ROOM_FILE.unlink(missing_ok=True)
        else:
            cv2.imencode(".png", room_bgr)[1].tofile(ROOM_FILE)
        self.room = room_bgr

    def _give_room(self, matting) -> None:
        room, mirror = self.room, self.config.mirror
        used = (matting, room, mirror)
        if self._room_used is None or any(a is not b for a, b in zip(used, self._room_used)):
            matting.set_room(cv2.flip(room, 1) if room is not None and mirror else room)
            self._room_used = used

    def reset_motion(self) -> None:
        """Forget the model's memory of earlier frames and the zoom position (after a camera or mirror change)."""
        self.matting.reset()
        self.zoom.reset()
        self._crop = None
        self._area = None
        self.follow = (0.0, 0.0)

    def show_area(self, seconds: float) -> None:
        """While the area is being picked by hand, show all of it; the auto-zoom resumes afterwards."""
        self._show_area_until = time.monotonic() + seconds

    def _auto_crop(self, alpha: np.ndarray, area: tuple[float, ...]) -> tuple[float, ...]:
        """Auto-zoom on the person inside the area; pixels of the camera frame."""
        c = self.config
        (W, H), (ax, ay, aw, ah) = self.frame_size, area
        sx, sy = alpha.shape[1] / W, alpha.shape[0] / H
        inside = alpha[int(ay * sy):int(np.ceil((ay + ah) * sy)), int(ax * sx):int(np.ceil((ax + aw) * sx))]
        x, y, w, h = self.zoom.update(inside, aw, ah, c.output_width / c.output_height, c.autozoom_zoom,
                                      c.autozoom_speed)
        return ax + x, ay + y, w, h

    def process(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Matting and rendering in one step (used for single images)."""
        frame_bgr = self.prepare(frame_bgr)
        return self.render(frame_bgr, self.matte(frame_bgr))

    def prepare(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Mirror the camera image if requested. Only the camera image is flipped: the background
        picture, logo and name tag are added later and stay as they are."""
        return cv2.flip(frame_bgr, 1) if self.config.mirror else frame_bgr

    def matte(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Person mask at the reduced matting resolution (the model's own size, if it has a fixed one)."""
        H, W = frame_bgr.shape[:2]
        matting = self.matting  # may be replaced by load_model at any time
        if matting.uses_room:
            self._give_room(matting)
        mh = self.config.matting_height
        if matting.input_size:
            mw, mh = matting.input_size
        elif 0 < mh < H:
            mw = max(2, int(round(W * mh / H / 2)) * 2)
        else:
            mw, mh = W, H
        if (mw, mh) != (W, H):
            # Halve first, then fit: area-averaging straight to an odd ratio is several times slower when
            # this thread has to share OpenCV's cores with the rendering, and the result looks the same.
            while frame_bgr.shape[0] >= 2 * mh:
                frame_bgr = cv2.resize(frame_bgr, (frame_bgr.shape[1] // 2, frame_bgr.shape[0] // 2),
                                       interpolation=cv2.INTER_AREA)
            frame_bgr = cv2.resize(frame_bgr, (mw, mh), interpolation=cv2.INTER_LINEAR)
        return matting(frame_bgr)

    def render(self, frame_bgr: np.ndarray, small_alpha: np.ndarray, hold: bool = False) -> np.ndarray:
        """Return the finished output frame as RGB uint8. The person itself stays at full camera resolution.

        hold: the same still picture is rendered again (pause), so the auto-zoom must not keep moving.
        """
        c = self.config
        H, W = frame_bgr.shape[:2]
        self.frame_size = (W, H)
        if c.light:
            self.light.update(frame_bgr, small_alpha, c.light_target, c.light_strength)

        out_size = (c.output_width, c.output_height)
        out_w, out_h = out_size
        view = None  # camera -> output transform of the zoom (automatic or by hand)
        # The hand-picked area limits what is ever shown; the auto-zoom follows the person inside it.
        picked = c.view_zoom > 1
        area = manual_crop(W, H, out_w / out_h, c.view_zoom, c.view_x, c.view_y) if picked else (0, 0, W, H)
        crop = area if picked else None
        if c.autozoom and time.monotonic() >= self._show_area_until:
            if area != self._area:
                if self._area is None or hold:
                    self.zoom.reset()
                else:
                    self.zoom.start_at((0, 0, area[2], area[3]), c.autozoom_speed)
                self._area, self._crop = area, None
            if not hold or self._crop is None or self._crop_zoom != c.autozoom_zoom:
                if hold:
                    self.zoom.reset()  # a changed zoom setting applies to the still picture at once
                self._crop = self._auto_crop(small_alpha, area)
                self._crop_zoom = c.autozoom_zoom
            crop = self._crop
        self.visible, self.follow = (0.0, 0.0, 1.0, 1.0), (0.0, 0.0)
        if crop is not None:
            x, y, w, h = crop
            self.visible = (x / W, y / H, w / W, h / H)
            self.follow = (float((x + w / 2 - W / 2) / w), float((y + h / 2 - H / 2) / h))
            view = np.array([[out_w / w, 0, -x * out_w / w], [0, out_h / h, -y * out_h / h]], dtype=np.float32)

        # The active background is the picture (mode "image") or the camera's own room; blur applies to either.
        blur = c.blur_strength if c.background_blur else 0
        picture = None
        if c.background_mode == "image" and c.background_image:
            # The picture is its own layer at output size with its own zoom; it can move along with the
            # camera crop, but never so far that its edge shows.
            zoom, cx, cy = c.background_frame()
            picture = self.background_image.get(c.resolve(c.background_image), out_w, out_h, blur=blur, zoom=zoom,
                                                cx=cx, cy=cy, shift=self.follow if c.background_follow else (0, 0))

        # Everything is put together at output size (mask and blur come from small images), so no pixel is
        # computed that does not end up in the picture.
        shown = self._to_output(frame_bgr, view, out_size)
        image = self._colors(shown)
        if picture is None and blur:  # the real room belongs to the camera image and zooms with it
            picture = self._small_to_output(blurred_background(frame_bgr, small_alpha, blur), (W, H), view, out_size)
        elif picture is None and c.light:  # only the person is brightened, not the room
            picture = cv2.cvtColor(shown, cv2.COLOR_BGR2RGB)
        if picture is not None:
            image = composite(image, picture, self._small_to_output(small_alpha, (W, H), view, out_size))

        image = np.ascontiguousarray(image)
        # Boxes are also kept for a switched-off logo or name tag: the window shows a placeholder there.
        boxes: dict[str, tuple[int, int, int, int]] = {}
        rgba = self.logo.get(c.resolve(c.logo_image), out_w, c.logo_width) if c.logo_image else None
        w, h = (rgba.shape[1], rgba.shape[0]) if rgba is not None else (int(out_w * c.logo_width),
                                                                        int(out_w * c.logo_width / 2))
        x, y = place(c.logo_x, c.logo_y, w, h, out_w, out_h)
        if c.logo and rgba is not None:
            blend_rgba(image, rgba, x, y, c.logo_opacity)
        boxes["logo"] = (x, y, w, h)
        rgba = None
        if c.nametag_name or c.nametag_title:
            rgba = self.nametag.get(c.nametag_name, c.nametag_title, int(out_h * c.nametag_scale))
        w, h = (rgba.shape[1], rgba.shape[0]) if rgba is not None else (int(out_w * 0.18 * c.nametag_scale),
                                                                        int(out_h * 0.09 * c.nametag_scale))
        x, y = place(c.nametag_x, c.nametag_y, w, h, out_w, out_h)
        if c.nametag and rgba is not None:
            blend_rgba(image, rgba, x, y)
        boxes["nametag"] = (x, y, w, h)
        self.overlay_boxes = boxes

        return image

    def _colors(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Camera pixels as RGB, brightened if the light setting is on."""
        return self.light.apply(frame_bgr) if self.config.light else cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    @staticmethod
    def _small_to_output(small: np.ndarray, frame_size: tuple[int, int], view: np.ndarray | None,
                         out_size: tuple[int, int]) -> np.ndarray:
        """A reduced version of the camera image (mask, blurred room) laid over the same output pixels."""
        if view is None:
            return cv2.resize(small, out_size, interpolation=cv2.INTER_LINEAR)
        sx, sy = frame_size[0] / small.shape[1], frame_size[1] / small.shape[0]
        to_frame = np.array([[sx, 0, 0.5 * sx - 0.5], [0, sy, 0.5 * sy - 0.5], [0, 0, 1]], dtype=np.float32)
        return cv2.warpAffine(small, view @ to_frame, out_size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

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
        self.paused = False  # True: the last picture stays on screen and in the virtual camera
        self._virtual_format: tuple[int, int, float] | None = None
        self.room_message = ""  # outcome of the last attempt to photograph the empty room
        self._room_due: float | None = None  # when to start, while an attempt is running
        self._room_sum: np.ndarray | None = None
        self._room_count = 0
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
            if self.paused:
                time.sleep(0.05)  # nothing new is processed while the picture is frozen
                continue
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
            self._photograph_room(frame)
            if not self.status.camera_ok:
                self.status.camera_size = f"{frame.shape[1]} × {frame.shape[0]}"
            self.status.camera_ok, self.status.message = True, ""
            try:
                mirrored = self.config.mirror
                frame = self.pipeline.prepare(frame)
                result = (grabber, frame, self.pipeline.matte(frame), mirrored)
            except Exception as error:  # noqa: BLE001 - keep running; show the problem in the window
                self.status.message = f"Fehler bei der KI: {error}"
                time.sleep(0.5)
                continue
            try:
                self._matted.put(result, timeout=1.0)
            except queue.Full:
                pass  # renderer is behind: drop this frame instead of adding delay

    # --- picture of the empty room -------------------------------------------

    def start_room(self, seconds: float) -> None:
        """Photograph the empty room after a countdown (the next camera frames are averaged)."""
        self.room_message, self._room_sum, self._room_count = "", None, 0
        self._room_due = time.monotonic() + seconds

    def cancel_room(self) -> None:
        self._room_due = None

    @property
    def room_seconds(self) -> float | None:
        """Time left until the picture is taken, 0 while taking it, None if nothing is planned."""
        due = self._room_due
        return None if due is None else max(due - time.monotonic(), 0.0)

    def _photograph_room(self, frame: np.ndarray) -> None:
        """Called by the matting thread with every camera frame."""
        if self.room_seconds != 0.0:
            return
        if self._room_sum is None or self._room_sum.shape != frame.shape:
            self._room_sum, self._room_count = np.zeros(frame.shape, np.float32), 0
        cv2.accumulate(frame, self._room_sum)
        self._room_count += 1
        if self._room_count < ROOM_FRAMES:
            return
        room = cv2.convertScaleAbs(self._room_sum, alpha=1.0 / self._room_count)
        pipeline = self.pipeline
        before, pipeline.room = pipeline.room, None  # look for a person without comparing to an older picture
        pipeline.matting.reset()
        try:
            occupied = person_box(pipeline.matte(pipeline.prepare(room))) is not None
        finally:
            pipeline.room = before
            pipeline.matting.reset()
        try:
            pipeline.set_room(room)
            pipeline.load_model()  # now the variant that compares with the room can take over
            # Only a hint: some models also see people in an empty room.
            self.room_message = ("Vielleicht war noch jemand im Bild. Zeigt das Bild den leeren Raum, ist alles in Ordnung."
                                 if occupied else "Raumbild aufgenommen.")
        except OSError as error:
            self.room_message = f"Raumbild konnte nicht gespeichert werden: {error}"
        self._room_due = None

    def _render_loop(self) -> None:
        frames, started, camera_mark = 0, time.perf_counter(), 0
        last_camera = None
        last_size = None
        held = None  # (frame, alpha, mirrored) of the last picture, shown again while paused
        while not self._stop.is_set():
            if self.paused and held is not None:
                self._render_still(*held)
                continue
            try:
                source, frame, alpha, mirrored = self._matted.get(timeout=0.5)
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
            held = (frame, alpha, mirrored)
            self._publish(out)
            frames += 1
            now = time.perf_counter()
            if now - started >= 1.0:  # current rates over the last second
                grabber = self._grabber
                read = grabber.frames_read if grabber is not None else 0
                self.status.output_fps = frames / (now - started)
                self.status.camera_fps = max(read - camera_mark, 0) / (now - started)
                frames, started, camera_mark = 0, now, read

    def _publish(self, out: np.ndarray) -> None:
        """Hand the finished picture to the window and the virtual camera."""
        self.latest_output = out
        self._configure_output(out.shape[1], out.shape[0], self.config.fps)
        if self.virtual_cam is not None:
            self.virtual_cam.send(out)

    def _render_still(self, frame: np.ndarray, alpha: np.ndarray, mirrored: bool) -> None:
        """Paused: keep sending the held picture at the frame rate. Settings still apply to it."""
        started = time.perf_counter()
        try:
            self._matted.get_nowait()  # discard a result that was still on its way
        except queue.Empty:
            pass
        if mirrored != self.config.mirror:
            frame, alpha = cv2.flip(frame, 1), cv2.flip(alpha, 1)
        try:
            self._publish(self.pipeline.render(frame, alpha, hold=True))
        except Exception as error:  # noqa: BLE001 - keep running; show the problem in the window
            self.status.message = f"Fehler beim Zusammensetzen: {error}"
        self._stop.wait(max(0.0, 1.0 / max(self.config.fps, 1) - (time.perf_counter() - started)))
