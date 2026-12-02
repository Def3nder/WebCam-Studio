"""Main loop: camera -> matting -> lighting -> background -> auto-zoom -> overlays -> virtual camera."""
import argparse
import queue
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from .cameras import FrameGrabber, list_camera_names, open_camera
from .config import PROJECT_DIR, Config, load_config, save_config
from .effects import (ImageBackground, LightEnhancer, Logo, NameTag, blend_rgba, blurred_background, composite, place,
                      to_rgb_float)
from .framing import AutoZoom
from .matting import Matting

KEYS_HELP = (
    "Tasten im Vorschaufenster: b = Hintergrund weichzeichnen an/aus, i = Hintergrundbild, n = echter Hintergrund, "
    "z = Auto-Zoom, +/- = Zoom, m = spiegeln, l = Licht, o = Logo, t = Namensschild, s = Einstellungen speichern, "
    "q = beenden"
)


class Pipeline:
    def __init__(self, config: Config):
        self.config = config
        self.matting = Matting(config.resolve(config.model_path), config.dml_device_id, config.downsample_ratio)
        self.light = LightEnhancer()
        self.zoom = AutoZoom()
        self.background_image = ImageBackground()
        self.logo = Logo()
        self.nametag = NameTag()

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

        original = to_rgb_float(frame_bgr)
        foreground = self.light(original, alpha, c.light_target, c.light_strength) if c.light else original

        out_w, out_h = c.output_width, c.output_height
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

        if picture is not None and not c.autozoom_background_image:
            # Zoom only the person: transform person and mask, then lay them over the unzoomed picture.
            image = composite(self._to_output(foreground, view), picture, self._to_output(alpha, view))
        else:
            if picture is not None:
                background = picture
            elif blur:  # camera room (also the fallback when the picture cannot be read)
                background = blurred_background(frame_bgr, alpha, blur)
            else:
                background = original
            image = composite(foreground, background, alpha) if background is not original or c.light else original
            image = self._to_output(image, view)

        image = np.ascontiguousarray(image)
        margin = max(out_h // 30, 8)
        if c.logo and c.logo_image:
            rgba = self.logo.get(c.resolve(c.logo_image), out_w, c.logo_width)
            if rgba is not None:
                x, y = place(c.logo_position, rgba.shape[1], rgba.shape[0], out_w, out_h, margin)
                blend_rgba(image, rgba, x, y, c.logo_opacity)
        if c.nametag:
            rgba = self.nametag.get(c.nametag_name, c.nametag_title, out_h)
            x, y = place(c.nametag_position, rgba.shape[1], rgba.shape[0], out_w, out_h, margin)
            blend_rgba(image, rgba, x, y)

        return cv2.convertScaleAbs(image, alpha=255.0)  # saturating float -> uint8

    def _to_output(self, image: np.ndarray, view: np.ndarray | None) -> np.ndarray:
        """Map a camera-sized image to the output: crop and scale for auto-zoom, else plain resize."""
        out_size = (self.config.output_width, self.config.output_height)
        if view is not None:
            # Sub-pixel crop and scale in one step for smooth motion.
            return cv2.warpAffine(image, view, out_size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        if image.shape[1::-1] != out_size:
            return cv2.resize(image, out_size, interpolation=cv2.INTER_AREA)
        return image


def handle_key(key: int, pipeline: Pipeline, config_path: Path) -> bool:
    c = pipeline.config
    if key in (ord("q"), 27):
        return False
    if key == ord("b"):
        c.background_blur = not c.background_blur
    elif key == ord("i"):
        c.background_mode = "image"
    elif key == ord("n"):
        c.background_mode = "camera"
    elif key == ord("z"):
        c.autozoom = not c.autozoom
        pipeline.zoom.reset()
    elif key in (ord("+"), ord("=")):
        c.autozoom_zoom = min(100, c.autozoom_zoom + 10)
    elif key == ord("-"):
        c.autozoom_zoom = max(0, c.autozoom_zoom - 10)
    elif key == ord("l"):
        c.light = not c.light
    elif key == ord("o"):
        c.logo = not c.logo
    elif key == ord("t"):
        c.nametag = not c.nametag
    elif key == ord("m"):
        c.mirror = not c.mirror
        # The model's memory and the zoom position refer to the unflipped image: start them fresh.
        pipeline.matting.reset()
        pipeline.zoom.reset()
    elif key == ord("s"):
        save_config(c, config_path)
        print(f"Einstellungen gespeichert: {config_path}")
    return True


def run(config: Config, config_path: Path) -> None:
    pipeline = Pipeline(config)
    if pipeline.matting.provider == "DmlExecutionProvider":
        print(f"KI läuft auf der Grafikkarte {config.dml_device_id}.")
    else:
        print(f"Grafikkarte {config.dml_device_id} nicht verfügbar – KI läuft langsamer auf der CPU.")
    names = list_camera_names()
    name = names[config.camera_index] if config.camera_index < len(names) else f"Nummer {config.camera_index}"
    cap = open_camera(config.camera_index, config.camera_width, config.camera_height, config.fps)
    print(f"Kamera: {name}, {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")

    virtual_cam = None
    if config.virtual_camera:
        import pyvirtualcam
        try:
            virtual_cam = pyvirtualcam.Camera(config.output_width, config.output_height, config.fps,
                                       fmt=pyvirtualcam.PixelFormat.RGB, backend="obs")
            print(f"Virtuelle Kamera aktiv: {virtual_cam.device}. In Teams/Zoom „OBS Virtual Camera“ auswählen.")
        except RuntimeError as error:
            print(f"Virtuelle Kamera nicht verfügbar ({error}). Läuft OBS selbst mit aktiver virtueller Kamera?")

    if config.preview:
        print(KEYS_HELP)

    # Three overlapping stages: a camera thread keeps the newest frame, a worker
    # thread runs the AI on it, and this thread composes and outputs the result.
    # ONNX Runtime and OpenCV release the GIL, so the stages run in parallel.
    grabber = FrameGrabber(cap)
    matted: queue.Queue = queue.Queue(maxsize=1)
    stop = threading.Event()

    def matte_frames() -> None:
        seq = 0
        try:
            while not stop.is_set():
                got = grabber.next_frame(seq, timeout=15.0 if seq == 0 else 5.0)
                if got is None:
                    break
                seq, frame = got
                frame = pipeline.prepare(frame)
                result = (frame, pipeline.matte(frame))
                try:
                    matted.put(result, timeout=1.0)
                except queue.Full:
                    pass  # renderer is behind: drop this frame instead of adding delay
        except Exception as error:  # noqa: BLE001 - report and end the main loop cleanly
            print(f"\nFehler bei Kamera/KI: {error}")
        finally:
            matted.put(None)

    worker = threading.Thread(target=matte_frames, name="matting", daemon=True)
    worker.start()

    frames, started, camera_mark = 0, time.perf_counter(), 0
    try:
        while True:
            item = matted.get()
            if item is None:
                print("\nDie Kamera liefert keine Bilder. Benutzt ein anderes Programm sie exklusiv,"
                      " oder ist es die falsche Nummer (--list-cameras)?")
                break
            out = pipeline.render(*item)
            if virtual_cam is not None:
                virtual_cam.send(out)
            frames += 1
            if frames % 60 == 0:  # current rates over the last 60 output frames, not averages since start
                now = time.perf_counter()
                camera_rate = (grabber.frames_read - camera_mark) / (now - started)
                print(f"\rAusgabe {60 / (now - started):5.1f} Bilder/s   Kamera {camera_rate:5.1f} Bilder/s",
                      end="", flush=True)
                started, camera_mark = now, grabber.frames_read
            if config.preview:
                cv2.imshow("Webcam Studio", cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
                # pollKey does not wait; waitKey(1) sleeps up to 15.6 ms on Windows (timer granularity).
                if not handle_key(cv2.pollKey() & 0xFF, pipeline, config_path):
                    break
            elif virtual_cam is not None:
                virtual_cam.sleep_until_next_frame()
    except KeyboardInterrupt:
        pass
    finally:
        print()
        stop.set()
        worker.join(timeout=2.0)
        if grabber.stop():  # releasing while a camera read hangs would block the exit
            cap.release()
        if virtual_cam is not None:
            virtual_cam.close()
        cv2.destroyAllWindows()


def list_cameras() -> None:
    names = list_camera_names()
    if not names:
        print("Keine Kameras gefunden (oder Windows lieferte keine Namen).")
        return
    print("Kameras (Nummer für --camera bzw. camera_index):")
    for index, name in enumerate(names):
        print(f"  {index}: {name}")


def benchmark(config: Config) -> None:
    height = config.matting_height or config.camera_height
    width = int(round(config.camera_width * height / config.camera_height))
    frame = np.random.randint(0, 256, (height, width, 3), dtype=np.uint8)
    for device in range(3):
        try:
            m = Matting(config.resolve(config.model_path), device, config.downsample_ratio)
            m(frame)  # warm-up
            t = time.perf_counter()
            for _ in range(20):
                m(frame)
            ms = (time.perf_counter() - t) / 20 * 1000
            if m.provider != "DmlExecutionProvider":
                print(f"  dml_device_id {device}: keine Grafikkarte (nur CPU: {ms:.1f} ms pro Bild)")
                break
            print(f"  dml_device_id {device}: {ms:6.1f} ms pro Bild (Grafikkarte)")
        except Exception as error:  # noqa: BLE001 - report every device outcome
            print(f"  dml_device_id {device}: nicht verfügbar ({type(error).__name__})")


def process_image(config: Config, src: Path, dst: Path) -> None:
    frame = cv2.imread(str(src))
    if frame is None:
        raise SystemExit(f"Bild nicht lesbar: {src}")
    pipeline = Pipeline(config)
    for _ in range(4):  # let the recurrent model and the smoothing settle
        out = pipeline.process(frame)
    cv2.imwrite(str(dst), cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
    print(f"Geschrieben: {dst}  (KI auf {pipeline.matting.provider})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Webcam Studio – private virtuelle Webcam")
    parser.add_argument("--config", type=Path, default=PROJECT_DIR / "config.json")
    parser.add_argument("--camera", type=int, help="Kameranummer für diesen Start (statt camera_index)")
    parser.add_argument("--list-cameras", action="store_true", help="Kameranummern anzeigen")
    parser.add_argument("--benchmark", action="store_true", help="KI-Geschwindigkeit pro Grafikkarte messen")
    parser.add_argument("--image", nargs=2, type=Path, metavar=("EIN", "AUS"), help="Ein Foto verarbeiten (Test)")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.camera is not None:
        config.camera_index = args.camera
    if args.list_cameras:
        list_cameras()
    elif args.benchmark:
        benchmark(config)
    elif args.image:
        process_image(config, *args.image)
    else:
        run(config, args.config)


if __name__ == "__main__":
    main()
