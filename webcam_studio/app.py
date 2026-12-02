"""Main loop: camera -> matting -> lighting -> background -> auto-zoom -> overlays -> virtual camera."""
import argparse
import queue
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from .config import PROJECT_DIR, Config, load_config, save_config
from .effects import (ImageBackground, LightEnhancer, Logo, NameTag, blend_rgba, blurred_background, composite, place,
                      to_rgb_float)
from .framing import AutoZoom
from .matting import Matting

KEYS_HELP = (
    "Tasten im Vorschaufenster: b = weichzeichnen, i = Hintergrundbild, n = Original-Hintergrund, "
    "z = Auto-Zoom, +/- = Zoom, l = Licht, o = Logo, t = Namensschild, s = Einstellungen speichern, q = beenden"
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
        return self.render(frame_bgr, *self.matting(frame_bgr))

    def render(self, frame_bgr: np.ndarray, fgr: np.ndarray, alpha: np.ndarray) -> np.ndarray:
        """Return the finished output frame as RGB uint8."""
        c = self.config
        H, W = frame_bgr.shape[:2]

        foreground = self.light(fgr, alpha, c.light_target, c.light_strength) if c.light else fgr

        if c.background_mode == "blur":
            background = blurred_background(frame_bgr, alpha, c.blur_strength)
            image = composite(foreground, background, alpha)
        elif c.background_mode == "image":
            background = self.background_image.get(c.resolve(c.background_image), W, H) if c.background_image else None
            if background is None:
                background = blurred_background(frame_bgr, alpha, c.blur_strength)
            image = composite(foreground, background, alpha)
        else:
            original = to_rgb_float(frame_bgr)
            image = composite(foreground, original, alpha) if c.light else original

        out_w, out_h = c.output_width, c.output_height
        if c.autozoom:
            x, y, w, h = self.zoom.update(alpha[::4, ::4], W, H, out_w / out_h, c.autozoom_zoom, c.autozoom_speed)
            # Sub-pixel crop and scale in one step for smooth motion.
            m = np.array([[out_w / w, 0, -x * out_w / w], [0, out_h / h, -y * out_h / h]], dtype=np.float32)
            image = cv2.warpAffine(image, m, (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        elif (W, H) != (out_w, out_h):
            image = cv2.resize(image, (out_w, out_h), interpolation=cv2.INTER_AREA)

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


def open_camera(config: Config) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(config.camera_index, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.camera_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.camera_height)
    cap.set(cv2.CAP_PROP_FPS, config.fps)
    if not cap.isOpened():
        raise SystemExit(f"Kamera {config.camera_index} lässt sich nicht öffnen. Mit --list-cameras die Nummer prüfen.")
    return cap


def handle_key(key: int, pipeline: Pipeline, config_path: Path) -> bool:
    c = pipeline.config
    if key in (ord("q"), 27):
        return False
    if key == ord("b"):
        c.background_mode = "blur"
    elif key == ord("i"):
        c.background_mode = "image"
    elif key == ord("n"):
        c.background_mode = "none"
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
    cap = open_camera(config)
    print(f"Kamera: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")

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

    # Camera + AI run in a worker thread while this thread composes the previous
    # frame. ONNX Runtime and OpenCV release the GIL, so both stages overlap.
    matted: queue.Queue = queue.Queue(maxsize=1)
    stop = threading.Event()

    def capture_and_matte() -> None:
        try:
            while not stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    break
                result = (frame, *pipeline.matting(frame))
                try:
                    matted.put(result, timeout=1.0)
                except queue.Full:
                    pass  # renderer is behind: drop this frame instead of adding delay
        except Exception as error:  # noqa: BLE001 - report and end the main loop cleanly
            print(f"\nFehler bei Kamera/KI: {error}")
        finally:
            matted.put(None)

    worker = threading.Thread(target=capture_and_matte, name="matting", daemon=True)
    worker.start()

    frames, started = 0, time.perf_counter()
    try:
        while True:
            item = matted.get()
            if item is None:
                print("Kein Bild von der Kamera.")
                break
            out = pipeline.render(*item)
            if virtual_cam is not None:
                virtual_cam.send(out)
            frames += 1
            if frames % 60 == 0:
                fps = frames / (time.perf_counter() - started)
                print(f"\r{fps:5.1f} Bilder/s", end="", flush=True)
            if config.preview:
                cv2.imshow("Webcam Studio", cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
                if not handle_key(cv2.waitKey(1) & 0xFF, pipeline, config_path):
                    break
            elif virtual_cam is not None:
                virtual_cam.sleep_until_next_frame()
    except KeyboardInterrupt:
        pass
    finally:
        print()
        stop.set()
        worker.join(timeout=2.0)
        cap.release()
        if virtual_cam is not None:
            virtual_cam.close()
        cv2.destroyAllWindows()


def list_cameras() -> None:
    print("Gefundene Kameras (Nummer: Auflösung). Virtuelle Kameras wie „OBS Virtual Camera“")
    print("erscheinen hier auch. Probiere eine Nummer mit --camera N aus; im Vorschaufenster siehst du, ob es deine Webcam ist.")
    for index in range(6):
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if cap.isOpened():
            ok, frame = cap.read()
            size = f"{frame.shape[1]}x{frame.shape[0]}" if ok else "kein Bild"
            print(f"  {index}: {size}")
        cap.release()


def benchmark(config: Config) -> None:
    frame = np.random.randint(0, 256, (config.camera_height, config.camera_width, 3), dtype=np.uint8)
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
