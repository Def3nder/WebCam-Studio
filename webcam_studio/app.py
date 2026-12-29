"""Command line: start the settings window (default) or run without a window, plus helper commands."""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from .cameras import list_camera_names, open_camera
from .config import PROJECT_DIR, Config, load_config
from .engine import ROOM_FILE, Pipeline, Studio
from .gpus import CPU, gpu_choices
from .matting import load_matting
from .models import active_model


def run_headless(config: Config) -> None:
    """Run without a window: only the virtual camera, with the frame rates in the terminal."""
    studio = Studio(config)
    print("KI läuft auf der Grafikkarte." if studio.ai_on_gpu else "KI läuft auf der CPU (langsamer).")
    studio.start()
    if studio.virtual_cam is not None:
        print("Virtuelle Kamera aktiv. In Teams/Zoom „OBS Virtual Camera“ auswählen. Beenden mit Strg+C.")
    else:
        print(f"Virtuelle Kamera nicht verfügbar ({studio.virtual_cam_error}).")
    try:
        while True:
            time.sleep(1.0)
            s = studio.status
            line = f"Ausgabe {s.output_fps:5.1f} Bilder/s   Kamera {s.camera_fps:5.1f} Bilder/s"
            print(f"\r{line}   {s.message}", end="", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        print()
        studio.stop()


def check_camera(config: Config) -> None:
    """Measure camera throughput without matting, rendering or virtual output."""
    width, height, fps = config.camera_width, config.camera_height, config.fps
    print(f"Kamera {config.camera_index} angefordert: {width} × {height} bei {fps} Bildern/s")
    try:
        cap = open_camera(config.camera_index, width, height, fps, config.camera_backend)
    except (RuntimeError, cv2.error) as error:
        raise SystemExit(str(error)) from error
    try:
        fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
        code = fourcc.to_bytes(4, "little") if 0 < fourcc <= 0xffffffff else b""
        fmt = f" ({code.decode('ascii')})" if code.isalpha() else ""
        print(f"{cap.getBackendName()} meldet: {cap.get(cv2.CAP_PROP_FRAME_WIDTH):.0f} × "
              f"{cap.get(cv2.CAP_PROP_FRAME_HEIGHT):.0f} bei {cap.get(cv2.CAP_PROP_FPS):.2f} Bildern/s{fmt}")
        # Allow the camera to settle before measuring five seconds of deliveries.
        started = time.perf_counter() + 1.0
        frames = 0
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                raise SystemExit("Die Kamera liefert keine Bilder. Andere Kamera-Apps schließen und erneut testen.")
            now = time.perf_counter()
            if now < started:
                continue
            if frames == 0:
                started = now
            frames += 1
            if now - started >= 5.0:
                rate = (frames - 1) / (now - started)
                print(f"Gemessen: {frame.shape[1]} × {frame.shape[0]} bei {rate:.1f} Bildern/s")
                return
    finally:
        cap.release()


def list_cameras(backend: str = "msmf") -> None:
    names = list_camera_names(backend)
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
    model = active_model(config, ROOM_FILE.is_file())
    print(f"Modell: {model.path.name}")
    for gpu in gpu_choices(config.dml_device_id):
        label = f"dml_device_id {gpu.device_id} ({gpu.name})"
        try:
            m = load_matting(model.path, gpu.device_id, config.downsample_ratio)
            if m.input_size:
                frame = np.random.randint(0, 256, (*m.input_size[::-1], 3), dtype=np.uint8)
            m(frame)  # warm-up
            t = time.perf_counter()
            for _ in range(20):
                m(frame)
            ms = (time.perf_counter() - t) / 20 * 1000
            if gpu != CPU and m.provider != "DmlExecutionProvider":
                print(f"  {label}: nicht nutzbar (auf dem Prozessor: {ms:.1f} ms pro Bild)")
                continue
            print(f"  {label}: {ms:6.1f} ms pro Bild")
        except Exception as error:  # noqa: BLE001 - report every device outcome
            print(f"  {label}: nicht verfügbar ({type(error).__name__})")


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
    parser.add_argument("--camera-backend", choices=["msmf", "dshow"], help="Media Foundation oder DirectShow mit MJPEG")
    parser.add_argument("--headless", action="store_true", help="ohne Fenster starten, nur virtuelle Kamera")
    parser.add_argument("--list-cameras", action="store_true", help="Kameranummern anzeigen")
    parser.add_argument("--check-camera", action="store_true", help="Auflösung und Bildrate der Kamera messen")
    parser.add_argument("--benchmark", action="store_true", help="KI-Geschwindigkeit pro Grafikkarte messen")
    parser.add_argument("--image", nargs=2, type=Path, metavar=("EIN", "AUS"), help="Ein Foto verarbeiten (Test)")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.camera_backend and args.camera_backend != config.camera_backend:
        if args.camera is None and not args.list_cameras:
            parser.error("Bitte mit --list-cameras die neue Kameranummer prüfen und mit --camera angeben.")
        config.camera_backend = args.camera_backend
    if args.camera is not None:
        config.camera_index = args.camera
    if args.list_cameras:
        list_cameras(config.camera_backend)
    elif args.check_camera:
        check_camera(config)
    elif args.benchmark:
        benchmark(config)
    elif args.image:
        process_image(config, *args.image)
    elif args.headless:
        run_headless(config)
    else:
        from .gui import run_gui
        run_gui(config, args.config)


if __name__ == "__main__":
    main()
