"""Camera access through Media Foundation.

Media Foundation lets several programs share a camera (Windows Frame Server),
so the webcam keeps its full frame rate while another app uses it. Camera
numbers follow Windows' video-capture device order, which is also the order
returned by list_camera_names().
"""
import subprocess
import threading

import cv2
import numpy as np

_LIST_SCRIPT = (
    "Add-Type -AssemblyName System.Runtime.WindowsRuntime;"
    "$null=[Windows.Devices.Enumeration.DeviceInformation,Windows.Devices.Enumeration,ContentType=WindowsRuntime];"
    "$m=([System.WindowsRuntimeSystemExtensions].GetMethods()|?{$_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1"
    " -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'})[0];"
    "$op=[Windows.Devices.Enumeration.DeviceInformation]::FindAllAsync([Windows.Devices.Enumeration.DeviceClass]::VideoCapture);"
    "$t=$m.MakeGenericMethod([Windows.Devices.Enumeration.DeviceInformationCollection]).Invoke($null,@($op));$t.Wait();"
    "$t.Result|%{$_.Name}"
)


def list_camera_names() -> list[str]:
    """Names of the video capture devices in Windows' order (empty if unavailable)."""
    try:
        result = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", _LIST_SCRIPT],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20, check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


class FrameGrabber:
    """Reads the camera continuously in its own thread and keeps only the newest frame.

    Consumers never wait for a camera read to finish after their own work, so a
    30 fps camera is not throttled by processing that takes most of a frame time.
    """

    def __init__(self, cap: cv2.VideoCapture):
        self._cap = cap
        self._cond = threading.Condition()
        self._frame: np.ndarray | None = None
        self._seq = 0
        self._ended = False
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="camera", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                ok, frame = self._cap.read()
                if not ok:
                    break
                with self._cond:
                    self._frame, self._seq = frame, self._seq + 1
                    self._cond.notify_all()
        finally:
            with self._cond:
                self._ended = True
                self._cond.notify_all()

    @property
    def frames_read(self) -> int:
        return self._seq

    def next_frame(self, after: int, timeout: float) -> tuple[int, np.ndarray] | None:
        """Wait for a frame newer than `after`. Returns (seq, frame), or None when the camera ended or timed out."""
        with self._cond:
            if not self._cond.wait_for(lambda: self._seq > after or self._ended, timeout=timeout):
                return None
            if self._seq <= after:
                return None
            return self._seq, self._frame

    def stop(self) -> bool:
        """Stop reading. Returns True if the reader thread finished (False if a camera read hangs)."""
        self._stop.set()
        self._thread.join(timeout=2.0)
        return not self._thread.is_alive()


def open_camera(index: int, width: int, height: int, fps: int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(index, cv2.CAP_MSMF)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    if not cap.isOpened():
        raise SystemExit(f"Kamera {index} lässt sich nicht öffnen. Mit --list-cameras die Nummer prüfen.")
    return cap
