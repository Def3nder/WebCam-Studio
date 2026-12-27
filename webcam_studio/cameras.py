"""Camera access through Media Foundation or DirectShow.

Media Foundation lets several programs share a camera (Windows Frame Server),
so the webcam keeps its full frame rate while another app uses it. Camera
numbers follow Windows' video-capture device order, which is also the order
returned by list_camera_names().
"""
import json
import subprocess
import threading

import cv2
import numpy as np

# Read the Windows video profiles without opening another capture stream.
_LIST_SCRIPT = r"""
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Devices.Enumeration.DeviceInformation,Windows.Devices.Enumeration,ContentType=WindowsRuntime]
$asTask = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and
    $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
})[0]
function Wait-Result($operation, $type) {
    $task = $asTask.MakeGenericMethod($type).Invoke($null, @($operation))
    $task.Wait()
    $task.Result
}
$devices = Wait-Result ([Windows.Devices.Enumeration.DeviceInformation]::FindAllAsync(
    [Windows.Devices.Enumeration.DeviceClass]::VideoCapture)) ([Windows.Devices.Enumeration.DeviceInformationCollection])
$sources = @()
try {
    $null = [Windows.Media.Capture.Frames.MediaFrameSourceGroup,Windows.Media.Capture,ContentType=WindowsRuntime]
    $groups = Wait-Result ([Windows.Media.Capture.Frames.MediaFrameSourceGroup]::FindAllAsync()) (
        [System.Collections.Generic.IReadOnlyList[Windows.Media.Capture.Frames.MediaFrameSourceGroup]])
    $sources = $groups | ForEach-Object { $_.SourceInfos } | Where-Object {
        $_.SourceKind -eq 'Color' -and $_.MediaStreamType -eq 'VideoRecord'
    }
} catch {
    # Older Windows versions may expose names without profiles.
}
foreach ($device in $devices) {
    $modes = foreach ($source in $sources) {
        if ($source.DeviceInformation.Id -eq $device.Id) {
            foreach ($mode in $source.VideoProfileMediaDescription) {
                @{w=$mode.Width; h=$mode.Height; fps=$mode.FrameRate; format=$mode.Subtype}
            }
        }
    }
    @{name=$device.Name; modes=@($modes)} | ConvertTo-Json -Compress
}
"""

CameraModes = dict[tuple[int, int], list[float]]


def _directshow_names() -> list[str]:
    # DirectShow device numbers can differ from the Windows Runtime list.
    try:
        result = subprocess.run(
            ["ffmpeg", "-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10, check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    names = []
    for line in result.stderr.splitlines():
        if line.endswith('" (video)') or line.endswith('" (none)'):
            names.append(line.split('"')[1])
    return names


def list_camera_modes(backend: str = "msmf") -> list[tuple[str, CameraModes]]:
    """Return camera names and advertised frame rates in backend index order."""
    try:
        result = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", _LIST_SCRIPT],
            capture_output=True, text=True, encoding="utf-8-sig", errors="replace", timeout=20, check=False,
        )
        devices = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError):
        devices = []

    cameras = []
    for device in devices:
        modes = {}
        for mode in device["modes"]:
            if backend == "dshow" and mode["format"] != "MJPG":
                continue
            # USB frame intervals can give e.g. 60.0002 or 7.500001875 FPS.
            rate = round(mode["fps"], 3)
            if rate.is_integer():
                rate = int(rate)
            if mode["w"] > 0 and mode["h"] > 0 and rate > 0:
                modes.setdefault((mode["w"], mode["h"]), set()).add(rate)
        cameras.append((device["name"], {size: sorted(rates) for size, rates in modes.items()}))

    if backend == "dshow":
        # Never apply another device's profiles when friendly names are ambiguous.
        names = _directshow_names()
        profiles = {}
        for name, modes in cameras:
            profiles[name] = modes if name not in profiles else {}
        return [(name, profiles.get(name, {}) if names.count(name) == 1 else {}) for name in names]
    return cameras


def list_camera_names(backend: str = "msmf") -> list[str]:
    return [name for name, _ in list_camera_modes(backend)]


class FrameGrabber:
    """Reads the camera continuously in its own thread and keeps only the newest frame.

    Consumers never wait for a camera read to finish after their own work, so a
    30 fps camera is not throttled by processing that takes most of a frame time.
    """

    def __init__(self, index: int, width: int, height: int, fps: float, backend: str = "msmf"):
        self._index = index
        self._backend = backend
        self._width, self._height, self._fps = width, height, fps
        self.message = ""
        self._cond = threading.Condition()
        self._frame: np.ndarray | None = None
        self._seq = 0
        self._ended = False
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="camera", daemon=True)
        self._thread.start()

    def _read_frames(self) -> None:
        cap = open_camera(self._index, self._width, self._height, self._fps, self._backend)
        try:
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    return
                with self._cond:
                    self.message = ""
                    self._frame, self._seq = frame, self._seq + 1
                    self._cond.notify_all()
        finally:
            cap.release()

    def _run(self) -> None:
        delay = 1
        try:
            while not self._stop.is_set():
                before = self._seq
                try:
                    self._read_frames()
                except (RuntimeError, cv2.error):
                    pass  # The device may still be unavailable on the next open.
                if self._seq != before:
                    delay = 1
                self.message = f"Kamera {self._index} liefert keine Bilder. Neuer Versuch in {delay} s."
                if self._stop.wait(delay):
                    break
                delay = min(delay * 2, 5)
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

    def stop(self) -> None:
        """Only the reader releases the camera, even if a driver call outlasts the join."""
        self._stop.set()
        self._thread.join(timeout=2.0)


def open_camera(index: int, width: int, height: int, fps: float, backend: str = "msmf") -> cv2.VideoCapture:
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW if backend == "dshow" else cv2.CAP_MSMF)
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Kamera {index} lässt sich nicht öffnen.")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, fps)
        if backend == "dshow":
            # Setting FPS can reopen the device and discard an earlier FourCC.
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    except Exception:
        cap.release()
        raise
    return cap
