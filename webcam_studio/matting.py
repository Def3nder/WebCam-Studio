"""Person matting with ONNX models on DirectML (NVIDIA, Intel, AMD) or CPU.

Two kinds of model are supported and told apart by their inputs:
- Robust Video Matting is recurrent: it carries hidden state from frame to frame, which keeps the mask
  stable over time and avoids flickering edges. It accepts any picture size.
- Mask models look at one picture of a fixed size at a time ("image" in, "mask" out). Their masks are
  smoothed over time here. With six input channels they also compare with a picture of the empty room.
"""
import threading
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from .gpus import CPU, Gpu, select_gpu

# DirectML crashes if two sessions compute at the same time, for example while the model is being changed.
_one_at_a_time = threading.Lock()


def _open_session(model: str, options: ort.SessionOptions, gpu: Gpu) -> ort.InferenceSession:
    """Session on the graphics card, or on the processor if no card is wanted or it cannot be used."""
    if gpu == CPU:
        return ort.InferenceSession(model, options, providers=["CPUExecutionProvider"])
    try:
        # Without the library's own fallback, so that a failure can be reported readably here.
        session = ort.InferenceSession(model, options, enable_fallback=False, providers=[
            ("DmlExecutionProvider", {"device_id": gpu.device_id}), "CPUExecutionProvider"])
    except Exception as error:  # noqa: BLE001 - any failure of the card leads to the processor
        # Windows writes its error texts in the ANSI code page, which onnxruntime fails to decode.
        reason = error.object.decode("mbcs", "replace") if isinstance(error, UnicodeDecodeError) else str(error)
        print(f"{gpu.name} ist für die KI nicht nutzbar, es rechnet der Prozessor.\nUrsache: {reason.strip()}")
        return ort.InferenceSession(model, options, providers=["CPUExecutionProvider"])
    session.enable_fallback()  # keep falling back if the card fails while running
    return session


def load_matting(model_path: Path, device_id: int = 0, downsample_ratio: float = 0.5) -> "Matting | MaskMatting":
    """Load a model of either kind."""
    model = _Model(model_path, device_id)
    if "src" in (i.name for i in model.session.get_inputs()):
        return Matting(model, downsample_ratio)
    return MaskMatting(model)


class _Model:
    """A loaded model and where it runs."""

    def __init__(self, model_path: Path, device_id: int):
        if not model_path.exists():
            raise SystemExit(f"Modell nicht gefunden: {model_path}")
        options = ort.SessionOptions()
        # DirectML requires these two settings.
        options.enable_mem_pattern = False
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.gpu = select_gpu(device_id)
        with _one_at_a_time:
            self.session = _open_session(str(model_path), options, self.gpu)
        self.provider = self.session.get_providers()[0]


def _write_input(frame_bgr: np.ndarray, planes: np.ndarray) -> None:
    """BGR uint8 HxWx3 -> RGB float32 3xHxW in 0..1, written into a reused buffer (fastest variant measured)."""
    for plane, channel in enumerate((2, 1, 0)):
        cv2.multiply(frame_bgr[:, :, channel], 1.0 / 255.0, dst=planes[plane], dtype=cv2.CV_32F)


class Matting:
    """Robust Video Matting."""

    input_size = None  # any size
    MIN_INNER_HEIGHT = 180  # the model shrinks its input by downsample_ratio; below this the outline gets coarse
    uses_room = False

    def __init__(self, model: _Model, downsample_ratio: float = 0.5):
        self.gpu, self.session, self.provider = model.gpu, model.session, model.provider
        self.downsample_ratio = np.array([downsample_ratio], dtype=np.float32)
        self._input: np.ndarray | None = None
        self.reset()

    def _to_model_input(self, frame_bgr: np.ndarray) -> np.ndarray:
        h, w = frame_bgr.shape[:2]
        if self._input is None or self._input.shape[2:] != (h, w):
            self._input = np.empty((1, 3, h, w), dtype=np.float32)
            self._ratio = np.maximum(self.downsample_ratio, min(1.0, self.MIN_INNER_HEIGHT / h)).astype(np.float32)
            self.reset()  # the remembered state only fits the size it was made with
        _write_input(frame_bgr, self._input[0])
        return self._input

    def reset(self) -> None:
        zero = np.zeros((1, 1, 1, 1), dtype=np.float32)
        self.state = [zero, zero, zero, zero]

    def __call__(self, frame_bgr: np.ndarray) -> np.ndarray:
        """frame_bgr: HxWx3 uint8 image. Returns the person mask (alpha) HxW, float32 0..1."""
        src = self._to_model_input(frame_bgr)
        # Request only the mask and the recurrent state; skipping the foreground
        # output saves its copy back from the GPU.
        with _one_at_a_time:
            pha, *self.state = self.session.run(["pha", "r1o", "r2o", "r3o", "r4o"], {
                "src": src,
                "r1i": self.state[0],
                "r2i": self.state[1],
                "r3i": self.state[2],
                "r4i": self.state[3],
                "downsample_ratio": self._ratio,
            })
        return pha[0, 0]


class MaskMatting:
    """A model that computes the mask of one picture without knowing the earlier ones."""

    KEEP = 0.6  # share of the previous mask where little changes; keeps the edges calm

    def __init__(self, model: _Model):
        self.gpu, self.session, self.provider = model.gpu, model.session, model.provider
        inputs, outputs = model.session.get_inputs(), model.session.get_outputs()
        shape = inputs[0].shape
        if ([i.name for i in inputs], outputs[0].name) != (["image"], "mask") or len(shape) != 4 \
                or not all(isinstance(n, int) for n in shape) or shape[1] not in (3, 6):
            raise ValueError("kein passendes Freistellungsmodell")
        _, channels, h, w = shape
        self.input_size = (w, h)
        self._input = np.zeros((1, channels, h, w), dtype=np.float32)
        self.uses_room = channels == 6
        self.reset()

    def reset(self) -> None:
        self._last: np.ndarray | None = None

    def set_room(self, room_bgr: np.ndarray | None) -> None:
        """The empty room as the camera sees it; without it these channels stay black."""
        if room_bgr is None:
            self._input[0, 3:] = 0.0
        else:
            _write_input(cv2.resize(room_bgr, self.input_size, interpolation=cv2.INTER_AREA), self._input[0, 3:])

    def __call__(self, frame_bgr: np.ndarray) -> np.ndarray:
        """frame_bgr: uint8 image of input_size. Returns the person mask (alpha) HxW, float32 0..1."""
        _write_input(frame_bgr, self._input[0])
        with _one_at_a_time:
            mask = self.session.run(["mask"], {"image": self._input})[0][0, 0]
        if self._last is not None:
            # Where the mask changes clearly (movement) the new value counts, elsewhere mostly the old one.
            weight = np.minimum(cv2.absdiff(mask, self._last) * 2.0 + (1.0 - self.KEEP), 1.0)
            mask = cv2.blendLinear(mask, self._last, weight, 1.0 - weight)
        self._last = mask
        return mask
