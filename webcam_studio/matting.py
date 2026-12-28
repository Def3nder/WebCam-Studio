"""Person matting with Robust Video Matting (ONNX) on DirectML (NVIDIA, Intel, AMD) or CPU.

RVM is recurrent: it carries hidden state from frame to frame, which keeps the
mask stable over time and avoids flickering edges.
"""
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from .gpus import CPU, Gpu, select_gpu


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


class Matting:
    def __init__(self, model_path: Path, device_id: int = 0, downsample_ratio: float = 0.5):
        if not model_path.exists():
            raise SystemExit(f"Modell nicht gefunden: {model_path}")
        options = ort.SessionOptions()
        # DirectML requires these two settings.
        options.enable_mem_pattern = False
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.gpu = select_gpu(device_id)
        self.session = _open_session(str(model_path), options, self.gpu)
        self.provider = self.session.get_providers()[0]
        self.downsample_ratio = np.array([downsample_ratio], dtype=np.float32)
        self._input: np.ndarray | None = None
        self.reset()

    def _to_model_input(self, frame_bgr: np.ndarray) -> np.ndarray:
        """BGR uint8 HxWx3 -> RGB float32 1x3xHxW in 0..1, written into a reused buffer (fastest variant measured)."""
        h, w = frame_bgr.shape[:2]
        if self._input is None or self._input.shape[2:] != (h, w):
            self._input = np.empty((1, 3, h, w), dtype=np.float32)
        for plane, channel in enumerate((2, 1, 0)):
            cv2.multiply(frame_bgr[:, :, channel], 1.0 / 255.0, dst=self._input[0, plane], dtype=cv2.CV_32F)
        return self._input

    def reset(self) -> None:
        zero = np.zeros((1, 1, 1, 1), dtype=np.float32)
        self.state = [zero, zero, zero, zero]

    def __call__(self, frame_bgr: np.ndarray) -> np.ndarray:
        """frame_bgr: HxWx3 uint8 image. Returns the person mask (alpha) HxW, float32 0..1."""
        src = self._to_model_input(frame_bgr)
        # Request only the mask and the recurrent state; skipping the foreground
        # output saves its copy back from the GPU.
        pha, *self.state = self.session.run(["pha", "r1o", "r2o", "r3o", "r4o"], {
            "src": src,
            "r1i": self.state[0],
            "r2i": self.state[1],
            "r3i": self.state[2],
            "r4i": self.state[3],
            "downsample_ratio": self.downsample_ratio,
        })
        return pha[0, 0]
