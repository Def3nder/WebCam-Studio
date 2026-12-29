"""Which AI model runs: Robust Video Matting, or one of the optional SMDNN models in models/smdnn.

The SMDNN files are not part of this project. What can be chosen follows from the file names:

    <size>[-ohne-stuhl][-raum].onnx      e.g. 240.onnx, 360-ohne-stuhl.onnx, gross-360-ohne-stuhl-raum.onnx

-ohne-stuhl: a chair counts as background; -raum: compares with a picture of the empty room.
"""
import re
from dataclasses import dataclass
from pathlib import Path

from .config import Config

# The published Robust Video Matting files, as written to model_path; the second is optional.
RVM_FILES = {"models/rvm_mobilenetv3_fp32.onnx": "RVM mobile", "models/rvm_resnet50_fp32.onnx": "RVM Res"}
RVM_HEIGHTS = (180, 240, 360, 480)  # offered for matting_height; the model itself takes any size
SMDNN_FOLDER = "models/smdnn"
_NAME = re.compile(r"(?P<size>(?:[a-zäöüß]+-)?\d+)(?P<chair>-ohne-stuhl)?(?P<room>-raum)?", re.IGNORECASE)


@dataclass(frozen=True)
class Model:
    path: Path
    size: str = ""
    removes_chair: bool = False
    uses_room: bool = False


def rvm_models(config: Config) -> list[tuple[str, str]]:
    """(model_path, name) of the Robust Video Matting files that are there."""
    return [(path, name) for path, name in RVM_FILES.items() if config.resolve(path).is_file()]


def smdnn_models(config: Config) -> list[Model]:
    """The usable files in the folder, smallest size first; empty if there are none."""
    found = []
    for file in config.resolve(SMDNN_FOLDER).glob("*.onnx"):
        name = _NAME.fullmatch(file.stem)
        if name:
            found.append(Model(file, name["size"].lower(), bool(name["chair"]), bool(name["room"])))
    return sorted(found, key=lambda m: (int(re.search(r"\d+", m.size)[0]), len(m.size), m.size, m.path.name))


def sizes(models: list[Model]) -> list[str]:
    return list(dict.fromkeys(m.size for m in models))


def size_label(size: str) -> str:
    """"gross-360" -> "360 groß"."""
    kind, _, number = size.rpartition("-")
    return f"{number} {kind.replace('gross', 'groß')}".strip()


def of_size(config: Config, models: list[Model]) -> list[Model]:
    """The variants of the chosen size, or of the first one if that size is not there."""
    return [m for m in models if m.size == config.smdnn_size] or [m for m in models if m.size == sizes(models)[0]]


def active_model(config: Config, has_room: bool, models: list[Model] | None = None) -> Model:
    """The model for the current settings and files. Until there is a picture of the room, the variant without
    it is used; a variant that does not exist is replaced by the closest one."""
    if models is None:
        models = smdnn_models(config)
    if config.model != "smdnn" or not models:
        return Model(config.resolve(config.model_path))
    use_room = config.smdnn_room and has_room
    return max(of_size(config, models), key=lambda m: (m.uses_room == use_room, m.removes_chair == config.smdnn_remove_chair))
