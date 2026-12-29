import json
import re
import shutil
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

# Old corner presets for logo and name tag, as centre positions (fractions of the output size).
_CORNERS = {
    "top-left": (0.12, 0.10),
    "top-right": (0.88, 0.10),
    "bottom-left": (0.15, 0.90),
    "bottom-right": (0.85, 0.90),
}

FOLLOW_ROOM = 1.25  # starting zoom of a background picture that moves along


@dataclass
class Config:
    camera_index: int = 0
    camera_backend: str = "msmf"
    camera_width: int = 1280
    camera_height: int = 720
    fps: float = 30
    mirror: bool = False      # flip the camera image horizontally (not the background picture or overlays)

    output_width: int = 1280
    output_height: int = 720
    virtual_camera: bool = True

    model: str = "rvm"        # "rvm" (Robust Video Matting, model_path) | "smdnn" (files in models/smdnn, if any)
    model_path: str = "models/rvm_mobilenetv3_fp32.onnx"
    smdnn_size: str = "360"
    smdnn_remove_chair: bool = False  # the chair counts as background
    smdnn_room: bool = False          # compare with the picture of the empty room (once it was taken)
    dml_device_id: int = 0  # graphics card for the AI; -1 = none, the processor computes
    matting_height: int = 360        # mask resolution (0 = full camera resolution)
    downsample_ratio: float = 0.5    # model-internal scale, relative to matting_height

    background_mode: str = "camera"  # "camera" (your real room) | "image" (background_image)
    background_blur: bool = True     # blur the active background, whichever it is
    blur_strength: int = 25
    background_image: str = ""       # the selected picture
    backgrounds: list[str] = field(default_factory=list)  # picture library to choose from
    background_frames: dict = field(default_factory=dict)  # per picture: [zoom, x, y] chosen by hand
    background_follow: bool = True  # the picture moves along with the camera crop

    view_zoom: float = 1.0  # manual framing without auto-zoom: 1.0 = whole camera picture, 4.0 = closest
    view_x: float = 0.5     # centre of the visible part, as a fraction of the camera picture
    view_y: float = 0.5

    autozoom: bool = True
    autozoom_zoom: int = 40   # 0..100, more = tighter on the head
    autozoom_speed: int = 40  # 0..100, more = faster following

    light: bool = True
    light_target: float = 0.5    # desired mean brightness of the person (0..1)
    light_strength: float = 0.7  # 0..1

    logo: bool = False
    logo_image: str = ""         # the selected logo
    logos: list[str] = field(default_factory=list)  # logo library
    logo_x: float = 0.88         # centre of the logo, as a fraction of the output width
    logo_y: float = 0.10         # ... and height
    logo_width: float = 0.12     # fraction of the output width
    logo_opacity: float = 0.9

    nametag: bool = False
    nametag_name: str = "Vorname Nachname"   # the selected name tag
    nametag_title: str = "Titel / Firma"
    nametags: list[dict] = field(default_factory=list)  # name tag library: [{"name": ..., "title": ...}]
    nametag_x: float = 0.15      # centre of the name tag, as fractions of the output size
    nametag_y: float = 0.90
    nametag_scale: float = 1.0   # size of the name tag (1.0 = standard)

    def background_frame(self) -> tuple[float, float, float]:
        """(zoom, centre x, centre y) chosen for the selected background picture."""
        # A picture can only move if it is larger than what is shown, so one that follows starts a bit closer.
        start = (FOLLOW_ROOM if self.background_follow else 1.0, 0.5, 0.5)
        zoom, x, y = self.background_frames.get(self.background_image, start)
        return float(zoom), float(x), float(y)

    def resolve(self, value: str) -> Path:
        path = Path(value)
        return path if path.is_absolute() else PROJECT_DIR / path


EXAMPLE_CONFIG = PROJECT_DIR / "example-config.json"


def load_config(path: Path) -> Config:
    """Read the settings; on first start, create config.json from example-config.json."""
    if not path.exists() and EXAMPLE_CONFIG.exists():
        shutil.copyfile(EXAMPLE_CONFIG, path)
        print(f"{path.name} wurde aus {EXAMPLE_CONFIG.name} angelegt. Dort trägst du deine Einstellungen ein.")
    try:
        data = json.loads(_allow_windows_paths(path.read_text(encoding="utf-8"))) if path.exists() else {}
    except json.JSONDecodeError as error:
        raise SystemExit(f"{path.name} ist fehlerhaft (Zeile {error.lineno}, Spalte {error.colno}): {error.msg}")
    _upgrade(data)
    unknown = sorted(set(data) - {f.name for f in fields(Config)})
    if unknown:
        raise SystemExit(f"Unbekannte Einstellung(en) in {path.name}: {', '.join(unknown)}")
    if data.get("background_mode", "camera") not in ("camera", "image"):
        raise SystemExit(f'background_mode in {path.name} muss "camera" oder "image" sein.')
    if data.get("model", "rvm") not in ("rvm", "smdnn"):
        raise SystemExit(f'model in {path.name} muss "rvm" oder "smdnn" sein.')
    config = Config(**data)
    if not config.resolve(config.model_path).is_file():
        config.model_path = Config.model_path  # moved or deleted
    _fill_libraries(config)
    return config


def _allow_windows_paths(text: str) -> str:
    r"""Let config.json contain Windows paths with single backslashes, e.g. "C:\Bilder\logo.png".

    Strict JSON treats a backslash as the start of an escape, so "C:\Users" would be an error and
    "C:\temp" would silently contain a tab. Decided per text value: if it contains a single
    backslash, it is written Windows-style and every backslash in it is literal (so a network
    path "\\server\share" keeps both leading backslashes). A value with only doubled backslashes
    is standard JSON, as the program itself writes it, and reads as before. Escaped quotes (\")
    keep their meaning in both cases.
    """

    def literal_backslashes(match: re.Match) -> str:
        value = match.group(1)
        single = any(len(run.group()) % 2 and not value.startswith('"', run.end())
                     for run in re.finditer(r"\\+", value))
        if single:
            value = re.sub(r'\\(?!")', r"\\\\", value)
        return f'"{value}"'

    return re.sub(r'"((?:[^"\\]|\\.)*)"', literal_backslashes, text)


def _upgrade(data: dict) -> None:
    """Translate settings written by earlier versions, so an existing config.json keeps working."""
    # Blur used to be one of the background modes; it now applies to whichever background is active.
    legacy = {"blur": ("camera", True), "none": ("camera", False), "image": ("image", False)}
    mode = data.get("background_mode")
    if mode in legacy and "background_blur" not in data:
        data["background_mode"], data["background_blur"] = legacy[mode]
    elif mode in ("blur", "none"):
        data["background_mode"] = "camera"
    # Corner presets became free positions.
    for item in ("logo", "nametag"):
        corner = data.pop(f"{item}_position", None)
        if corner in _CORNERS and f"{item}_x" not in data:
            data[f"{item}_x"], data[f"{item}_y"] = _CORNERS[corner]
    # The OpenCV preview window was replaced by the settings window.
    data.pop("preview", None)
    # The background picture is zoomed on its own now; what remains of this option is that it moves along.
    if "autozoom_background_image" in data:
        data.setdefault("background_follow", data.pop("autozoom_background_image"))


def _fill_libraries(config: Config) -> None:
    """Make sure the selected picture, logo and name tag also appear in their libraries."""
    if config.background_image and config.background_image not in config.backgrounds:
        config.backgrounds.append(config.background_image)
    if config.logo_image and config.logo_image not in config.logos:
        config.logos.append(config.logo_image)
    current = {"name": config.nametag_name, "title": config.nametag_title}
    if (config.nametag_name or config.nametag_title) and current not in config.nametags:
        config.nametags.append(current)


def save_config(config: Config, path: Path) -> None:
    path.write_text(json.dumps(asdict(config), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
