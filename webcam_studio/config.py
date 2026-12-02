import json
import shutil
from dataclasses import asdict, dataclass, fields
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent


@dataclass
class Config:
    camera_index: int = 0
    camera_width: int = 1280
    camera_height: int = 720
    fps: int = 30
    mirror: bool = False      # flip the camera image horizontally (not the background picture or overlays)

    output_width: int = 1280
    output_height: int = 720
    virtual_camera: bool = True
    preview: bool = True

    model_path: str = "models/rvm_mobilenetv3_fp32.onnx"
    dml_device_id: int = 0
    matting_height: int = 360        # mask resolution (0 = full camera resolution)
    downsample_ratio: float = 0.5    # model-internal scale, relative to matting_height

    background_mode: str = "camera"  # "camera" (your real room) | "image" (background_image)
    background_blur: bool = True     # blur the active background, whichever it is
    blur_strength: int = 25
    background_image: str = ""

    autozoom: bool = True
    autozoom_zoom: int = 40   # 0..100, more = tighter on the head
    autozoom_speed: int = 40  # 0..100, more = faster following
    autozoom_background_image: bool = False  # also zoom the background picture (False = only the person)

    light: bool = True
    light_target: float = 0.5    # desired mean brightness of the person (0..1)
    light_strength: float = 0.7  # 0..1

    logo: bool = False
    logo_image: str = ""
    logo_position: str = "top-right"
    logo_width: float = 0.12     # fraction of the output width
    logo_opacity: float = 0.9

    nametag: bool = False
    nametag_name: str = "Vorname Nachname"
    nametag_title: str = "Titel / Firma"
    nametag_position: str = "bottom-left"

    def resolve(self, value: str) -> Path:
        path = Path(value)
        return path if path.is_absolute() else PROJECT_DIR / path


EXAMPLE_CONFIG = PROJECT_DIR / "example-config.json"


def load_config(path: Path) -> Config:
    """Read the settings; on first start, create config.json from example-config.json."""
    if not path.exists() and EXAMPLE_CONFIG.exists():
        shutil.copyfile(EXAMPLE_CONFIG, path)
        print(f"{path.name} wurde aus {EXAMPLE_CONFIG.name} angelegt. Dort trägst du deine Einstellungen ein.")
    known = {f.name for f in fields(Config)}
    try:
        data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    except json.JSONDecodeError as error:
        hint = ""
        if "escape" in error.msg:
            hint = ("\nTipp: In Pfaden einen doppelten Backslash oder einen normalen Schrägstrich verwenden,"
                    ' z. B. "C:\\\\Bilder\\\\logo.png" oder "C:/Bilder/logo.png".')
        raise SystemExit(f"{path.name} ist fehlerhaft (Zeile {error.lineno}, Spalte {error.colno}): {error.msg}{hint}")
    unknown = sorted(set(data) - known)
    if unknown:
        raise SystemExit(f"Unbekannte Einstellung(en) in {path.name}: {', '.join(unknown)}")
    _upgrade_background(data)
    if data.get("background_mode", "camera") not in ("camera", "image"):
        raise SystemExit(f'background_mode in {path.name} muss "camera" oder "image" sein.')
    return Config(**data)


def _upgrade_background(data: dict) -> None:
    """Translate settings written before blur became a separate switch.

    Earlier versions had one background_mode: "blur", "image" or "none". Blur now
    applies to whichever background is active, so "blur" means the camera room
    blurred and "none" the camera room sharp. An old "image" stays sharp, as it was.
    """
    legacy = {"blur": ("camera", True), "none": ("camera", False), "image": ("image", False)}
    mode = data.get("background_mode")
    if mode in legacy and "background_blur" not in data:
        data["background_mode"], data["background_blur"] = legacy[mode]
    elif mode in ("blur", "none"):
        data["background_mode"] = "camera"


def save_config(config: Config, path: Path) -> None:
    path.write_text(json.dumps(asdict(config), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
