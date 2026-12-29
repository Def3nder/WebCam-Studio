"""Studio window: large live preview with its quick controls, and a side panel for backgrounds,
overlays and picture settings. Camera and device settings have their own tab."""
import ctypes
import threading
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageTk

from .cameras import list_camera_modes
from .config import Config, save_config
from .engine import Studio
from .framing import MAX_VIEW_ZOOM, manual_crop
from .gpus import gpu_choices, select_gpu
from .models import RVM_HEIGHTS, of_size, rvm_models, size_label, sizes, smdnn_models
from .studio_theme import ACCENT, BG, CARD, LIVE, MUTED, PANEL, TEXT, WARN, font, photo, px, setup
from .widgets import Button, CardList, CircleButton, ScrollArea, Segment, TileGrid, entry, slider_row, switch_row

IMAGE_TYPES = [("Bilder", "*.jpg *.jpeg *.png *.bmp *.webp"), ("Alle Dateien", "*.*")]
ADD, ORIGINAL = "\0add", "\0original"  # tile keys that are not file paths
SIZES = [(960, 540), (1280, 720), (1600, 900), (1920, 1080), (2560, 1440), (3840, 2160)]
CAMERA_SIZES = sorted(SIZES + [(640, 480), (800, 600), (1280, 960)])
OUTPUT_SIZES = [(640, 360), *SIZES]
PANEL_WIDTH = 384
CTRL = 0x0004  # modifier bit in Tk mouse events
ZOOM_STEP = 10  # one press of + or - on the zoom slider
ROOM_COUNTDOWN = 10  # seconds to leave the picture before the empty room is photographed
ADJUST_PREVIEW = 1.2  # seconds the whole picked area stays visible after adjusting it
# overlay: (setting that holds its size, step per wheel notch, smallest, largest)
SIZES_BY_OVERLAY = {"logo": ("logo_width", 0.01, 0.03, 0.4), "nametag": ("nametag_scale", 0.05, 0.5, 2.5)}


def percent(value: float) -> str:
    return f"{value * 100:.0f} %"


class StudioWindow:
    def __init__(self, root: tk.Tk, config: Config, config_path: Path):
        self.root, self.config, self.config_path = root, config, config_path
        self.studio: Studio | None = None
        self._start_error = ""
        self._vars: dict[str, tk.Variable] = {}
        self._save_job = None
        self._drag: dict | None = None
        self._hover: str | None = None
        self._placeholders: tuple = ()
        self._room_shown: tuple | None = None  # what the room section currently shows
        self._room_photo = None
        self._countdown: tuple | None = None  # what is written on the video while the room is photographed
        self._last_frame = None
        self._photo = None
        self._view = (0, 0, 640, 360)  # position and size of the video inside the preview canvas
        self._compact = False
        self._pointer_on_video = False  # the controls on the video only show under the mouse
        self._restore_geometry = ""
        self._cameras: list = []
        self._found_cameras: list | None = None
        self._rates: list[float] = []
        self._page = "background"

        setup(root)
        root.title("Webcam Studio")
        root.protocol("WM_DELETE_WINDOW", self.close)
        width = min(px(1240), root.winfo_screenwidth() - px(40))
        height = min(px(780), root.winfo_screenheight() - px(90))
        self._min_size = (min(px(980), width), min(px(620), height))
        root.minsize(*self._min_size)
        root.geometry(f"{width}x{height}")
        root.columnconfigure(0, weight=1)
        root.columnconfigure(1, minsize=px(PANEL_WIDTH + 16))
        root.rowconfigure(1, weight=1)

        self._build_header()
        self._build_stage()
        self._build_toolbar()
        self._build_panel()
        self._bind_state()
        self._show_page("background")

        root.bind("<Escape>", lambda e: self._set_compact(False))
        root.bind("<Control-s>", lambda e: self._snapshot())
        threading.Thread(target=self._find_cameras, args=(config.camera_backend,), daemon=True).start()
        threading.Thread(target=self._start_studio, daemon=True).start()
        root.after(40, self._update_preview)
        root.after(300, self._update_status)

    # --- settings ---------------------------------------------------------------

    def _setting(self, kind: type, attr: str, then=None) -> tk.Variable:
        """The one Tk variable of a Config attribute; changes are applied at once and saved shortly after."""
        if attr in self._vars:
            return self._vars[attr]
        var = {bool: tk.BooleanVar, int: tk.DoubleVar, float: tk.DoubleVar, str: tk.StringVar}[kind]()
        var.set(getattr(self.config, attr))
        convert = {bool: bool, int: lambda v: int(round(v)), float: lambda v: round(v, 2), str: str}[kind]

        def changed(*_):
            try:
                value = convert(var.get())
            except (tk.TclError, ValueError):
                return
            if value == getattr(self.config, attr):
                return
            setattr(self.config, attr, value)
            if then:
                then()
            self._sync_buttons()  # here, after the setting changed: Tk runs separate traces newest first
            self.schedule_save()

        var.trace_add("write", changed)
        self._vars[attr] = var
        return var

    def schedule_save(self) -> None:
        if self._save_job is not None:
            self.root.after_cancel(self._save_job)
        self._save_job = self.root.after(800, self._save)

    def _save(self) -> None:
        self._save_job = None
        save_config(self.config, self.config_path)

    def _reset_motion(self) -> None:
        if self.studio is not None:
            self.studio.pipeline.reset_motion()

    # --- header -----------------------------------------------------------------

    def _build_header(self) -> None:
        self.header = tk.Frame(self.root, bg=BG)
        self.header.grid(row=0, column=0, columnspan=2, sticky="ew", padx=px(20), pady=(px(14), px(12)))
        tk.Label(self.header, image=photo("icon", "video", ACCENT, px(26)), bg=BG).pack(side="left")
        tk.Label(self.header, text="Webcam Studio", font=font(19, True), bg=BG, fg=TEXT).pack(side="left", padx=px(10))
        self.live_dot = tk.Label(self.header, text="●", bg=BG, fg=MUTED, font=font(13))
        self.live_dot.pack(side="left", padx=(px(14), 0))
        self.live_text = tk.Label(self.header, text="Kamera wird gestartet …", bg=BG, fg=MUTED, font=font(12))
        self.live_text.pack(side="left", padx=px(6))

    # --- preview ------------------------------------------------------------------

    def _build_stage(self) -> None:
        self.canvas = tk.Canvas(self.root, width=px(480), height=px(270), bg=BG, highlightthickness=0)
        self.canvas.grid(row=1, column=0, sticky="nsew", padx=(px(20), px(16)))
        self._image_id = self.canvas.create_image(0, 0, anchor="nw")
        self._text_id = self.canvas.create_text(0, 0, text="Kamera wird gestartet …", fill=MUTED, font=font(15),
                                                justify="center")
        self._outline_id = self.canvas.create_rectangle(0, 0, 0, 0, outline=ACCENT, width=px(2), dash=(6, 4),
                                                        state="hidden")
        self.canvas.bind("<Configure>", lambda e: self._layout_preview())
        self.canvas.bind("<ButtonPress-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)
        self.canvas.bind("<Motion>", self._on_motion)
        self.canvas.bind("<Enter>", lambda e: self._show_video_controls(self._on_video(e)))
        self.canvas.bind("<Leave>", lambda e: self._show_video_controls(False))
        self.canvas.bind("<MouseWheel>", self._on_wheel)

    def _layout_preview(self) -> None:
        cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
        scale = min(cw / self.config.output_width, ch / self.config.output_height)
        w, h = max(1, round(scale * self.config.output_width)), max(1, round(scale * self.config.output_height))
        self._view = ((cw - w) // 2, (ch - h) // 2, w, h)
        self.canvas.coords(self._image_id, self._view[0], self._view[1])
        self.canvas.coords(self._text_id, cw // 2, ch // 2)
        self._last_frame = None
        self._draw_video_controls()

    def _show_video_controls(self, visible: bool) -> None:
        if self._drag is None or visible:
            self._pointer_on_video = visible
            self._draw_video_controls()

    def _draw_video_controls(self) -> None:
        """Buttons and the zoom slider drawn on top of the video."""
        c = self.canvas
        c.delete("overlay")
        x, y, w, h = self._view
        if self.paused and w >= px(220):  # always visible: what you see is what the others see
            bw, bh = px(104), px(28)
            c.create_image(x + w // 2 - bw // 2, y + px(10), anchor="nw", tags="overlay",
                           image=photo("rounded", bw, bh, bh // 2, WARN))
            c.create_text(x + w // 2, y + px(10) + bh // 2, text="Standbild", fill="#10131a", font=font(13, True),
                          tags="overlay")
        self._placeholders = self._off_boxes()
        if w < px(220) or not self._pointer_on_video:
            return
        sx, sy = self._scale()
        for name, (bx, by, bw, bh) in self._placeholders:  # where a switched-off logo or name tag would be
            left, top = x + int(bx / sx), y + int(by / sy)
            width, height = max(int(bw / sx), px(44)), max(int(bh / sy), px(24))
            c.create_image(left, top, anchor="nw", tags="overlay", image=photo(
                "rounded", width, height, px(8), "#10131a80", "#e8ecf4b0", px(1), True))
            c.create_text(left + width // 2, top + height // 2, text="Logo" if name == "logo" else "Name",
                          fill=TEXT, font=font(12), tags="overlay")
        d = px(34)
        buttons = [("compact_view", "expand" if self._compact else "compact", False)]
        if self._compact:
            buttons.append(("pause_view", "play" if self.paused else "pause", False))  # no toolbar in this window
        else:
            buttons.append(("mirror_view", "mirror", self.config.mirror))
            buttons.append(("light_view", "sun", self.config.light))
        for i, (tag, symbol, active) in enumerate(buttons):
            left = x + px(8) + i * (d + px(8))
            c.create_image(left, y + px(8), anchor="nw", tags=("overlay", tag),
                           image=photo("rounded", d, d, d // 2, ACCENT if active else "#10131acc"))
            c.create_image(left + d // 2, y + px(8) + d // 2, tags=("overlay", tag),
                           image=photo("icon", symbol, TEXT, px(18)))
        if self._compact or h < px(240):
            return
        # vertical zoom slider with the auto-zoom switch "A" above it
        length, bar, knob = int(h * 0.45), px(30), px(16)
        left, top = x + px(10), y + (h - length + bar) // 2
        mid = left + bar // 2
        on = self.config.autozoom
        c.create_image(left, top - bar - px(8), anchor="nw", tags=("overlay", "auto_view"),
                       image=photo("rounded", bar, bar, bar // 2, ACCENT if on else "#10131acc"))
        c.create_text(mid, top - bar // 2 - px(8), text="A", fill=TEXT, font=font(14, True),
                      tags=("overlay", "auto_view"))
        c.create_image(left, top, anchor="nw", tags=("overlay", "zoom"),
                       image=photo("rounded", bar, length, bar // 2, "#10131aaa"))
        self._zoom_track = (top + px(28), top + length - px(28))
        c.create_image(mid, top + px(14), tags=("overlay", "zoom"), image=photo("icon", "plus", TEXT, px(13)))
        c.create_image(mid, top + length - px(14), tags=("overlay", "zoom"), image=photo("icon", "minus", TEXT, px(13)))
        y0, y1 = self._zoom_track
        c.create_line(mid, y0, mid, y1, fill="#5b6578", width=px(3), tags=("overlay", "zoom"))
        ky = y1 - self.config.autozoom_zoom / 100.0 * (y1 - y0)
        if on:
            c.create_line(mid, ky, mid, y1, fill=ACCENT, width=px(3), tags=("overlay", "zoom"))
        c.create_image(mid, ky, tags=("overlay", "zoom"), image=photo(
            "rounded", knob, knob, knob // 2, "#ffffff" if on else "#8d99ae"))

    def _off_boxes(self) -> tuple:
        """(name, box) of logo and name tag where they are switched off."""
        if self.studio is None:
            return ()
        boxes = self.studio.pipeline.overlay_boxes
        return tuple((name, boxes[name]) for name in ("logo", "nametag")
                     if name in boxes and not getattr(self.config, name))

    def _control_at(self, event) -> str | None:
        for item in reversed(self.canvas.find_overlapping(event.x, event.y, event.x, event.y)):
            for tag in self.canvas.gettags(item):
                if tag in ("compact_view", "mirror_view", "light_view", "pause_view", "auto_view", "zoom"):
                    return tag
        return None

    def _set_zoom(self, event) -> None:
        y0, y1 = self._zoom_track
        value = min(max((y1 - event.y) / max(y1 - y0, 1), 0.0), 1.0)
        self._setting(bool, "autozoom").set(True)  # using the slider means zooming
        self._setting(int, "autozoom_zoom").set(value * 100)

    def _step_zoom(self, direction: int) -> None:
        self._setting(bool, "autozoom").set(True)
        value = min(max(self.config.autozoom_zoom + direction * ZOOM_STEP, 0), 100)
        self._setting(int, "autozoom_zoom").set(value)

    def _scale(self) -> tuple[float, float]:
        return self.config.output_width / self._view[2], self.config.output_height / self._view[3]

    def _output_point(self, event) -> tuple[float, float]:
        sx, sy = self._scale()
        return (event.x - self._view[0]) * sx, (event.y - self._view[1]) * sy

    def _hit(self, event) -> str | None:
        if self.studio is None:
            return None
        x, y = self._output_point(event)
        for name in ("nametag", "logo"):
            box = self.studio.pipeline.overlay_boxes.get(name)
            if box and box[0] <= x <= box[0] + box[2] and box[1] <= y <= box[1] + box[3]:
                return name
        return None

    # framing by hand: wheel and drag on the free picture area -------------------
    # With a background picture they move the picture; holding Ctrl they move the camera image.

    def _on_video(self, event) -> bool:
        x, y, w, h = self._view
        return x <= event.x <= x + w and y <= event.y <= y + h

    def _target(self, event) -> str:
        """What the mouse moves: the "picture" behind you or the "camera" image."""
        c = self.config
        shown = (c.background_mode == "image" and c.background_image and self.studio is not None
                 and self.studio.pipeline.background_image.source_size)
        return "picture" if shown and not event.state & CTRL else "camera"

    def _frame(self, target: str) -> tuple[float, float, float]:
        """(zoom, centre x, centre y) as currently shown."""
        c = self.config
        if target == "camera":
            return c.view_zoom, c.view_x, c.view_y
        zoom, cx, cy = c.background_frame()
        dx, dy = self._followed(zoom)
        x, y, w, h = self._crop_of(target, zoom, cx + dx, cy + dy)
        return zoom, x + w / 2, y + h / 2

    def _followed(self, zoom: float) -> tuple[float, float]:
        """How far the picture is moved along right now, as fractions of the picture."""
        if self.studio is None or not self.config.background_follow:
            return 0.0, 0.0
        _, _, w, h = self._crop_of("picture", zoom, 0.5, 0.5)
        fx, fy = self.studio.pipeline.follow
        return fx * w, fy * h

    def _crop_of(self, target: str, zoom: float, cx: float, cy: float) -> tuple[float, ...]:
        """The part these values show, as fractions (x, y, w, h) of the picture or camera image."""
        c = self.config
        pipeline = self.studio.pipeline if self.studio is not None else None
        if target == "picture":
            size = pipeline.background_image.source_size
        else:
            size = pipeline.frame_size if pipeline else None
        W, H = size or (c.camera_width, c.camera_height)
        x, y, w, h = manual_crop(W, H, c.output_width / c.output_height, zoom, cx, cy)
        return x / W, y / H, w / W, h / H

    def _can_move(self, target: str) -> bool:
        if target == "camera":
            return self.config.view_zoom > 1.01
        _, _, w, h = self._crop_of(target, *self._frame(target))
        return w < 0.995 or h < 0.995

    def _set_frame(self, target: str, zoom: float, cx: float, cy: float, hold: float = ADJUST_PREVIEW) -> None:
        """Pick the part by hand. For the camera the auto-zoom stays on and follows inside it; while
        adjusting, all of that part is shown for `hold` seconds, so that you see what you are choosing."""
        c = self.config
        zoom = min(max(zoom, 1.0), MAX_VIEW_ZOOM)
        if zoom < 1.001:
            zoom = 1.0
            if target == "camera":
                cx, cy = 0.5, 0.5
        x, y, w, h = self._crop_of(target, zoom, cx, cy)
        zoom, cx, cy = round(zoom, 3), round(x + w / 2, 4), round(y + h / 2, 4)
        if target == "picture":
            dx, dy = self._followed(zoom)  # stored without the movement, which is added again when drawing
            c.background_frames[c.background_image] = [zoom, round(cx - dx, 4), round(cy - dy, 4)]
        else:
            c.view_zoom, c.view_x, c.view_y = zoom, cx, cy
            if self.studio is not None:
                self.studio.pipeline.show_area(hold)
        self.schedule_save()

    def _zoom_frame(self, event, notches: int) -> None:
        target = self._target(event)
        zoom, cx, cy = self._frame(target)
        new_zoom = min(max(zoom * 1.1 ** notches, 1.0), MAX_VIEW_ZOOM)
        if abs(new_zoom - zoom) < 0.001:
            return
        # Keep the spot under the mouse where it is.
        u, v = (event.x - self._view[0]) / self._view[2], (event.y - self._view[1]) / self._view[3]
        if target == "camera" and self.studio is not None:
            x, y, w, h = self.studio.pipeline.visible
        else:
            x, y, w, h = self._crop_of(target, zoom, cx, cy)
        _, _, new_w, new_h = self._crop_of(target, new_zoom, cx, cy)
        self._set_frame(target, new_zoom, x + u * w - u * new_w + new_w / 2, y + v * h - v * new_h + new_h / 2)

    def _drag_frame(self, event) -> None:
        drag = self._drag
        target, (zoom, cx, cy) = drag["target"], drag["start"]
        dx, dy = event.x - drag["x"], event.y - drag["y"]
        _, _, w, h = self._crop_of(target, zoom, cx, cy)
        # The picture follows the mouse, so the visible part moves the other way.
        self._set_frame(target, zoom, cx - dx / self._view[2] * w, cy - dy / self._view[3] * h,
                        hold=float("inf"))

    def _reset_view(self) -> None:
        self._set_frame("camera", 1.0, 0.5, 0.5)

    def _reset_background_frame(self) -> None:
        self.config.background_frames[self.config.background_image] = [1.0, 0.5, 0.5]
        self.schedule_save()

    def _on_motion(self, event) -> None:
        if self._drag is None:
            # The canvas is larger than the video: the controls belong to the video only.
            if self._on_video(event) != self._pointer_on_video:
                self._show_video_controls(self._on_video(event))
            control = self._control_at(event)
            self._hover = None if control else self._hit(event)
            movable = self._hover or (self._on_video(event) and self._can_move(self._target(event)))
            self.canvas.configure(cursor="hand2" if control else "fleur" if movable else "")

    def _on_press(self, event) -> None:
        control = self._control_at(event)
        if control == "compact_view":
            self._set_compact(not self._compact)
        elif control == "pause_view":
            self._toggle_pause()
        elif control in ("mirror_view", "light_view", "auto_view"):
            self._flip({"mirror_view": "mirror", "light_view": "light", "auto_view": "autozoom"}[control])
        elif control == "zoom":
            y0, y1 = self._zoom_track
            if event.y < y0 - px(8):
                self._step_zoom(1)
            elif event.y > y1 + px(8):
                self._step_zoom(-1)
            else:
                self._drag = {"item": "zoom"}
                self._set_zoom(event)
        else:
            start = {"x": event.x, "y": event.y, "moved": False}
            item = self._hit(event)
            if item is not None:
                x, y = self._output_point(event)
                self._drag = start | {"item": item,
                                      "dx": x / self.config.output_width - getattr(self.config, f"{item}_x"),
                                      "dy": y / self.config.output_height - getattr(self.config, f"{item}_y")}
            elif self._on_video(event):
                target = self._target(event)
                if self._can_move(target):
                    self._drag = start | {"item": "frame", "target": target, "start": self._frame(target)}

    def _on_drag(self, event) -> None:
        drag = self._drag
        if drag is None:
            return
        item = drag["item"]
        if item == "zoom":
            self._set_zoom(event)
            return
        if not drag["moved"] and abs(event.x - drag["x"]) + abs(event.y - drag["y"]) < px(4):
            return  # still a click
        drag["moved"] = True
        if item == "frame":
            self._drag_frame(event)
            return
        x, y = self._output_point(event)
        setattr(self.config, f"{item}_x", min(max(x / self.config.output_width - drag["dx"], 0.0), 1.0))
        setattr(self.config, f"{item}_y", min(max(y / self.config.output_height - drag["dy"], 0.0), 1.0))

    def _on_release(self, _event) -> None:
        drag = self._drag
        if drag is None:
            return
        self._drag = None
        item = drag["item"]
        if item in ("logo", "nametag") and not drag["moved"]:  # a click switches it on or off
            self._quick_logo() if item == "logo" else self._quick_nametag()
        elif item == "frame" and drag["moved"] and drag["target"] == "camera" and self.studio is not None:
            self.studio.pipeline.show_area(ADJUST_PREVIEW)
        self.schedule_save()
        x, y = self.canvas.winfo_pointerxy()
        pointer = tk.Event()
        pointer.x, pointer.y = x - self.canvas.winfo_rootx(), y - self.canvas.winfo_rooty()
        if self.canvas.winfo_containing(x, y) is not self.canvas or not self._on_video(pointer):
            self._show_video_controls(False)  # released outside the video

    def _on_wheel(self, event) -> None:
        notches = int(event.delta / 120) or (1 if event.delta > 0 else -1)
        item = self._hit(event)
        if item is None:
            if self._on_video(event) and not self._control_at(event):
                self._zoom_frame(event, notches)
            return
        attr, step, low, high = SIZES_BY_OVERLAY[item]
        self._setting(float, attr).set(min(max(getattr(self.config, attr) + notches * step, low), high))
        self._hover = item

    # --- compact view ---------------------------------------------------------------

    def _show_chrome(self, visible: bool) -> None:
        for widget in (self.header, self.toolbar, self.status, self.panel):
            widget.grid() if visible else widget.grid_remove()
        self.root.columnconfigure(1, minsize=px(PANEL_WIDTH + 16) if visible else 0)
        pad = (px(20), px(16)) if visible else 0
        self.canvas.grid_configure(padx=pad, rowspan=1 if visible else 3, row=1 if visible else 0)

    def _set_compact(self, active: bool) -> None:
        """A small always-on-top window that shows only the picture."""
        if active == self._compact:
            return
        self._compact = active
        if active:
            self._restore_geometry = self.root.geometry()
            if self.root.state() == "zoomed":
                self.root.state("normal")
                self._restore_geometry = "zoomed"
            self._show_chrome(False)
            width = px(420)
            height = round(width * self.config.output_height / self.config.output_width)
            self.root.minsize(px(240), px(135))
            self.root.geometry(f"{width}x{height}")
        else:
            self._show_chrome(True)
            self.root.minsize(*self._min_size)
            if self._restore_geometry == "zoomed":
                self.root.state("zoomed")
            else:
                self.root.geometry(self._restore_geometry)
        self.root.attributes("-topmost", active)
        self.root.after(50, self._layout_preview)

    # --- toolbar under the preview --------------------------------------------------

    def _build_toolbar(self) -> None:
        self.toolbar = tk.Frame(self.root, bg=BG)
        self.toolbar.grid(row=2, column=0, sticky="ew", padx=(px(20), px(16)), pady=(px(10), 0))
        self.toolbar.columnconfigure(0, weight=1)
        self.pause_button = CircleButton(self.toolbar, "pause", self._toggle_pause, size=56, bg=BG, primary=True)
        self.pause_button.grid(row=0, column=0)
        self.status = tk.Label(self.root, bg=BG, fg=MUTED, font=font(11), anchor="w", justify="left")
        self.status.grid(row=3, column=0, sticky="ew", padx=(px(20), px(16)), pady=(px(6), px(10)))

    def _flip(self, attr: str) -> None:
        var = self._setting(bool, attr)
        var.set(not var.get())

    @property
    def paused(self) -> bool:
        return self.studio is not None and self.studio.paused

    def _toggle_pause(self) -> None:
        studio = self.studio
        if studio is None or (not studio.paused and studio.latest_output is None):
            return
        studio.paused = not studio.paused
        self.pause_button.set(icon="play" if studio.paused else "pause")
        self._draw_video_controls()
        self._show_live_state()

    def _quick_logo(self) -> None:
        if not self.config.logo_image:  # nothing to show yet: open the logo page instead
            self._open_elements("logo")
            return
        self._flip("logo")

    def _quick_nametag(self) -> None:
        if not (self.config.nametag_name or self.config.nametag_title):
            self._open_elements("nametag")
            return
        self._flip("nametag")

    def _snapshot(self) -> None:
        if self.studio is None or self.studio.latest_output is None:
            return
        frame = self.studio.latest_output
        name = filedialog.asksaveasfilename(parent=self.root, title="Schnappschuss speichern", defaultextension=".png",
                                            initialfile=datetime.now().strftime("Webcam-%Y-%m-%d_%H-%M-%S.png"),
                                            filetypes=[("PNG", "*.png")])
        if name:
            try:
                Image.fromarray(frame).save(name)
            except OSError as error:
                messagebox.showerror("Speichern fehlgeschlagen", str(error))

    # --- side panel -----------------------------------------------------------------

    def _build_panel(self) -> None:
        self.panel = tk.Frame(self.root, bg=PANEL, width=px(PANEL_WIDTH))
        self.panel.grid(row=1, column=1, rowspan=3, sticky="nsew", padx=(0, px(16)), pady=(0, px(14)))
        self.panel.pack_propagate(False)
        nav = tk.Frame(self.panel, bg=PANEL)
        nav.pack(fill="x", pady=(px(12), px(6)))
        self._nav, self._pages = {}, {}
        for column, (key, symbol, title) in enumerate((("background", "picture", "Hintergrund"),
                                                       ("elements", "layers", "Elemente"),
                                                       ("picture", "wand", "Bild"),
                                                       ("camera", "video", "Kamera"))):
            button = CircleButton(nav, symbol, lambda k=key: self._show_page(k), label=title)
            button.grid(row=0, column=column)
            nav.columnconfigure(column, weight=1)
            self._nav[key] = button
        for key, build in (("background", self._background_page), ("elements", self._elements_page),
                           ("picture", self._picture_page), ("camera", self._camera_page)):
            area = ScrollArea(self.panel)
            build(area.body)
            self._pages[key] = area

    def _show_page(self, key: str) -> None:
        self._page = key
        for name, page in self._pages.items():
            if name == key:
                page.pack(fill="both", expand=True, padx=(px(16), px(6)), pady=(px(6), px(12)))
            else:
                page.pack_forget()
        for name, button in self._nav.items():
            button.set(active=name == key)
        if key == "camera" and self.studio is not None:
            self._model_changed()  # files may have been added or removed meanwhile

    @staticmethod
    def _heading(parent, text: str, top: int = 16) -> None:
        tk.Label(parent, text=text, bg=PANEL, fg=TEXT, font=font(15, True), anchor="w").pack(
            fill="x", pady=(px(top), px(8)))

    @staticmethod
    def _hint(parent, text: str) -> tk.Label:
        label = tk.Label(parent, text=text, bg=PANEL, fg=MUTED, font=font(11), anchor="w", justify="left",
                         wraplength=px(PANEL_WIDTH - 44))
        label.pack(fill="x", pady=(px(8), 0))
        return label

    # background -----------------------------------------------------------------------

    def _background_page(self, page) -> None:
        blur = self._setting(bool, "background_blur", then=self._update_blur_slider)
        switch_row(page, "Hintergrund weichzeichnen", blur).pack(fill="x", pady=(px(4), px(6)))
        holder = tk.Frame(page, bg=PANEL)
        holder.pack(fill="x")
        strength = self._setting(int, "blur_strength")
        self.blur_slider = slider_row(holder, "Stärke", strength, 5, 60, lambda v: f"{v:.0f}")
        self._update_blur_slider()

        self._heading(page, "Hintergründe")
        self.bg_tiles = TileGrid(page, self._select_background, self._remove_background)
        self.bg_tiles.pack(fill="x")
        self._refresh_backgrounds()
        self._hint(page, "„+“ fügt eigene Bilder hinzu, „×“ auf einer Kachel entfernt sie.")
        follow = self._setting(bool, "background_follow")
        switch_row(page, "Bild mit Bewegungen mitführen", follow).pack(fill="x", pady=(px(16), 0))
        self._hint(page, "Wandert mit, wenn sich der Kamera-Ausschnitt bewegt (Auto-Zoom oder Strg + Ziehen), "
                         "soweit das Bild Spielraum hat. Mehr Bild-Zoom (Mausrad) gibt ihm mehr.")

    def _update_blur_slider(self) -> None:
        if self.config.background_blur:
            self.blur_slider.pack(fill="x")
        else:
            self.blur_slider.pack_forget()
            self.blur_slider.master.configure(height=1)

    def _background_key(self) -> str:
        return self.config.background_image if self.config.background_mode == "image" else ORIGINAL

    def _refresh_backgrounds(self) -> None:
        tiles = [{"key": ORIGINAL, "icon": "person", "label": "Original"}]
        tiles += [{"key": p, "image": p, "removable": True} for p in self.config.backgrounds]
        tiles.append({"key": ADD, "add": True})
        self.bg_tiles.set_tiles(tiles, self._background_key())

    def _select_background(self, key: str) -> None:
        if key == ADD:
            added = self._add_files(self.config.backgrounds, "Hintergrundbilder auswählen")
            if not added:
                return
            key = added[-1]
            self.config.background_image = key
            self._setting(str, "background_mode").set("image")
            self._refresh_backgrounds()
        elif key == ORIGINAL:
            self._setting(str, "background_mode").set("camera")
        else:
            self.config.background_image = key
            self._setting(str, "background_mode").set("image")  # choosing a picture means using it
        self.bg_tiles.select(self._background_key())
        self.schedule_save()

    def _remove_background(self, path: str) -> None:
        if path in self.config.backgrounds:
            self.config.backgrounds.remove(path)
            self.config.background_frames.pop(path, None)
        if path == self.config.background_image:
            self.config.background_image = ""
            self._setting(str, "background_mode").set("camera")
        self._refresh_backgrounds()
        self.schedule_save()

    # logo and name tag ------------------------------------------------------------------

    def _elements_page(self, page) -> None:
        self.element_tabs = Segment(page, [("logo", "Logo"), ("nametag", "Namensschild")], self._show_element)
        self.element_tabs.pack(fill="x", pady=(px(4), px(12)))
        self._element_frames = {"logo": tk.Frame(page, bg=PANEL), "nametag": tk.Frame(page, bg=PANEL)}
        self._logo_section(self._element_frames["logo"])
        self._nametag_section(self._element_frames["nametag"])
        self._show_element("logo")

    def _show_element(self, key: str) -> None:
        for name, frame in self._element_frames.items():
            if name == key:
                frame.pack(fill="x")
            else:
                frame.pack_forget()

    def _open_elements(self, key: str) -> None:
        self._show_page("elements")
        self.element_tabs.select(key)

    def _logo_section(self, page) -> None:
        switch_row(page, "Logo anzeigen", self._setting(bool, "logo")).pack(fill="x", pady=(0, px(12)))
        self.logo_tiles = TileGrid(page, self._select_logo, self._remove_logo)
        self.logo_tiles.pack(fill="x", pady=(0, px(14)))
        self._refresh_logos()
        slider_row(page, "Größe", self._setting(float, "logo_width"), *SIZES_BY_OVERLAY["logo"][2:], percent).pack(fill="x")
        slider_row(page, "Deckkraft", self._setting(float, "logo_opacity"), 0.1, 1.0, percent).pack(
            fill="x", pady=(px(8), 0))
        self._hint(page, "In der Vorschau: mit der Maus verschieben, mit dem Mausrad vergrößern oder verkleinern. "
                         "PNG mit transparentem Hintergrund sieht am besten aus.")

    def _refresh_logos(self) -> None:
        tiles = [{"key": p, "image": p, "fit": True, "removable": True} for p in self.config.logos]
        tiles.append({"key": ADD, "add": True})
        self.logo_tiles.set_tiles(tiles, self.config.logo_image)

    def _select_logo(self, key: str) -> None:
        if key == ADD:
            added = self._add_files(self.config.logos, "Logos auswählen")
            if not added:
                return
            key = added[-1]
            self.config.logo_image = key
            self._refresh_logos()
        self.config.logo_image = key
        self.logo_tiles.select(key)
        self._setting(bool, "logo").set(True)  # choosing a logo means showing it
        self._sync_buttons()
        self.schedule_save()

    def _remove_logo(self, path: str) -> None:
        logos = self.config.logos
        if path not in logos:
            return
        index = logos.index(path)
        logos.remove(path)
        if path == self.config.logo_image:
            self.config.logo_image = logos[min(index, len(logos) - 1)] if logos else ""
            if not logos:
                self._setting(bool, "logo").set(False)
        self._refresh_logos()
        self._sync_buttons()
        self.schedule_save()

    def _nametag_section(self, page) -> None:
        switch_row(page, "Namensschild anzeigen", self._setting(bool, "nametag")).pack(fill="x", pady=(0, px(12)))
        self.tag_list = CardList(page, self._select_nametag, self._delete_nametag)
        self.tag_list.pack(fill="x")
        Button(page, "Neues Namensschild", self._new_nametag, "plus", bg=PANEL, stretch=True).pack(
            fill="x", pady=(px(8), px(14)))
        self._tag_name, self._tag_title = tk.StringVar(), tk.StringVar()
        self._filling_tag = False
        tk.Label(page, text="Name", bg=PANEL, fg=MUTED, font=font(12), anchor="w").pack(fill="x")
        self.name_entry = entry(page, self._tag_name)
        self.name_entry.pack(fill="x", pady=(px(2), px(8)))
        tk.Label(page, text="Titel / Firma", bg=PANEL, fg=MUTED, font=font(12), anchor="w").pack(fill="x")
        entry(page, self._tag_title).pack(fill="x", pady=(px(2), 0))
        slider_row(page, "Größe", self._setting(float, "nametag_scale"), *SIZES_BY_OVERLAY["nametag"][2:], percent).pack(
            fill="x", pady=(px(12), 0))
        self._hint(page, "In der Vorschau: mit der Maus verschieben, mit dem Mausrad vergrößern oder verkleinern.")
        current = {"name": self.config.nametag_name, "title": self.config.nametag_title}
        self._tag_index = self.config.nametags.index(current) if current in self.config.nametags else None
        self._refresh_nametags()
        self._tag_name.trace_add("write", lambda *_: self._edit_nametag())
        self._tag_title.trace_add("write", lambda *_: self._edit_nametag())

    def _refresh_nametags(self) -> None:
        self.tag_list.set_items([(t["name"], t.get("title", "")) for t in self.config.nametags], self._tag_index)
        self._filling_tag = True
        self._tag_name.set(self.config.nametag_name)
        self._tag_title.set(self.config.nametag_title)
        self._filling_tag = False

    def _use_nametag(self, index: int | None) -> None:
        self._tag_index = index
        tag = self.config.nametags[index] if index is not None else {"name": "", "title": ""}
        self.config.nametag_name, self.config.nametag_title = tag["name"], tag.get("title", "")
        self._refresh_nametags()
        self._sync_buttons()
        self.schedule_save()

    def _select_nametag(self, index: int) -> None:
        self._use_nametag(index)

    def _new_nametag(self) -> None:
        self.config.nametags.append({"name": "Neuer Name", "title": ""})
        self._use_nametag(len(self.config.nametags) - 1)
        self.name_entry.field.focus_set()
        self.name_entry.field.select_range(0, "end")

    def _edit_nametag(self) -> None:
        """Typing changes the selected name tag directly; typing without a selection creates one."""
        if self._filling_tag:
            return
        tag = {"name": self._tag_name.get(), "title": self._tag_title.get()}
        if self._tag_index is None:
            self.config.nametags.append(tag)
            self._tag_index = len(self.config.nametags) - 1
        else:
            self.config.nametags[self._tag_index] = tag
        self.config.nametag_name, self.config.nametag_title = tag["name"], tag["title"]
        self.tag_list.set_items([(t["name"], t.get("title", "")) for t in self.config.nametags], self._tag_index)
        self._sync_buttons()
        self.schedule_save()

    def _delete_nametag(self, index: int) -> None:
        del self.config.nametags[index]
        if not self.config.nametags:
            self._setting(bool, "nametag").set(False)
            self._use_nametag(None)
            return
        selected = self._tag_index
        if selected is None or selected == index:
            selected = min(index, len(self.config.nametags) - 1)
        elif selected > index:
            selected -= 1
        self._use_nametag(selected)

    # picture settings ---------------------------------------------------------------------

    def _picture_page(self, page) -> None:
        mirror = self._setting(bool, "mirror", then=self._mirror_changed)
        switch_row(page, "Bild spiegeln", mirror).pack(fill="x", pady=(px(4), 0))
        self._heading(page, "Zoom", 20)
        zoom = self._setting(bool, "autozoom", then=self._zoom_changed)
        switch_row(page, "Automatisch auf den Kopf zoomen", zoom).pack(fill="x", pady=(0, px(10)))
        slider_row(page, "Zoomstärke", self._setting(int, "autozoom_zoom", then=self._draw_video_controls), 0, 100,
                   lambda v: f"{v:.0f}").pack(fill="x")
        slider_row(page, "Nachführtempo", self._setting(int, "autozoom_speed"), 0, 100, lambda v: f"{v:.0f}").pack(
            fill="x", pady=(px(8), 0))
        self._hint(page, "Mausrad auf einer freien Fläche im Bild vergrößert, Ziehen verschiebt: das "
                         "Hintergrundbild, mit gedrückter Strg-Taste (oder ohne Bild) das Kamerabild. Der "
                         "Auto-Zoom folgt dir nur innerhalb des Kamera-Ausschnitts.")
        Button(page, "Ganzes Kamerabild zeigen", self._reset_view, bg=PANEL, stretch=True).pack(
            fill="x", pady=(px(8), 0))
        Button(page, "Ganzes Hintergrundbild zeigen", self._reset_background_frame, bg=PANEL, stretch=True).pack(
            fill="x", pady=(px(8), 0))
        self._heading(page, "Licht", 20)
        light = self._setting(bool, "light")
        switch_row(page, "Licht verbessern", light).pack(fill="x", pady=(0, px(10)))
        slider_row(page, "Zielhelligkeit", self._setting(float, "light_target"), 0.2, 0.8, percent).pack(fill="x")
        slider_row(page, "Stärke", self._setting(float, "light_strength"), 0.0, 1.0, percent).pack(
            fill="x", pady=(px(8), 0))
        Button(page, "Zoom und Licht auf Standard", self._reset_picture, bg=PANEL, stretch=True).pack(
            fill="x", pady=(px(20), 0))

    def _mirror_changed(self) -> None:
        self._room_shown = None  # its little picture is shown the way you see yourself
        self.config.view_x = round(1.0 - self.config.view_x, 4)  # keep showing the same part of the room
        self._reset_motion()
        self._draw_video_controls()

    def _zoom_changed(self) -> None:
        self._reset_motion()
        self._draw_video_controls()

    def _reset_picture(self) -> None:
        defaults = Config()
        for attr in ("autozoom_zoom", "autozoom_speed", "light_target", "light_strength"):
            self._vars[attr].set(getattr(defaults, attr))

    # camera and devices -----------------------------------------------------------------

    def _camera_page(self, page) -> None:
        self._heading(page, "Kamera", 4)
        self.camera_menu = ttk.Combobox(page, state="disabled", font=font(13))
        self.camera_menu.set("Kameras werden gesucht …")
        self.camera_menu.pack(fill="x", pady=(0, px(8)))
        self.camera_menu.bind("<<ComboboxSelected>>", lambda e: self._select_camera(self.camera_menu.current()))
        self.capture_menu = self._menu(page, "Kameraauflösung", CAMERA_SIZES, "camera")
        self.capture_label = self._hint(page, "")
        self.fps_label = tk.Label(page, text="Bildrate (FPS)", bg=PANEL, fg=MUTED, font=font(12), anchor="w")
        self.fps_label.pack(fill="x", pady=(px(8), px(2)))
        self.fps_menu = ttk.Combobox(page, state="disabled", font=font(13))
        self.fps_menu.pack(fill="x")
        self.fps_menu.bind("<<ComboboxSelected>>", self._select_fps)

        self._heading(page, "Ausgabe", 20)
        self._menu(page, "Ausgabeauflösung", OUTPUT_SIZES, "output")
        self.vcam_label = self._hint(page, "")

        self._heading(page, "KI-Berechnung", 20)
        self._model_section(page)
        gpus = gpu_choices(self.config.dml_device_id)
        device = ttk.Combobox(page, values=[gpu.name for gpu in gpus], state="readonly", font=font(13))
        device.current(gpus.index(select_gpu(self.config.dml_device_id)))
        device.bind("<<ComboboxSelected>>", lambda e: self._select_device(gpus[device.current()].device_id))
        device.pack(fill="x")
        self._hint(page, "Ohne Grafikkarte ist die KI deutlich langsamer. Wie schnell jede Wahl ist, zeigt der "
                         "Befehl python -m webcam_studio --benchmark")

    def _model_section(self, page) -> None:
        """Choice of the AI model. Only what the files in models/ offer is shown (see _update_models)."""
        self.model_box = tk.Frame(page, bg=PANEL)
        self.model_box.pack(fill="x")
        self.model_choice = Segment(self.model_box, [("", "")], self._select_model)
        self.size_label = tk.Label(self.model_box, text="Größe", bg=PANEL, fg=MUTED, font=font(12), anchor="w")
        self.size_choice = Segment(self.model_box, [("", "")], self._select_size)
        self.chair_row = switch_row(self.model_box, "Stuhl entfernen",
                                    self._setting(bool, "smdnn_remove_chair", then=self._model_changed))
        self.room_row = switch_row(self.model_box, "Raumabgleich",
                                   self._setting(bool, "smdnn_room", then=self._model_changed))
        self._room_section(self.model_box)
        self._update_models()

    def _update_models(self) -> None:
        """Look into the folder and offer what is there."""
        c = self.config
        models = smdnn_models(c)
        smdnn = bool(models) and c.model == "smdnn"
        variants = of_size(c, models) if smdnn else []
        self._room_offered = len({m.uses_room for m in variants}) == 2
        for widget in self.model_box.winfo_children():
            widget.pack_forget()
        self.model_box.configure(height=1)  # an empty frame would keep its last height
        offered = rvm_models(c) + ([("smdnn", "SMDNN")] if models else [])
        if len(offered) > 1:
            self.model_choice.show(offered, "smdnn" if smdnn else c.model_path)
            self.model_choice.pack(fill="x", pady=(0, px(10)))
        if smdnn:
            choices, chosen = [(s, size_label(s)) for s in sizes(models)], variants[0].size
        else:
            choices, chosen = [(str(h), str(h)) for h in RVM_HEIGHTS], str(c.matting_height)
        if len(choices) > 1:
            self.size_choice.show(choices, chosen)
            self.size_label.pack(fill="x", pady=(0, px(2)))
            self.size_choice.pack(fill="x", pady=(0, px(12)))
        if len({m.removes_chair for m in variants}) == 2:
            self.chair_row.pack(fill="x", pady=(0, px(10)))
        if self._room_offered:
            self.room_row.pack(fill="x", pady=(0, px(12)))
        self._room_shown = None
        if self.studio is not None:
            self._update_room()

    def _select_model(self, key: str) -> None:
        """key: "smdnn" or the path of a Robust Video Matting file."""
        self.config.model = "smdnn" if key == "smdnn" else "rvm"
        if key != "smdnn":
            self.config.model_path = key
        self._model_changed()

    def _select_size(self, key: str) -> None:
        if self.config.model == "smdnn" and smdnn_models(self.config):
            self.config.smdnn_size = key
        else:
            self.config.matting_height = int(key)
        self._model_changed()

    def _model_changed(self) -> None:
        self._update_models()
        self._load_model()

    def _room_section(self, page) -> None:
        """Only shown while "Raumabgleich" is switched on."""
        self.room_box = tk.Frame(page, bg=PANEL)
        self.room_picture = tk.Label(self.room_box, bg=PANEL)
        self.room_button = Button(self.room_box, "Raumbild aufnehmen", self._photograph_room, "video", bg=PANEL,
                                  stretch=True)
        self.room_button.pack(fill="x")
        self.room_remove = Button(self.room_box, "Raumbild löschen", self._remove_room, bg=PANEL, stretch=True)
        self.room_hint = self._hint(self.room_box, "")

    def _photograph_room(self) -> None:
        studio = self.studio
        if studio is None:
            return
        if studio.room_seconds is not None:
            studio.cancel_room()
        else:
            if studio.paused:
                self._toggle_pause()  # the still picture cannot show the empty room
            studio.start_room(ROOM_COUNTDOWN)
        self._update_room()

    def _remove_room(self) -> None:
        if self.studio is not None:
            self.studio.pipeline.set_room(None)
            self.studio.room_message = ""
            self._update_room()
            self._load_model()  # back to the variant without a room

    def _update_room(self) -> None:
        studio = self.studio
        uses, room = self._room_offered and self.config.smdnn_room, studio.pipeline.room
        busy = studio.room_seconds is not None
        shown = (uses, busy, id(room) if room is not None else None, studio.room_message)
        if shown == self._room_shown:
            return
        if self._room_shown and self._room_shown[1] and not busy and studio.room_message:
            self.root.bell()  # you are out of the picture and may not see the window
        self._room_shown = shown
        if not uses:
            self.room_box.pack_forget()
            return
        self.room_box.pack(fill="x", pady=(0, px(12)), after=self.room_row)
        self.room_button.set(text="Abbrechen" if busy else "Raumbild neu aufnehmen" if room is not None
                             else "Raumbild aufnehmen")
        self.room_picture.pack_forget()
        self.room_remove.pack_forget()
        if room is not None:
            width = px(PANEL_WIDTH - 44)
            small = cv2.resize(room, (width, round(width * room.shape[0] / room.shape[1])), interpolation=cv2.INTER_AREA)
            if self.config.mirror:
                small = cv2.flip(small, 1)
            self._room_photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))
            self.room_picture.configure(image=self._room_photo)
            self.room_picture.pack(fill="x", pady=(0, px(8)), before=self.room_button)
            self.room_remove.pack(fill="x", pady=(px(8), 0), after=self.room_button)
        self.room_hint.configure(text=studio.room_message or (
            "Stimmt der Raum nicht mehr, zum Beispiel nach dem Umstellen der Kamera, nimm das Bild neu auf."
            if room is not None else
            f"Für den Abgleich fehlt noch ein Bild deines leeren Raums. Bis dahin arbeitet das Modell ohne ihn. Nach "
            f"dem Klick hast du {ROOM_COUNTDOWN} Sekunden, um aus dem Bild zu gehen."))

    def _draw_countdown(self) -> None:
        """Large on the video, readable from a distance."""
        left = self.studio.room_seconds if self.studio is not None else None
        text = None if left is None else "Bitte draußen bleiben …" if left == 0 else f"{int(left) + 1}"
        if (text, self._view) == self._countdown:
            return
        self._countdown = (text, self._view)
        self.canvas.delete("countdown")
        if text is None:
            return
        x, y, w, h = self._view
        middle, bw, bh = (x + w // 2, y + h // 2), min(px(420), w), min(px(190), h)
        self.canvas.create_image(*middle, tags="countdown", image=photo("rounded", bw, bh, px(18), "#10131ad0"))
        self.canvas.create_text(middle[0], middle[1] - (bh // 7 if left else 0), text=text, fill=TEXT, tags="countdown",
                                font=font(80 if left else 22, True))
        if left:
            self.canvas.create_text(middle[0], middle[1] + bh // 3, fill=TEXT, font=font(16), tags="countdown",
                                    text="Bitte aus dem Bild gehen")

    def _menu(self, page, label: str, sizes: list[tuple[int, int]], target: str) -> ttk.Combobox:
        width, height = f"{target}_width", f"{target}_height"
        selected = getattr(self.config, width), getattr(self.config, height)
        choices = sorted(set(sizes) | {selected})
        tk.Label(page, text=label, bg=PANEL, fg=MUTED, font=font(12), anchor="w").pack(fill="x", pady=(0, px(2)))
        menu = ttk.Combobox(page, values=[f"{w} × {h}" for w, h in choices], state="readonly", font=font(13))
        menu.current(choices.index(selected))
        menu.pack(fill="x")

        def select(_event):
            size = choices[menu.current()]
            if size == (getattr(self.config, width), getattr(self.config, height)):
                return
            setattr(self.config, width, size[0])
            setattr(self.config, height, size[1])
            if target == "camera":
                self._apply_camera_mode()
            else:
                self.schedule_save()
                self._layout_preview()

        menu.bind("<<ComboboxSelected>>", select)
        return menu

    # --- camera and AI device -------------------------------------------------------

    def _find_cameras(self, backend: str) -> None:
        # Takes a few seconds; the result is picked up by _update_status (Tk is not thread-safe).
        self._found_cameras = list_camera_modes(backend)

    def _show_cameras(self, cameras: list) -> None:
        self._cameras = cameras
        names = [name for name, _ in cameras] or [f"Kamera {self.config.camera_index}"]
        self.camera_menu.configure(values=names, state="readonly")
        self.camera_menu.current(min(self.config.camera_index, len(names) - 1))
        if self._update_fps():
            self.schedule_save()
            self._reopen_camera()

    def _start_studio(self) -> None:
        try:
            studio = Studio(self.config)
            requested = self._camera_settings()
            studio.start()
        except Exception as error:  # noqa: BLE001 - shown in the window by _update_status (Tk is not thread-safe)
            self._start_error = f"Start fehlgeschlagen:\n{error}"
            return
        self.studio = studio
        if requested != self._camera_settings():
            studio.reopen_camera()

    def _camera_settings(self) -> tuple[int, int, int, float]:
        c = self.config
        return c.camera_index, c.camera_width, c.camera_height, c.fps

    def _select_camera(self, index: int) -> None:
        self.config.camera_index = index
        self._apply_camera_mode()

    def _apply_camera_mode(self) -> None:
        self._update_fps()
        self.schedule_save()
        self._reopen_camera()

    def _update_fps(self) -> bool:
        """Refresh the frame rate menu before opening the camera. Return whether the requested rate changed."""
        c = self.config
        modes = self._cameras[c.camera_index][1] if 0 <= c.camera_index < len(self._cameras) else {}
        self.fps_label.configure(text="Bildrate für Kamera und Ausgabe (FPS)" if modes else "Bildrate (FPS, ungeprüft)")
        rates = modes.get((c.camera_width, c.camera_height))
        if not rates and modes:
            self.fps_menu.configure(values=(), state="disabled")
            self.fps_menu.set("Keine FPS gemeldet")
            return False
        if not rates:
            # Some virtual cameras and older drivers expose no profiles at all.
            rates = sorted({15, 24, 25, 30, 50, 60, 90, 120, c.fps})
        changed = c.fps not in rates
        if changed:
            c.fps = max((rate for rate in rates if rate <= c.fps), default=rates[0])
        self._rates = rates
        self.fps_menu.configure(values=[f"{rate:g}" for rate in rates], state="readonly")
        self.fps_menu.current(rates.index(c.fps))
        return changed

    def _select_fps(self, _event) -> None:
        fps = self._rates[self.fps_menu.current()]
        if fps != self.config.fps:
            self.config.fps = fps
            self.schedule_save()
            self._reopen_camera()

    def _reopen_camera(self) -> None:
        if self.studio is not None:
            threading.Thread(target=self.studio.reopen_camera, daemon=True).start()

    def _select_device(self, device: int) -> None:
        self.config.dml_device_id = device
        self._load_model()

    def _load_model(self) -> None:
        self.schedule_save()
        if self.studio is not None:
            threading.Thread(target=self.studio.pipeline.load_model, daemon=True).start()

    def _add_files(self, library: list[str], title: str) -> list[str]:
        chosen = filedialog.askopenfilenames(parent=self.root, title=title, filetypes=IMAGE_TYPES)
        added = []
        for name in chosen:
            path = Path(name).as_posix()
            if path not in library:
                library.append(path)
            added.append(path)
        return added

    # --- periodic updates -----------------------------------------------------------

    def _bind_state(self) -> None:
        self._setting(str, "background_mode")
        self._sync_buttons()

    def _sync_buttons(self) -> None:
        """The switches on the video show the settings, so redraw them after a change."""
        if hasattr(self, "canvas"):
            self._draw_video_controls()

    def _update_preview(self) -> None:
        studio = self.studio
        frame = studio.latest_output if studio is not None else None
        x, y, w, h = self._view
        if frame is not None and frame is not self._last_frame:
            self._last_frame = frame
            small = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
            self._photo = ImageTk.PhotoImage(Image.fromarray(small))
            self.canvas.itemconfigure(self._image_id, image=self._photo)
            self.canvas.itemconfigure(self._text_id, state="hidden")
        self._draw_countdown()
        if self._pointer_on_video and self._off_boxes() != self._placeholders:
            self._draw_video_controls()
        # Outline the logo or name tag under the mouse or being dragged.
        item = self._drag["item"] if self._drag else self._hover
        box = studio.pipeline.overlay_boxes.get(item) if (studio is not None and item) else None
        if box:
            sx, sy = self._scale()
            bx, by, bw, bh = box
            self.canvas.coords(self._outline_id, x + bx / sx, y + by / sy, x + (bx + bw) / sx, y + (by + bh) / sy)
            self.canvas.itemconfigure(self._outline_id, state="normal")
            self.canvas.tag_raise(self._outline_id)
        else:
            self.canvas.itemconfigure(self._outline_id, state="hidden")
        self.root.after(33, self._update_preview)

    def _update_status(self) -> None:
        if self._found_cameras is not None:
            cameras, self._found_cameras = self._found_cameras, None
            self._show_cameras(cameras)
        if self._start_error:
            self.canvas.itemconfigure(self._text_id, text=self._start_error, state="normal")
        studio = self.studio
        if studio is not None:
            s = studio.status
            self.pause_button.set(enabled=studio.paused or (s.camera_ok and studio.latest_output is not None))
            self._show_live_state()
            self._update_room()
            self.capture_label.configure(text=f"Empfangen: {s.camera_size}" if s.camera_ok else "Warte auf Kamerabild …")
            text = (f"Ausgabe {s.output_fps:.0f} Bilder/s  ·  "
                    f"KI auf {studio.pipeline.matting.gpu.name if studio.ai_on_gpu else 'CPU (langsamer)'}")
            if studio.virtual_cam is not None:
                vcam = "Virtuelle Kamera aktiv: in Teams/Zoom „OBS Virtual Camera“ als Kamera auswählen."
                text += "  ·  Virtuelle Kamera aktiv"
            elif not self.config.virtual_camera:
                vcam = "Virtuelle Kamera ist ausgeschaltet (virtual_camera in config.json)."
                text += "  ·  Virtuelle Kamera aus"
            else:
                vcam = f"Virtuelle Kamera nicht verfügbar: {studio.virtual_cam_error or '–'}"
                text += "  ·  Virtuelle Kamera nicht verfügbar"
            self.vcam_label.configure(text=vcam)
            for message in (s.message, studio.pipeline.model_error):
                if message:
                    text += f"\n{message}"
            self.status.configure(text=text)
        self.root.after(500, self._update_status)

    def _show_live_state(self) -> None:
        s = self.studio.status
        if self.studio.paused:
            color, text = WARN, "Standbild"
        elif s.camera_ok:
            color, text = LIVE, f"Live · {s.camera_size} · {s.camera_fps:.0f} FPS"
        else:
            color, text = MUTED, "Warte auf Kamera"
        self.live_dot.configure(fg=color)
        self.live_text.configure(text=text)

    def close(self) -> None:
        if self._save_job is not None:
            self.root.after_cancel(self._save_job)
        self._save()
        if self.studio is not None:
            self.studio.stop()
        self.root.destroy()


def run_gui(config: Config, config_path: Path) -> None:
    try:  # sharp rendering on high-resolution displays
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        pass
    root = tk.Tk()
    StudioWindow(root, config, config_path)
    root.mainloop()
