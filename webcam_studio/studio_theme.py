"""Look of the studio window: colours, display scaling, smooth shapes and icons.

Tkinter cannot draw anti-aliased shapes, so rounded surfaces and icons are drawn
with Pillow at a higher resolution and scaled down.
"""
import math
import tkinter as tk
from functools import lru_cache
from tkinter import ttk

from PIL import Image, ImageDraw, ImageTk

BG = "#10131a"       # window and stage
PANEL = "#181d27"    # side panel
CARD = "#232a37"     # controls on the panel
HOVER = "#2e3747"
BORDER = "#343e50"
TEXT = "#eef2f8"
MUTED = "#8d99ae"
ACCENT = "#3b9cff"
ON_ACCENT = "#ffffff"
LIVE = "#3ddc97"
WARN = "#ffb648"

_scale = 1.0


def setup(root: tk.Tk) -> None:
    global _scale
    _scale = max(root.winfo_fpixels("1i") / 96.0, 1.0)
    photo.cache_clear()
    root.configure(background=BG)
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure("TCombobox", fieldbackground=CARD, background=CARD, foreground=TEXT, arrowcolor=TEXT,
                    bordercolor=CARD, lightcolor=CARD, darkcolor=CARD, padding=px(6), arrowsize=px(14))
    style.map("TCombobox", fieldbackground=[("readonly", CARD), ("disabled", PANEL)],
              foreground=[("disabled", MUTED)], selectbackground=[("readonly", CARD)],
              selectforeground=[("readonly", TEXT)], bordercolor=[("focus", ACCENT)])
    root.option_add("*TCombobox*Listbox.background", CARD)
    root.option_add("*TCombobox*Listbox.foreground", TEXT)
    root.option_add("*TCombobox*Listbox.selectBackground", ACCENT)
    root.option_add("*TCombobox*Listbox.selectForeground", ON_ACCENT)
    root.option_add("*TCombobox*Listbox.font", font(13))


def px(value: float) -> int:
    """Design pixels (at 100 % Windows scaling) to screen pixels."""
    return int(round(value * _scale))


def font(size: float, bold: bool = False) -> tuple:
    return ("Segoe UI Semibold" if bold else "Segoe UI", -px(size))


def rounded(width: int, height: int, radius: int, fill, outline=None, line: int = 0, dashed: bool = False) -> Image.Image:
    """Anti-aliased rounded rectangle as RGBA image (all sizes in screen pixels)."""
    s = 3
    img = Image.new("RGBA", (width * s, height * s))
    draw = ImageDraw.Draw(img)
    box = (0, 0, width * s - 1, height * s - 1)
    draw.rounded_rectangle(box, radius=radius * s, fill=fill, outline=None if dashed else outline, width=line * s)
    if dashed and outline:
        step, dash = px(10) * s, px(5) * s
        inset = line * s // 2
        for x in range(radius * s, (width - radius) * s, step):
            for y in (inset, height * s - 1 - inset):
                draw.line((x, y, min(x + dash, (width - radius) * s), y), fill=outline, width=line * s)
        for y in range(radius * s, (height - radius) * s, step):
            for x in (inset, width * s - 1 - inset):
                draw.line((x, y, x, min(y + dash, (height - radius) * s)), fill=outline, width=line * s)
    return img.resize((width, height), Image.Resampling.LANCZOS)


def icon(name: str, color: str, size: int) -> Image.Image:
    """Own line icons on a 24 x 24 grid, returned at `size` screen pixels."""
    s = 8
    img = Image.new("RGBA", (24 * s, 24 * s))
    draw = ImageDraw.Draw(img)
    w = int(1.8 * s)

    def line(*points):
        xy = [(x * s, y * s) for x, y in points]
        draw.line(xy, fill=color, width=w, joint="curve")
        for x, y in (xy[0], xy[-1]):
            draw.ellipse((x - w / 2, y - w / 2, x + w / 2, y + w / 2), fill=color)

    def box(x0, y0, x1, y1, r=2.5):
        draw.rounded_rectangle((x0 * s, y0 * s, x1 * s, y1 * s), radius=r * s, outline=color, width=w)

    def circle(cx, cy, r, filled=False):
        draw.ellipse(((cx - r) * s, (cy - r) * s, (cx + r) * s, (cy + r) * s), outline=color, width=w,
                     fill=color if filled else None)

    if name == "video":
        box(2, 6, 16, 18)
        line((16, 10.5), (22, 7), (22, 17), (16, 13.5))
    elif name == "webcam":
        circle(12, 10, 8)
        circle(12, 10, 3)
        line((6, 21), (18, 21))
    elif name == "camera":
        box(2, 7, 22, 20)
        line((8, 7), (9.5, 4), (14.5, 4), (16, 7))
        circle(12, 13.5, 3.5)
    elif name == "picture":
        box(3, 4, 21, 20)
        line((4, 17), (9, 12), (13, 16), (16, 13), (20, 17))
        circle(15.5, 8.5, 1.5, True)
    elif name == "layers":
        line((12, 3), (21, 8), (12, 13), (3, 8), (12, 3))
        line((3, 12.5), (12, 17.5), (21, 12.5))
        line((3, 16.5), (12, 21.5), (21, 16.5))
    elif name == "wand":
        line((4, 20), (15, 9))
        line((17, 3), (17, 7))
        line((15, 5), (19, 5))
        line((20, 11), (20, 13))
        line((9, 4), (9, 6))
    elif name == "gear":
        points = []
        for tooth in range(8):  # outline with eight flat teeth
            for offset, radius in ((-17, 7.6), (-9, 10), (9, 10), (17, 7.6)):
                angle = math.radians(tooth * 45 + offset)
                points.append((12 + radius * math.cos(angle), 12 + radius * math.sin(angle)))
        line(*points, points[0])
        circle(12, 12, 3.2)
    elif name == "mirror":
        line((12, 3), (12, 21))
        line((8.5, 7), (3, 17), (8.5, 17), (8.5, 7))
        line((15.5, 7), (21, 17), (15.5, 17), (15.5, 7))
    elif name == "expand":
        for cx, cy, dx, dy in ((4, 4, 1, 1), (20, 4, -1, 1), (20, 20, -1, -1), (4, 20, 1, -1)):
            line((cx, cy + dy * 5), (cx, cy), (cx + dx * 5, cy))
    elif name == "compact":  # small window inside the screen
        box(2, 4, 22, 20)
        draw.rounded_rectangle((11 * s, 11 * s, 19 * s, 17 * s), radius=1.5 * s, fill=color)
    elif name == "person":
        circle(12, 8, 4)
        draw.arc((4 * s, 14 * s, 20 * s, 28 * s), 180, 360, fill=color, width=w)
    elif name == "focus":
        for cx, cy, dx, dy in ((3, 3, 1, 1), (21, 3, -1, 1), (21, 21, -1, -1), (3, 21, 1, -1)):
            line((cx, cy + dy * 4), (cx, cy), (cx + dx * 4, cy))
        circle(12, 10, 3)
        draw.arc((7 * s, 14 * s, 17 * s, 23 * s), 180, 360, fill=color, width=w)
    elif name == "sun":
        circle(12, 12, 4)
        for dx, dy in ((0, 1), (1, 0), (0.71, 0.71), (0.71, -0.71)):
            for sign in (1, -1):
                line((12 + sign * dx * 7, 12 + sign * dy * 7), (12 + sign * dx * 9.5, 12 + sign * dy * 9.5))
    elif name == "tag":
        box(2, 6, 22, 18)
        line((6, 10.5), (15, 10.5))
        line((6, 14), (11, 14))
    elif name == "logo":
        line((12, 3), (14.6, 9), (21, 9.6), (16.2, 14), (17.6, 20.5), (12, 17), (6.4, 20.5), (7.8, 14), (3, 9.6),
             (9.4, 9), (12, 3))
    elif name == "pause":
        for x0 in (6.5, 13.5):
            draw.rounded_rectangle((x0 * s, 5 * s, (x0 + 4) * s, 19 * s), radius=1.2 * s, fill=color)
    elif name == "play":
        draw.polygon([(8 * s, 5 * s), (19 * s, 12 * s), (8 * s, 19 * s)], fill=color)
    elif name == "plus":
        line((12, 5), (12, 19))
        line((5, 12), (19, 12))
    elif name == "minus":
        line((5, 12), (19, 12))
    elif name == "close":
        line((6, 6), (18, 18))
        line((18, 6), (6, 18))
    return img.resize((size, size), Image.Resampling.LANCZOS)


@lru_cache(maxsize=512)
def photo(kind: str, *args) -> ImageTk.PhotoImage:
    """Cached Tk image for a shape or icon: photo("rounded", w, h, r, fill, ...) or photo("icon", name, color, size)."""
    return ImageTk.PhotoImage(rounded(*args) if kind == "rounded" else icon(*args))
