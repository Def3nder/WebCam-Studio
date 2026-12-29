"""Controls of the studio window, drawn on Tk canvases so they match the dark design."""
import tkinter as tk
from tkinter import font as tkfont

from PIL import Image, ImageDraw, ImageOps, ImageTk

from .studio_theme import ACCENT, BG, BORDER, CARD, HOVER, MUTED, ON_ACCENT, PANEL, TEXT, font, icon, photo, px, \
    rounded


def _canvas(parent, width: int, height: int, bg: str) -> tk.Canvas:
    return tk.Canvas(parent, width=width, height=height, bg=bg, highlightthickness=0, borderwidth=0)


class Button(tk.Canvas):
    """Rounded button with optional icon. `active` marks a switched-on toggle, `primary` the main action."""

    def __init__(self, parent, text: str, command, icon: str | None = None, *, bg: str = BG, primary: bool = False,
                 height: int = 36, stretch: bool = False):
        self._text, self._icon, self._command = text, icon, command
        self._primary, self._stretch = primary, stretch
        self._active, self._hover, self._enabled = False, False, True
        self._font = tkfont.Font(font=font(13, True))
        super().__init__(parent, width=self._natural_width(), height=px(height), bg=bg, highlightthickness=0,
                         borderwidth=0, cursor="hand2")
        self.bind("<Enter>", lambda e: self._set_hover(True))
        self.bind("<Leave>", lambda e: self._set_hover(False))
        self.bind("<ButtonRelease-1>", self._click)
        self.bind("<Configure>", lambda e: self._draw())
        self._draw()

    def _natural_width(self) -> int:
        return self._font.measure(self._text) + px(28) + (px(24) if self._icon else 0)

    def set(self, *, text: str | None = None, active: bool | None = None, enabled: bool | None = None) -> None:
        if text is not None and text != self._text:
            self._text = text
            self.configure(width=self._natural_width())
        if active is not None:
            self._active = active
        if enabled is not None:
            self._enabled = enabled
        self._draw()

    def _set_hover(self, value: bool) -> None:
        self._hover = value
        self._draw()

    def _click(self, event) -> None:
        if self._enabled and 0 <= event.x < self.winfo_width() and 0 <= event.y < self.winfo_height():
            self._command()

    def _draw(self) -> None:
        width = self.winfo_width() if self.winfo_width() > 1 else int(self["width"])
        height = self.winfo_height() if self.winfo_height() > 1 else int(self["height"])
        fill = ACCENT if self._primary else HOVER if self._hover else CARD
        color = ON_ACCENT if self._primary else ACCENT if self._active else TEXT
        if not self._enabled:
            fill, color = CARD, MUTED
        self.delete("all")
        self.create_image(0, 0, anchor="nw", image=photo("rounded", width, height, px(10), fill,
                                                          ACCENT if self._active else None, px(1.5) or 1))
        content = self._font.measure(self._text) + (px(24) if self._icon else 0)
        x = (width - content) // 2
        if self._icon:
            self.create_image(x, height // 2, anchor="w", image=photo("icon", self._icon, color, px(18)))
            x += px(24)
        self.create_text(x, height // 2, anchor="w", text=self._text, fill=color, font=self._font)


class CircleButton(tk.Canvas):
    """Round icon button, optionally with a caption below (used as the big navigation tabs)."""

    def __init__(self, parent, icon: str, command, *, size: int = 46, label: str = "", bg: str = PANEL,
                 primary: bool = False):
        self._icon, self._command, self._label = icon, command, label
        self._size, self._primary = px(size), primary
        self._active, self._hover, self._enabled = False, False, True
        width = max(self._size, px(88)) if label else self._size
        height = self._size + (px(22) if label else 0)
        super().__init__(parent, width=width, height=height, bg=bg, highlightthickness=0, borderwidth=0, cursor="hand2")
        self._width = width
        self.bind("<Enter>", lambda e: self._set_hover(True))
        self.bind("<Leave>", lambda e: self._set_hover(False))
        self.bind("<ButtonRelease-1>", lambda e: self._enabled and self._command())
        self._draw()

    def set(self, *, active: bool | None = None, enabled: bool | None = None, icon: str | None = None) -> None:
        if icon is not None:
            self._icon = icon
        if active is not None:
            self._active = active
        if enabled is not None:
            self._enabled = enabled
        self._draw()

    def _set_hover(self, value: bool) -> None:
        self._hover = value
        self._draw()

    def _draw(self) -> None:
        d, cx = self._size, self._width // 2
        self.delete("all")
        filled = self._active or self._primary
        fill = ACCENT if filled else HOVER if self._hover else CARD
        if not self._enabled:
            fill = CARD
        self.create_image(cx, d // 2, image=photo("rounded", d, d, d // 2, fill,
                                                  ON_ACCENT if self._primary and self._hover else None, px(2)))
        color = ON_ACCENT if filled and self._enabled else TEXT if self._enabled else MUTED
        self.create_image(cx, d // 2, image=photo("icon", self._icon, color, int(d * 0.52)))
        if self._label:
            self.create_text(cx, d + px(12), text=self._label, fill=ACCENT if self._active else MUTED, font=font(12))


class Switch(tk.Canvas):
    """On/off switch bound to a BooleanVar."""

    def __init__(self, parent, variable: tk.BooleanVar, bg: str = PANEL):
        super().__init__(parent, width=px(40), height=px(22), bg=bg, highlightthickness=0, borderwidth=0,
                         cursor="hand2")
        self._variable = variable
        self.bind("<ButtonRelease-1>", lambda e: variable.set(not variable.get()))
        variable.trace_add("write", lambda *_: self._draw())
        self._draw()

    def _draw(self) -> None:
        on = bool(self._variable.get())
        w, h, k = px(40), px(22), px(16)
        self.delete("all")
        self.create_image(0, 0, anchor="nw", image=photo("rounded", w, h, h // 2, ACCENT if on else BORDER))
        x = w - k - px(3) if on else px(3)
        self.create_image(x, px(3), anchor="nw", image=photo("rounded", k, k, k // 2, ON_ACCENT))


def switch_row(parent, text: str, variable: tk.BooleanVar, bg: str = PANEL) -> tk.Frame:
    """A label on the left and its switch on the right; clicking the label toggles too."""
    row = tk.Frame(parent, bg=bg)
    label = tk.Label(row, text=text, bg=bg, fg=TEXT, font=font(13), anchor="w", cursor="hand2")
    label.pack(side="left", fill="x", expand=True)
    label.bind("<ButtonRelease-1>", lambda e: variable.set(not variable.get()))
    Switch(row, variable, bg).pack(side="right")
    return row


class Slider(tk.Canvas):
    """Horizontal slider bound to a DoubleVar."""

    def __init__(self, parent, variable: tk.DoubleVar, low: float, high: float, bg: str = PANEL):
        super().__init__(parent, width=px(120), height=px(22), bg=bg, highlightthickness=0, borderwidth=0,
                         cursor="hand2")
        self._variable, self._low, self._high = variable, low, high
        self.bind("<ButtonPress-1>", self._move)
        self.bind("<B1-Motion>", self._move)
        self.bind("<Configure>", lambda e: self._draw())
        variable.trace_add("write", lambda *_: self._draw())

    def _move(self, event) -> None:
        knob = px(16)
        span = max(self.winfo_width() - knob, 1)
        share = min(max((event.x - knob / 2) / span, 0.0), 1.0)
        self._variable.set(self._low + share * (self._high - self._low))

    def _draw(self) -> None:
        width, mid, knob, track = self.winfo_width(), px(11), px(16), px(4)
        if width <= knob:
            return
        share = min(max((self._variable.get() - self._low) / (self._high - self._low), 0.0), 1.0)
        x = int(knob / 2 + share * (width - knob))
        self.delete("all")
        y = mid - track // 2
        self.create_image(0, y, anchor="nw", image=photo("rounded", width, track, track // 2, BORDER))
        if x > track:
            self.create_image(0, y, anchor="nw", image=photo("rounded", x, track, track // 2, ACCENT))
        self.create_image(x, mid, image=photo("rounded", knob, knob, knob // 2, ON_ACCENT))


def slider_row(parent, text: str, variable: tk.DoubleVar, low: float, high: float, show, bg: str = PANEL) -> tk.Frame:
    """Caption and value above a full-width slider."""
    row = tk.Frame(parent, bg=bg)
    head = tk.Frame(row, bg=bg)
    head.pack(fill="x")
    tk.Label(head, text=text, bg=bg, fg=MUTED, font=font(12)).pack(side="left")
    value = tk.Label(head, bg=bg, fg=TEXT, font=font(12))
    value.pack(side="right")
    Slider(row, variable, low, high, bg).pack(fill="x")

    def update(*_):
        value.configure(text=show(variable.get()))

    variable.trace_add("write", update)
    update()
    return row


class Segment(tk.Canvas):
    """Two or more options side by side, one of them selected."""

    def __init__(self, parent, options: list[tuple[str, str]], command, bg: str = PANEL):
        super().__init__(parent, width=px(200), height=px(36), bg=bg, highlightthickness=0, borderwidth=0,
                         cursor="hand2")
        self._choices, self._command = options, command
        self.selected = options[0][0]
        self.bind("<Configure>", lambda e: self._draw())
        self.bind("<ButtonRelease-1>", self._click)

    def _click(self, event) -> None:
        index = min(int(event.x / max(self.winfo_width(), 1) * len(self._choices)), len(self._choices) - 1)
        self.select(self._choices[index][0])

    def select(self, key: str) -> None:
        self.selected = key
        self._draw()
        self._command(key)

    def show(self, options: list[tuple[str, str]], selected: str) -> None:
        """Change what is offered and selected without running the command."""
        self._choices, self.selected = options, selected
        self._draw()

    def _draw(self) -> None:
        width, height = self.winfo_width(), px(36)
        if width <= 1:
            return
        part = width // len(self._choices)
        self.delete("all")
        self.create_image(0, 0, anchor="nw", image=photo("rounded", width, height, px(10), CARD))
        for i, (key, label) in enumerate(self._choices):
            if key == self.selected:
                self.create_image(i * part + px(3), px(3), anchor="nw",
                                  image=photo("rounded", part - px(6), height - px(6), px(8), ACCENT))
            self.create_text(i * part + part // 2, height // 2, text=label, font=font(13, True),
                             fill=ON_ACCENT if key == self.selected else MUTED)


class TileGrid(tk.Canvas):
    """Grid of picture tiles. One is selected; removable tiles show a small x under the mouse.

    A tile is a dict: key, and optionally image (path), fit (show whole image instead of filling),
    icon + label (text tile), removable, add (dashed "+" tile).
    """

    def __init__(self, parent, on_select, on_remove=None, columns: int = 3, bg: str = PANEL):
        super().__init__(parent, width=px(300), height=px(10), bg=bg, highlightthickness=0, borderwidth=0)
        self._on_select, self._on_remove, self._columns = on_select, on_remove, columns
        self._tiles: list[dict] = []
        self._selected = ""
        self._hover: int | None = None
        self._boxes: list[tuple[int, int, int, int]] = []
        self._sources: dict[str, Image.Image | None] = {}
        self._images: list[ImageTk.PhotoImage] = []
        self._width = 0
        self.bind("<Configure>", self._resized)
        self.bind("<Motion>", self._motion)
        self.bind("<Leave>", lambda e: self._set_hover(None))
        self.bind("<ButtonRelease-1>", self._click)

    def set_tiles(self, tiles: list[dict], selected: str) -> None:
        self._tiles, self._selected, self._hover = tiles, selected, None
        self._draw()

    def select(self, key: str) -> None:
        self._selected = key
        self._draw()

    def _resized(self, event) -> None:
        if event.width != self._width:
            self._width = event.width
            self._draw()

    def _source(self, path: str) -> Image.Image | None:
        if path not in self._sources:
            try:
                img = Image.open(path)
                img.thumbnail((px(320), px(200)))
                self._sources[path] = img.convert("RGBA")
            except OSError:
                self._sources[path] = None
        return self._sources[path]

    def _render(self, tile: dict, w: int, h: int, hover: bool) -> Image.Image:
        radius = px(9)
        selected = tile["key"] == self._selected
        if tile.get("add"):
            face = rounded(w, h, radius, HOVER if hover else None, BORDER if not hover else ACCENT, px(1.5) or 1,
                           dashed=True)
            size = px(22)
            face.alpha_composite(icon("plus", TEXT if hover else MUTED, size), ((w - size) // 2, (h - size) // 2))
            return face
        face = rounded(w, h, radius, HOVER if hover else CARD)
        if tile.get("image"):
            source = self._source(tile["image"])
            if source is None:
                draw = ImageDraw.Draw(face)
                draw.text((w // 2 - px(8), h // 2 - px(8)), "?", fill=MUTED)
            elif tile.get("fit"):
                inner = ImageOps.contain(source, (w - px(16), h - px(16)))
                face.alpha_composite(inner, ((w - inner.width) // 2, (h - inner.height) // 2))
            else:
                filled = ImageOps.fit(source, (w, h))
                filled.putalpha(rounded(w, h, radius, "white").getchannel("A"))
                face = filled
        else:
            size = px(24)
            color = ACCENT if selected else TEXT
            top = h // 2 - size // 2 - (px(9) if tile.get("label") else 0)
            face.alpha_composite(icon(tile.get("icon", "person"), color, size), ((w - size) // 2, top))
        if selected:
            face.alpha_composite(rounded(w, h, radius, None, ACCENT, px(3)))
        return face

    def _draw(self) -> None:
        width = self._width or self.winfo_width()
        if width <= 1:
            return
        gap = px(10)
        w = (width - gap * (self._columns - 1)) // self._columns
        h = int(w * 0.64)
        self.delete("all")
        self._boxes, self._images = [], []
        for i, tile in enumerate(self._tiles):
            x = (i % self._columns) * (w + gap)
            y = (i // self._columns) * (h + gap)
            hover = i == self._hover
            image = ImageTk.PhotoImage(self._render(tile, w, h, hover))
            self._images.append(image)
            self.create_image(x, y, anchor="nw", image=image)
            if tile.get("label") and not tile.get("image"):
                self.create_text(x + w // 2, y + h - px(13), text=tile["label"], fill=TEXT, font=font(11))
            if hover and tile.get("removable"):
                d = px(20)
                self.create_image(x + w - d - px(4), y + px(4), anchor="nw",
                                  image=photo("rounded", d, d, d // 2, "#10131a"))
                self.create_image(x + w - d // 2 - px(4), y + d // 2 + px(4), image=photo("icon", "close", TEXT, px(11)))
            self._boxes.append((x, y, w, h))
        rows = (len(self._tiles) + self._columns - 1) // self._columns
        self.configure(height=max(rows * (h + gap) - gap, 1))

    def _index(self, event) -> int | None:
        for i, (x, y, w, h) in enumerate(self._boxes):
            if x <= event.x < x + w and y <= event.y < y + h:
                return i
        return None

    def _motion(self, event) -> None:
        index = self._index(event)
        self.configure(cursor="hand2" if index is not None else "")
        self._set_hover(index)

    def _set_hover(self, index: int | None) -> None:
        if index != self._hover:
            self._hover = index
            self._draw()

    def _click(self, event) -> None:
        index = self._index(event)
        if index is None:
            return
        tile = self._tiles[index]
        x, y, w, _ = self._boxes[index]
        on_cross = event.x >= x + w - px(28) and event.y <= y + px(28)
        if tile.get("removable") and on_cross and self._on_remove:
            self._on_remove(tile["key"])
        else:
            self._on_select(tile["key"])


class CardList(tk.Canvas):
    """List of two-line cards (title and subtitle), one selected, each with a remove button."""

    ROW = 52

    def __init__(self, parent, on_select, on_remove, bg: str = PANEL):
        super().__init__(parent, width=px(300), height=px(10), bg=bg, highlightthickness=0, borderwidth=0,
                         cursor="hand2")
        self._on_select, self._on_remove = on_select, on_remove
        self._items: list[tuple[str, str]] = []
        self._selected: int | None = None
        self._hover: int | None = None
        self.bind("<Configure>", lambda e: self._draw())
        self.bind("<Motion>", lambda e: self._set_hover(self._index(e.y)))
        self.bind("<Leave>", lambda e: self._set_hover(None))
        self.bind("<ButtonRelease-1>", self._click)

    def set_items(self, items: list[tuple[str, str]], selected: int | None) -> None:
        self._items, self._selected = items, selected
        self.configure(height=max(len(items) * px(self.ROW + 8) - px(8), 1))
        self._draw()

    def _index(self, y: int) -> int | None:
        index, rest = divmod(y, px(self.ROW + 8))
        return index if 0 <= index < len(self._items) and rest < px(self.ROW) else None

    def _set_hover(self, index: int | None) -> None:
        if index != self._hover:
            self._hover = index
            self._draw()

    def _click(self, event) -> None:
        index = self._index(event.y)
        if index is None:
            return
        if event.x >= self.winfo_width() - px(40):
            self._on_remove(index)
        else:
            self._on_select(index)

    def _draw(self) -> None:
        width, height = self.winfo_width(), px(self.ROW)
        if width <= 1:
            return
        self.delete("all")
        for i, (title, subtitle) in enumerate(self._items):
            y = i * px(self.ROW + 8)
            selected = i == self._selected
            self.create_image(0, y, anchor="nw", image=photo(
                "rounded", width, height, px(10), HOVER if i == self._hover else CARD,
                ACCENT if selected else None, px(2)))
            self.create_text(px(14), y + (px(17) if subtitle else height // 2), anchor="w", text=title or "(ohne Name)",
                             fill=TEXT, font=font(13, True))
            if subtitle:
                self.create_text(px(14), y + px(36), anchor="w", text=subtitle, fill=MUTED, font=font(12))
            self.create_image(width - px(22), y + height // 2, image=photo("icon", "close", MUTED, px(12)))


class ScrollArea(tk.Frame):
    """A vertically scrollable frame (`.body`) with a slim scroll indicator; scrolls with the mouse wheel."""

    def __init__(self, parent, bg: str = PANEL):
        super().__init__(parent, bg=bg)
        self._view = _canvas(self, px(300), px(200), bg)
        self._bar = _canvas(self, px(6), px(200), bg)
        self._bar.pack(side="right", fill="y")
        self._view.pack(side="left", fill="both", expand=True)
        self.body = tk.Frame(self._view, bg=bg)
        window = self._view.create_window(0, 0, anchor="nw", window=self.body)
        self.body.bind("<Configure>", lambda e: self._update_region())
        self._view.bind("<Configure>", lambda e: (self._view.itemconfigure(window, width=e.width),
                                                  self._update_region()))
        self._view.configure(yscrollcommand=self._draw_bar)
        self.bind("<Enter>", lambda e: self.bind_all("<MouseWheel>", self._wheel))
        self.bind("<Leave>", lambda e: self.unbind_all("<MouseWheel>"))

    def _update_region(self) -> None:
        height = max(self.body.winfo_reqheight(), self._view.winfo_height())
        self._view.configure(scrollregion=(0, 0, 0, height))

    def _wheel(self, event) -> None:
        if self.body.winfo_reqheight() > self._view.winfo_height():
            self._view.yview_scroll(int(-event.delta / 120) or (-1 if event.delta > 0 else 1), "units")

    def _draw_bar(self, first: str, last: str) -> None:
        self._bar.delete("all")
        first_f, last_f = float(first), float(last)
        height = self._bar.winfo_height()
        if height > 1 and last_f - first_f < 0.999:
            top, length = int(first_f * height), max(int((last_f - first_f) * height), px(24))
            self._bar.create_image(px(1), top, anchor="nw", image=photo("rounded", px(4), length, px(2), BORDER))


def entry(parent, variable: tk.StringVar, bg: str = PANEL) -> tk.Frame:
    """Text field with the card look."""
    frame = tk.Frame(parent, bg=CARD, highlightthickness=1, highlightbackground=BORDER, highlightcolor=ACCENT)
    field = tk.Entry(frame, textvariable=variable, bg=CARD, fg=TEXT, insertbackground=TEXT, relief="flat",
                     borderwidth=0, font=font(13), highlightthickness=0, selectbackground=ACCENT)
    field.pack(fill="x", padx=px(10), pady=px(7))
    field.bind("<FocusIn>", lambda e: frame.configure(highlightbackground=ACCENT))
    field.bind("<FocusOut>", lambda e: frame.configure(highlightbackground=BORDER))
    frame.field = field
    return frame
