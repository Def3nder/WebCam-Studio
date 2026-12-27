"""Settings window: live preview plus all settings, libraries for backgrounds, logos and name tags,
and placing logo and name tag by dragging them in the preview. Built with Tkinter (Python standard library)."""
import ctypes
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, ttk

import cv2
from PIL import Image, ImageOps, ImageTk

from .cameras import list_camera_modes
from .config import Config, save_config
from .engine import Studio

PREVIEW_W, PREVIEW_H = 768, 432
THUMB = (112, 63)
IMAGE_TYPES = [("Bilder", "*.jpg *.jpeg *.png *.bmp *.webp"), ("Alle Dateien", "*.*")]
SELECTED_COLOR = "#2f7bf6"


def _thumbnail(path: str, fit: bool) -> ImageTk.PhotoImage | None:
    """Thumbnail of an image file: backgrounds fill the tile, logos fit inside it on a neutral tile."""
    try:
        img = Image.open(path).convert("RGBA")
    except OSError:
        return None
    if fit:
        img.thumbnail((THUMB[0] - 8, THUMB[1] - 8))
        tile = Image.new("RGBA", THUMB, (90, 96, 108, 255))
        tile.alpha_composite(img, ((THUMB[0] - img.width) // 2, (THUMB[1] - img.height) // 2))
        img = tile
    else:
        img = ImageOps.fit(img, THUMB)
    return ImageTk.PhotoImage(img.convert("RGB"))


class Gallery(ttk.Frame):
    """Scrollable grid of image thumbnails. Clicking one selects it."""

    def __init__(self, master, on_select, fit: bool, columns: int = 3, rows_visible: int = 3):
        super().__init__(master)
        self._on_select, self._fit, self._columns = on_select, fit, columns
        height = rows_visible * (THUMB[1] + 10)
        self._canvas = tk.Canvas(self, height=height, highlightthickness=0)
        scrollbar = ttk.Scrollbar(self, orient="vertical", command=self._canvas.yview)
        self._inner = ttk.Frame(self._canvas)
        self._inner.bind("<Configure>", lambda e: self._canvas.configure(scrollregion=self._canvas.bbox("all")))
        self._canvas.create_window((0, 0), window=self._inner, anchor="nw")
        self._canvas.configure(yscrollcommand=scrollbar.set)
        self._canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        self._thumbs: dict[str, ImageTk.PhotoImage | None] = {}
        self._tiles: dict[str, tk.Frame] = {}
        self.selected = ""

    def set_items(self, paths: list[str], selected: str) -> None:
        for child in self._inner.winfo_children():
            child.destroy()
        self._tiles.clear()
        for i, path in enumerate(paths):
            if path not in self._thumbs:
                self._thumbs[path] = _thumbnail(path, self._fit)
            tile = tk.Frame(self._inner, bd=0, padx=3, pady=3)
            thumb = self._thumbs[path]
            if thumb is not None:
                label = tk.Label(tile, image=thumb, bd=0, cursor="hand2")
            else:
                label = tk.Label(tile, text="nicht\ngefunden", width=14, height=4, bd=0, fg="#b00")
            label.pack()
            label.bind("<Button-1>", lambda e, p=path: self._on_select(p))
            tile.grid(row=i // self._columns, column=i % self._columns, padx=2, pady=2)
            self._tiles[path] = tile
        self.mark(selected)

    def mark(self, selected: str) -> None:
        self.selected = selected
        default = self._inner.winfo_toplevel().cget("background")
        for path, tile in self._tiles.items():
            tile.configure(background=SELECTED_COLOR if path == selected else default)


class StudioWindow:
    def __init__(self, root: tk.Tk, config: Config, config_path: Path):
        self.root, self.config, self.config_path = root, config, config_path
        self.studio: Studio | None = None
        self._start_error = ""
        self._vars: dict[str, tk.Variable] = {}
        self._save_job = None
        self._drag: dict | None = None
        self._hover: str | None = None
        self._last_frame = None
        self._photo = None

        root.title("Webcam Studio")
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(0, weight=1)

        left = ttk.Frame(root, padding=8)
        left.grid(row=0, column=0, sticky="nsew")
        self.canvas = tk.Canvas(left, width=PREVIEW_W, height=PREVIEW_H, background="#111", highlightthickness=0)
        self.canvas.pack()
        self._image_id = self.canvas.create_image(0, 0, anchor="nw")
        self._text_id = self.canvas.create_text(PREVIEW_W // 2, PREVIEW_H // 2, fill="#ddd",
                                                text="Kamera und KI werden gestartet …", font=("Segoe UI", 14))
        self._outline_id = self.canvas.create_rectangle(0, 0, 0, 0, outline=SELECTED_COLOR, width=2, dash=(6, 4),
                                                        state="hidden")
        self.canvas.bind("<ButtonPress-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)
        self.canvas.bind("<Motion>", self._on_motion)
        self.status = ttk.Label(left, text="", anchor="w")
        self.status.pack(fill="x", pady=(6, 0))
        ttk.Label(left, text="Logo und Namensschild lassen sich in der Vorschau mit der Maus verschieben.",
                  foreground="#666").pack(fill="x")

        tabs = ttk.Notebook(root)
        tabs.grid(row=0, column=1, sticky="nsew", padx=(0, 8), pady=8)
        tabs.add(self._camera_tab(tabs), text="Kamera")
        tabs.add(self._background_tab(tabs), text="Hintergrund")
        tabs.add(self._zoom_light_tab(tabs), text="Zoom & Licht")
        tabs.add(self._logo_tab(tabs), text="Logo")
        tabs.add(self._nametag_tab(tabs), text="Namensschild")

        threading.Thread(target=self._start_studio, daemon=True).start()
        root.after(40, self._update_preview)
        root.after(500, self._update_status)

    # --- helpers --------------------------------------------------------------

    def _setting(self, var: tk.Variable, attr: str, convert=lambda v: v, then=None) -> tk.Variable:
        """Keep a Tk variable and a Config attribute in sync; save shortly after a change."""
        var.set(getattr(self.config, attr))
        self._vars[attr] = var

        def changed(*_):
            try:
                value = convert(var.get())
            except (tk.TclError, ValueError):
                return
            setattr(self.config, attr, value)
            if then:
                then()
            self.schedule_save()

        var.trace_add("write", changed)
        return var

    def _check(self, parent, text: str, attr: str, then=None) -> ttk.Checkbutton:
        var = self._setting(tk.BooleanVar(), attr, bool, then)
        return ttk.Checkbutton(parent, text=text, variable=var)

    def _slider(self, parent, text: str, attr: str, low: float, high: float, integer: bool) -> ttk.Frame:
        frame = ttk.Frame(parent)
        ttk.Label(frame, text=text, width=16).pack(side="left")
        var = self._setting(tk.DoubleVar(), attr, (lambda v: int(round(v))) if integer else (lambda v: round(v, 2)))
        value = ttk.Label(frame, width=5, anchor="e")
        value.pack(side="right")
        scale = ttk.Scale(frame, from_=low, to=high, variable=var, length=200)
        scale.pack(side="left", fill="x", expand=True, padx=4)

        def show(*_):
            v = var.get()
            value.configure(text=f"{int(round(v))}" if integer else f"{v:.2f}")

        var.trace_add("write", show)
        show()
        return frame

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

    # --- tabs -----------------------------------------------------------------

    def _camera_tab(self, tabs) -> ttk.Frame:
        tab = ttk.Frame(tabs, padding=10)
        ttk.Label(tab, text="Eingabequelle (Webcam)").pack(anchor="w")
        self._cameras = list_camera_modes(self.config.camera_backend)
        values = [name for name, _ in self._cameras] or [f"Kamera {self.config.camera_index}"]
        camera = ttk.Combobox(tab, values=values, state="readonly", width=40)
        camera.current(min(self.config.camera_index, len(values) - 1))
        camera.bind("<<ComboboxSelected>>", lambda e: self._select_camera(camera.current()))
        camera.pack(anchor="w", pady=(2, 10))

        sizes = {(960, 540), (1280, 720), (1600, 900), (1920, 1080), (2560, 1440), (3840, 2160)}
        inputs = sizes | {(640, 480), (800, 600), (1280, 960)}
        self._resolution_menu(tab, "Kameraauflösung (angefordert)", inputs, "camera")
        self.capture_label = ttk.Label(tab, text="", foreground="#666")
        self.capture_label.pack(anchor="w", pady=(0, 8))

        self.fps_label = ttk.Label(tab)
        self.fps_label.pack(anchor="w")
        self.fps_menu = ttk.Combobox(tab, state="readonly", width=20)
        self.fps_menu.bind("<<ComboboxSelected>>", self._select_fps)
        self.fps_menu.pack(anchor="w", pady=(2, 8))
        if self._update_fps():
            self.schedule_save()
        self._resolution_menu(tab, "Ausgabeauflösung", sizes | {(640, 360)}, "output")

        self._check(tab, "Bild spiegeln", "mirror", then=self._reset_motion).pack(anchor="w", pady=2)

        ttk.Label(tab, text="KI-Berechnung auf").pack(anchor="w", pady=(12, 0))
        device = ttk.Combobox(tab, values=["Grafikkarte 0", "Grafikkarte 1", "Grafikkarte 2"], state="readonly",
                              width=20)
        device.current(min(self.config.dml_device_id, 2))
        device.bind("<<ComboboxSelected>>", lambda e: self._select_device(device.current()))
        device.pack(anchor="w", pady=2)
        ttk.Label(tab, text="Welche Nummer welche Karte ist und wie schnell sie ist:\n"
                            "python -m webcam_studio --benchmark", foreground="#666").pack(anchor="w")

        self.vcam_label = ttk.Label(tab, text="", wraplength=330, justify="left")
        self.vcam_label.pack(anchor="w", pady=(16, 0))
        return tab

    def _resolution_menu(self, tab, label: str, sizes: set[tuple[int, int]], target: str) -> None:
        width, height = f"{target}_width", f"{target}_height"
        selected = getattr(self.config, width), getattr(self.config, height)
        choices = sorted(sizes | {selected})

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

        ttk.Label(tab, text=label).pack(anchor="w")
        menu = ttk.Combobox(tab, values=[f"{w} × {h}" for w, h in choices], state="readonly", width=20)
        menu.current(choices.index(selected))
        menu.bind("<<ComboboxSelected>>", select)
        menu.pack(anchor="w", pady=(2, 6))

    def _background_tab(self, tabs) -> ttk.Frame:
        tab = ttk.Frame(tabs, padding=10)
        mode = self._setting(tk.StringVar(), "background_mode")
        row = ttk.Frame(tab)
        row.pack(anchor="w")
        ttk.Radiobutton(row, text="Echter Raum", value="camera", variable=mode).pack(side="left")
        ttk.Radiobutton(row, text="Hintergrundbild", value="image", variable=mode).pack(side="left", padx=12)

        self._check(tab, "Hintergrund weichzeichnen", "background_blur").pack(anchor="w", pady=(8, 2))
        self._slider(tab, "Unschärfe", "blur_strength", 5, 60, True).pack(fill="x", pady=2)
        self._check(tab, "Hintergrundbild beim Zoomen mitbewegen", "autozoom_background_image").pack(anchor="w",
                                                                                                   pady=(2, 8))
        ttk.Label(tab, text="Hintergrundbilder").pack(anchor="w")
        self.bg_gallery = Gallery(tab, self._select_background, fit=False)
        self.bg_gallery.pack(fill="both", expand=True, pady=4)
        self.bg_gallery.set_items(self.config.backgrounds, self.config.background_image)
        buttons = ttk.Frame(tab)
        buttons.pack(fill="x")
        ttk.Button(buttons, text="Bilder hinzufügen …", command=self._add_backgrounds).pack(side="left")
        ttk.Button(buttons, text="Ausgewähltes entfernen", command=self._remove_background).pack(side="left", padx=6)
        return tab

    def _zoom_light_tab(self, tabs) -> ttk.Frame:
        tab = ttk.Frame(tabs, padding=10)
        self._check(tab, "Automatisch auf den Kopf zoomen", "autozoom", then=self._reset_motion).pack(anchor="w")
        self._slider(tab, "Zoom", "autozoom_zoom", 0, 100, True).pack(fill="x", pady=2)
        self._slider(tab, "Nachführtempo", "autozoom_speed", 0, 100, True).pack(fill="x", pady=2)
        ttk.Separator(tab).pack(fill="x", pady=12)
        self._check(tab, "Licht verbessern", "light").pack(anchor="w")
        self._slider(tab, "Zielhelligkeit", "light_target", 0.2, 0.8, False).pack(fill="x", pady=2)
        self._slider(tab, "Stärke", "light_strength", 0.0, 1.0, False).pack(fill="x", pady=2)
        return tab

    def _logo_tab(self, tabs) -> ttk.Frame:
        tab = ttk.Frame(tabs, padding=10)
        self._check(tab, "Logo anzeigen", "logo").pack(anchor="w")
        self._slider(tab, "Größe", "logo_width", 0.03, 0.4, False).pack(fill="x", pady=2)
        self._slider(tab, "Deckkraft", "logo_opacity", 0.1, 1.0, False).pack(fill="x", pady=2)
        ttk.Label(tab, text="Logos (PNG mit transparentem Hintergrund sieht am besten aus)").pack(anchor="w",
                                                                                                pady=(8, 0))
        self.logo_gallery = Gallery(tab, self._select_logo, fit=True)
        self.logo_gallery.pack(fill="both", expand=True, pady=4)
        self.logo_gallery.set_items(self.config.logos, self.config.logo_image)
        buttons = ttk.Frame(tab)
        buttons.pack(fill="x")
        ttk.Button(buttons, text="Logos hinzufügen …", command=self._add_logos).pack(side="left")
        ttk.Button(buttons, text="Ausgewähltes entfernen", command=self._remove_logo).pack(side="left", padx=6)
        ttk.Label(tab, text="Platzieren: das Logo in der Vorschau mit der Maus ziehen.", foreground="#666").pack(
            anchor="w", pady=(8, 0))
        return tab

    def _nametag_tab(self, tabs) -> ttk.Frame:
        tab = ttk.Frame(tabs, padding=10)
        self._check(tab, "Namensschild anzeigen", "nametag").pack(anchor="w")
        ttk.Label(tab, text="Namensschilder").pack(anchor="w", pady=(8, 0))
        self.tag_list = tk.Listbox(tab, height=7, exportselection=False, activestyle="none")
        self.tag_list.pack(fill="both", expand=True, pady=4)
        self.tag_list.bind("<<ListboxSelect>>", lambda e: self._select_nametag())
        form = ttk.Frame(tab)
        form.pack(fill="x", pady=4)
        ttk.Label(form, text="Name", width=8).grid(row=0, column=0, sticky="w")
        self.tag_name = ttk.Entry(form, width=34)
        self.tag_name.grid(row=0, column=1, sticky="ew", pady=2)
        ttk.Label(form, text="Titel", width=8).grid(row=1, column=0, sticky="w")
        self.tag_title = ttk.Entry(form, width=34)
        self.tag_title.grid(row=1, column=1, sticky="ew", pady=2)
        form.columnconfigure(1, weight=1)
        buttons = ttk.Frame(tab)
        buttons.pack(fill="x")
        ttk.Button(buttons, text="Neu", command=self._new_nametag).pack(side="left")
        ttk.Button(buttons, text="Übernehmen", command=self._apply_nametag).pack(side="left", padx=6)
        ttk.Button(buttons, text="Löschen", command=self._delete_nametag).pack(side="left")
        ttk.Label(tab, text="Platzieren: das Namensschild in der Vorschau mit der Maus ziehen.",
                  foreground="#666").pack(anchor="w", pady=(8, 0))
        self._refresh_nametags()
        return tab

    # --- camera and AI device ----------------------------------------------------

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
        """Refresh the menu before opening the camera. Return whether the requested rate changed."""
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
        self.schedule_save()
        if self.studio is not None:
            threading.Thread(target=self.studio.pipeline.set_device, args=(device,), daemon=True).start()

    # --- backgrounds and logos ------------------------------------------------------

    def _select_background(self, path: str) -> None:
        self.config.background_image = path
        self._vars["background_mode"].set("image")  # choosing a picture means using it
        self.bg_gallery.mark(path)
        self.schedule_save()

    def _add_backgrounds(self) -> None:
        added = self._add_files(self.config.backgrounds, "Hintergrundbilder auswählen")
        if added:
            self.bg_gallery.set_items(self.config.backgrounds, self.config.background_image)
            self._select_background(added[-1])

    def _remove_background(self) -> None:
        self.config.background_image = self._remove_selected(self.config.backgrounds, self.config.background_image)
        if not self.config.background_image:
            self._vars["background_mode"].set("camera")
        self.bg_gallery.set_items(self.config.backgrounds, self.config.background_image)
        self.schedule_save()

    def _select_logo(self, path: str) -> None:
        self.config.logo_image = path
        self._vars["logo"].set(True)  # choosing a logo means showing it
        self.logo_gallery.mark(path)
        self.schedule_save()

    def _add_logos(self) -> None:
        added = self._add_files(self.config.logos, "Logos auswählen")
        if added:
            self.logo_gallery.set_items(self.config.logos, self.config.logo_image)
            self._select_logo(added[-1])

    def _remove_logo(self) -> None:
        self.config.logo_image = self._remove_selected(self.config.logos, self.config.logo_image)
        self.logo_gallery.set_items(self.config.logos, self.config.logo_image)
        self.schedule_save()

    def _add_files(self, library: list[str], title: str) -> list[str]:
        chosen = filedialog.askopenfilenames(parent=self.root, title=title, filetypes=IMAGE_TYPES)
        added = []
        for name in chosen:
            path = Path(name).as_posix()
            if path not in library:
                library.append(path)
            added.append(path)
        return added

    @staticmethod
    def _remove_selected(library: list[str], selected: str) -> str:
        """Remove the selected entry; return the new selection (the neighbour, or nothing)."""
        if selected not in library:
            return selected
        index = library.index(selected)
        library.remove(selected)
        return library[min(index, len(library) - 1)] if library else ""

    # --- name tags ---------------------------------------------------------------

    def _refresh_nametags(self) -> None:
        self.tag_list.delete(0, "end")
        current = {"name": self.config.nametag_name, "title": self.config.nametag_title}
        for i, tag in enumerate(self.config.nametags):
            self.tag_list.insert("end", f"{tag['name']}  –  {tag['title']}" if tag.get("title") else tag["name"])
            if tag == current:
                self.tag_list.selection_set(i)
        self._fill_nametag_form()

    def _fill_nametag_form(self) -> None:
        self.tag_name.delete(0, "end")
        self.tag_name.insert(0, self.config.nametag_name)
        self.tag_title.delete(0, "end")
        self.tag_title.insert(0, self.config.nametag_title)

    def _select_nametag(self) -> None:
        selection = self.tag_list.curselection()
        if not selection:
            return
        tag = self.config.nametags[selection[0]]
        self.config.nametag_name, self.config.nametag_title = tag["name"], tag.get("title", "")
        self._fill_nametag_form()
        self.schedule_save()

    def _new_nametag(self) -> None:
        self.config.nametags.append({"name": "Neuer Name", "title": ""})
        self.config.nametag_name, self.config.nametag_title = "Neuer Name", ""
        self._refresh_nametags()
        self.tag_name.focus_set()
        self.tag_name.select_range(0, "end")
        self.schedule_save()

    def _apply_nametag(self) -> None:
        tag = {"name": self.tag_name.get().strip() or "Name", "title": self.tag_title.get().strip()}
        selection = self.tag_list.curselection()
        if selection:
            self.config.nametags[selection[0]] = tag
        else:
            self.config.nametags.append(tag)
        self.config.nametag_name, self.config.nametag_title = tag["name"], tag["title"]
        self._refresh_nametags()
        self.schedule_save()

    def _delete_nametag(self) -> None:
        selection = self.tag_list.curselection()
        if not selection:
            return
        del self.config.nametags[selection[0]]
        if self.config.nametags:
            tag = self.config.nametags[min(selection[0], len(self.config.nametags) - 1)]
            self.config.nametag_name, self.config.nametag_title = tag["name"], tag.get("title", "")
        else:
            self._vars["nametag"].set(False)
        self._refresh_nametags()
        self.schedule_save()

    # --- preview and dragging ------------------------------------------------------

    def _scale(self) -> tuple[float, float]:
        return self.config.output_width / PREVIEW_W, self.config.output_height / PREVIEW_H

    def _hit(self, event) -> str | None:
        if self.studio is None:
            return None
        sx, sy = self._scale()
        x, y = event.x * sx, event.y * sy
        for name in ("nametag", "logo"):
            box = self.studio.pipeline.overlay_boxes.get(name)
            if box and box[0] <= x <= box[0] + box[2] and box[1] <= y <= box[1] + box[3]:
                return name
        return None

    def _on_motion(self, event) -> None:
        if self._drag is None:
            self._hover = self._hit(event)
            self.canvas.configure(cursor="fleur" if self._hover else "")

    def _on_press(self, event) -> None:
        item = self._hit(event)
        if item is None:
            return
        sx, sy = self._scale()
        cx, cy = getattr(self.config, f"{item}_x"), getattr(self.config, f"{item}_y")
        self._drag = {"item": item, "dx": event.x * sx / self.config.output_width - cx,
                      "dy": event.y * sy / self.config.output_height - cy}

    def _on_drag(self, event) -> None:
        if self._drag is None:
            return
        sx, sy = self._scale()
        item = self._drag["item"]
        x = event.x * sx / self.config.output_width - self._drag["dx"]
        y = event.y * sy / self.config.output_height - self._drag["dy"]
        setattr(self.config, f"{item}_x", min(max(x, 0.0), 1.0))
        setattr(self.config, f"{item}_y", min(max(y, 0.0), 1.0))

    def _on_release(self, _event) -> None:
        if self._drag is not None:
            self._drag = None
            self.schedule_save()

    def _update_preview(self) -> None:
        studio = self.studio
        frame = studio.latest_output if studio is not None else None
        if frame is not None and frame is not self._last_frame:
            self._last_frame = frame
            small = cv2.resize(frame, (PREVIEW_W, PREVIEW_H), interpolation=cv2.INTER_AREA)
            self._photo = ImageTk.PhotoImage(Image.fromarray(small))
            self.canvas.itemconfigure(self._image_id, image=self._photo)
            self.canvas.itemconfigure(self._text_id, state="hidden")
        # Outline the logo or name tag under the mouse or being dragged.
        item = self._drag["item"] if self._drag else self._hover
        box = studio.pipeline.overlay_boxes.get(item) if (studio is not None and item) else None
        if box:
            sx, sy = self._scale()
            x, y, w, h = box
            self.canvas.coords(self._outline_id, x / sx, y / sy, (x + w) / sx, (y + h) / sy)
            self.canvas.itemconfigure(self._outline_id, state="normal")
        else:
            self.canvas.itemconfigure(self._outline_id, state="hidden")
        self.root.after(40, self._update_preview)

    def _update_status(self) -> None:
        studio = self.studio
        if self._start_error:
            self.canvas.itemconfigure(self._text_id, text=self._start_error)
        if studio is not None:
            s = studio.status
            self.capture_label.configure(text=f"Empfangen: {s.camera_size}" if s.camera_ok else "Warte auf Kamerabild …")
            text = (f"Ausgabe {s.output_fps:4.1f} Bilder/s   ·   Kamera {s.camera_fps:4.1f} Bilder/s   ·   "
                    f"KI auf {'Grafikkarte' if studio.ai_on_gpu else 'CPU (langsamer)'}")
            if s.message:
                text += f"\n{s.message}"
            self.status.configure(text=text)
            if studio.virtual_cam is not None:
                self.vcam_label.configure(text="Virtuelle Kamera aktiv: in Teams/Zoom „OBS Virtual Camera“ "
                                               "als Kamera auswählen.")
            elif not self.config.virtual_camera:
                self.vcam_label.configure(text="Virtuelle Kamera ist ausgeschaltet (virtual_camera in config.json).")
            else:
                self.vcam_label.configure(text=f"Virtuelle Kamera nicht verfügbar: {studio.virtual_cam_error or '–'}")
        self.root.after(500, self._update_status)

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
