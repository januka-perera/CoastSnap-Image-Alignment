"""Local Tk polygon editor. The document model also works without a GUI/display."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .images import mask_output_paths, rasterize_polygons, read_rgb, save_mask


@dataclass(frozen=True)
class Region:
    kind: str
    vertices: tuple[tuple[float, float], ...]


class MaskDocument:
    """Original-resolution editable polygons; exclusions always take precedence."""

    def __init__(self, shape):
        self.shape = tuple(shape[:2])
        self.regions: list[Region] = []
        self._history: list[list[Region]] = []
        self._saved: tuple[Region, ...] = ()

    @property
    def dirty(self):
        return tuple(self.regions) != self._saved

    def mark_saved(self):
        self._saved = tuple(self.regions)

    def _replace(self, regions):
        if regions != self.regions:
            self._history.append(self.regions[:])
            self.regions = regions

    def add(self, kind, vertices):
        if kind not in {"include", "exclude"}:
            raise ValueError("Region must be include or exclude")
        pts = np.asarray(vertices, dtype=float)
        rasterize_polygons(self.shape, {kind: [pts.tolist()]}, allow_empty=True)
        area = (
            abs(
                np.dot(pts[:, 0], np.roll(pts[:, 1], -1))
                - np.dot(pts[:, 1], np.roll(pts[:, 0], -1))
            )
            / 2
        )
        if area < 0.5:
            raise ValueError("Draw a polygon with at least three distinct, non-collinear vertices")
        region = Region(kind, tuple(tuple(p) for p in pts.tolist()))
        self._replace([*self.regions, region])

    def include_whole_image(self):
        h, w = self.shape
        self.add("include", [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])

    def remove(self, index):
        self._replace([r for i, r in enumerate(self.regions) if i != index])

    def clear(self):
        self._replace([])

    def undo(self):
        if self._history:
            self.regions = self._history.pop()

    def polygons(self):
        return {
            kind: [
                [list(point) for point in region.vertices]
                for region in self.regions
                if region.kind == kind
            ]
            for kind in ("include", "exclude")
        }

    def mask(self):
        data = self.polygons()
        # A new editor document starts excluded, unlike exclusion-only legacy JSON.
        if not data["include"]:
            return np.zeros(self.shape, np.uint8)
        return rasterize_polygons(self.shape, data, allow_empty=True)

    def load(self, data):
        rasterize_polygons(self.shape, data, allow_empty=True)
        replacement = MaskDocument(self.shape)
        if not data.get("include"):
            replacement.include_whole_image()
        for kind in ("include", "exclude"):
            for points in data.get(kind, []):
                replacement.add(kind, points)
        self._replace(replacement.regions)


def save_document(document, image, target: Path, output: Path):
    """Export an upright, original-resolution mask, preview and editable JSON sidecar."""
    sidecar = output.with_name(output.stem + "_polygons.json")
    outputs = (*mask_output_paths(output), sidecar)
    if target.resolve() in {p.resolve() for p in outputs}:
        raise ValueError("Mask outputs must not overwrite the target image")
    mask = document.mask()
    if not mask.any():
        raise ValueError("The mask is empty. Draw an included region before saving")
    save_mask(image, mask, output)
    sidecar.write_text(json.dumps(document.polygons(), indent=2) + "\n", encoding="utf-8")
    document.mark_saved()
    return outputs


class MaskEditor:
    """Tk UI with a viewport-sized raster, so zoom never creates a huge display bitmap."""

    def __init__(self, root, target: Path, output: Path):
        import tkinter as tk
        from tkinter import filedialog, messagebox, ttk

        from PIL import ImageTk

        self.root, self.tk, self.ttk = root, tk, ttk
        self.dialogs, self.messages, self.ImageTk = filedialog, messagebox, ImageTk
        self.target, self.output = target, output
        self.image = read_rgb(target)
        self.document = MaskDocument(self.image.shape)
        self.draft = []
        self.zoom = 1.0
        self.offset = np.zeros(2)
        self._pan = None
        self._space = False
        self._render_pending = False
        self._initial_fit_pending = True
        self.kind = tk.StringVar(value="include")
        self.view = tk.StringVar(value="Overlay")
        self.status = tk.StringVar(value="Draw a polygon around a stable region to begin.")
        self.coverage = tk.StringVar()
        self.destination = tk.StringVar()
        root.title(f"CoastSnap mask editor — {target.name}")
        root.geometry("1180x800")
        root.minsize(860, 600)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(1, weight=1)
        toolbar = ttk.Frame(root, padding=(12, 10))
        toolbar.grid(row=0, column=0, sticky="ew")
        ttk.Label(toolbar, text="TARGET MASK", font=("Segoe UI", 12, "bold")).pack(side="left")
        ttk.Label(
            toolbar, text=f"  {target.name}  ·  {self.image.shape[1]} × {self.image.shape[0]} px"
        ).pack(side="left")
        ttk.Button(toolbar, text="Fit image", command=self.fit).pack(side="right", padx=3)
        ttk.Button(toolbar, text="+", width=3, command=lambda: self.zoom_at(1.3)).pack(side="right")
        ttk.Button(toolbar, text="−", width=3, command=lambda: self.zoom_at(1 / 1.3)).pack(
            side="right", padx=3
        )
        view = ttk.Combobox(
            toolbar,
            textvariable=self.view,
            values=("Overlay", "Mask", "Image"),
            state="readonly",
            width=10,
        )
        view.pack(side="right", padx=12)
        view.bind("<<ComboboxSelected>>", lambda event: self.refresh())
        body = ttk.Frame(root, padding=(12, 0, 12, 0))
        body.grid(row=1, column=0, sticky="nsew")
        body.rowconfigure(0, weight=1)
        body.columnconfigure(0, weight=1)
        self.canvas = tk.Canvas(
            body, background="#172330", highlightthickness=0, cursor="crosshair"
        )
        self.canvas.grid(row=0, column=0, sticky="nsew")
        panel = ttk.Frame(body, padding=(14, 0, 0, 0), width=245)
        panel.grid(row=0, column=1, sticky="ns")
        ttk.Label(panel, text="Draw regions", font=("Segoe UI", 11, "bold")).pack(
            anchor="w", pady=(0, 8)
        )
        for value, label in (
            ("include", "Include stable features"),
            ("exclude", "Exclude an area"),
        ):
            ttk.Radiobutton(
                panel, text=label, variable=self.kind, value=value, command=self.change_kind
            ).pack(anchor="w", pady=3)
        ttk.Label(
            panel,
            text="Click vertices. Enter, right-click,\nor click the first vertex to finish.",
            justify="left",
        ).pack(anchor="w", pady=10)
        for label, command in (
            ("Finish polygon  [Enter]", self.finish_polygon),
            ("Undo vertex  [Backspace]", self.undo_vertex),
            ("Cancel polygon  [Esc]", self.cancel_polygon),
        ):
            ttk.Button(panel, text=label, command=command).pack(fill="x", pady=2)
        ttk.Separator(panel).pack(fill="x", pady=12)
        ttk.Label(panel, text="Regions").pack(anchor="w")
        self.region_list = tk.Listbox(
            panel, height=8, width=29, exportselection=False, activestyle="none"
        )
        self.region_list.pack(fill="both", expand=True, pady=6)
        for label, command in (
            ("Delete selected region", self.delete_region),
            ("Undo edit  [Ctrl+Z]", self.undo),
            ("Include whole image", self.include_whole),
            ("Clear all", self.clear),
        ):
            ttk.Button(panel, text=label, command=command).pack(fill="x", pady=2)
        ttk.Label(panel, textvariable=self.coverage).pack(anchor="w", pady=(12, 4))
        footer = ttk.Frame(root, padding=12)
        footer.grid(row=2, column=0, sticky="ew")
        footer.columnconfigure(0, weight=1)
        ttk.Label(footer, textvariable=self.status, wraplength=720).grid(
            row=0, column=0, sticky="w"
        )
        ttk.Label(
            footer,
            text="Wheel: zoom  ·  Middle-drag or Shift-drag: pan  ·  Exclusions override inclusions",
        ).grid(row=1, column=0, sticky="w", pady=(4, 2))
        ttk.Label(footer, textvariable=self.destination, wraplength=720).grid(
            row=2, column=0, sticky="w"
        )
        buttons = ttk.Frame(footer)
        buttons.grid(row=0, column=1, rowspan=3, sticky="se", padx=(15, 0))
        ttk.Button(buttons, text="Open polygons…", command=self.load).pack(fill="x", pady=2)
        ttk.Button(buttons, text="Save as…", command=lambda: self.save(choose=True)).pack(
            fill="x", pady=2
        )
        ttk.Button(buttons, text="Save mask  [Ctrl+S]", command=self.save).pack(fill="x", pady=2)
        self.canvas.bind("<Configure>", self.configure_canvas)
        self.canvas.bind("<Button-1>", self.click)
        self.canvas.bind("<B1-Motion>", self.pan_motion)
        self.canvas.bind("<ButtonRelease-1>", self.end_pan)
        self.canvas.bind("<Double-Button-1>", lambda event: self.finish_polygon())
        self.canvas.bind("<Button-3>", lambda event: self.finish_polygon())
        self.canvas.bind("<Button-2>", self.start_pan)
        self.canvas.bind("<B2-Motion>", self.pan_motion)
        self.canvas.bind("<ButtonRelease-2>", self.end_pan)
        self.canvas.bind("<MouseWheel>", self.wheel)
        self.canvas.bind("<Button-4>", self.wheel)
        self.canvas.bind("<Button-5>", self.wheel)
        for key, action in (
            ("<Return>", self.finish_polygon),
            ("<Escape>", self.cancel_polygon),
            ("<BackSpace>", self.undo_vertex),
            ("<Control-z>", self.undo),
            ("<Control-s>", self.save),
            ("<Control-o>", self.load),
            ("<Home>", self.fit),
        ):
            root.bind(key, lambda event, action=action: action())
        root.bind("<KeyPress-space>", lambda event: self.space(True))
        root.bind("<KeyRelease-space>", lambda event: self.space(False))
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.refresh()
        root.after_idle(self.fit)

    def space(self, pressed):
        self._space = pressed
        self.canvas.configure(cursor="fleur" if pressed else "crosshair")

    def fit(self):
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        if width <= 1 or height <= 1:
            # Tk lays out widgets asynchronously. A Configure event will retry
            # once a real viewport exists, including after mapping a hidden window.
            self._initial_fit_pending = True
            return
        h, w = self.image.shape[:2]
        self.zoom = 0.96 * min(width / w, height / h)
        self.offset = (np.array([width, height]) - np.array([w, h]) * self.zoom) / 2
        self._initial_fit_pending = False
        self.schedule_render()

    def configure_canvas(self, event):
        if self._initial_fit_pending:
            self.fit()
        else:
            self.schedule_render()

    def zoom_at(self, factor, anchor=None):
        if anchor is None:
            anchor = np.array([self.canvas.winfo_width(), self.canvas.winfo_height()]) / 2
        else:
            anchor = np.asarray(anchor)
        new_zoom = float(np.clip(self.zoom * factor, 0.005, 64))
        self.offset = anchor - (anchor - self.offset) * (new_zoom / self.zoom)
        self.zoom = new_zoom
        self.schedule_render()

    def wheel(self, event):
        upward = getattr(event, "num", None) == 4 or getattr(event, "delta", 0) > 0
        self.zoom_at(1.2 if upward else 1 / 1.2, [event.x, event.y])
        return "break"

    def start_pan(self, event):
        self._pan = (np.array([event.x, event.y]), self.offset.copy())
        self.canvas.configure(cursor="fleur")

    def pan_motion(self, event):
        if self._pan is not None:
            start, offset = self._pan
            self.offset = offset + [event.x, event.y] - start
            self.schedule_render()

    def end_pan(self, event):
        self._pan = None
        self.canvas.configure(cursor="fleur" if self._space else "crosshair")

    def image_point(self, x, y):
        position = (np.array([x, y]) - self.offset) / self.zoom
        h, w = self.image.shape[:2]
        if not (0 <= position[0] < w and 0 <= position[1] < h):
            return None
        # Canvas image edges enclose pixel centers; store OpenCV center coordinates.
        return np.clip(position - 0.5, [0, 0], [w - 1, h - 1]).tolist()

    def click(self, event):
        self.canvas.focus_set()
        if self._space or event.state & 0x0001:
            self.start_pan(event)
            return
        point = self.image_point(event.x, event.y)
        if point is None:
            return
        if len(self.draft) >= 3 and np.linalg.norm(np.array(point) - self.draft[0]) * self.zoom < 9:
            self.finish_polygon()
            return
        if not self.draft or np.linalg.norm(np.array(point) - self.draft[-1]) * self.zoom > 2:
            self.draft.append(point)
        self.status.set(
            f"{self.kind.get().capitalize()} polygon: {len(self.draft)} vertices. Enter to finish."
        )
        self.schedule_render()

    def change_kind(self):
        if self.draft:
            self.status.set(f"Current polygon will {self.kind.get()} its region. Enter to finish.")
        self.schedule_render()

    def finish_polygon(self):
        if not self.draft:
            return
        try:
            self.document.add(self.kind.get(), self.draft)
        except ValueError as exc:
            self.status.set(str(exc))
            return
        self.draft = []
        self.status.set("Polygon added. Draw another region or save the mask.")
        self.refresh()

    def undo_vertex(self):
        if self.draft:
            self.draft.pop()
            self.status.set(f"{len(self.draft)} draft vertices remaining.")
            self.schedule_render()

    def cancel_polygon(self):
        self.draft = []
        self.status.set("Unfinished polygon cancelled.")
        self.schedule_render()

    def undo(self):
        if self.draft:
            self.undo_vertex()
        else:
            self.document.undo()
            self.status.set("Undid the last region edit.")
            self.refresh()

    def delete_region(self):
        selected = self.region_list.curselection()
        if selected:
            self.document.remove(selected[0])
            self.refresh()

    def include_whole(self):
        self.document.include_whole_image()
        self.status.set("Included the whole image; existing exclusions still apply.")
        self.refresh()

    def clear(self):
        if not (self.document.regions or self.draft):
            return
        if self.messages.askyesno(
            "Clear mask", "Remove all regions and start with everything excluded?", parent=self.root
        ):
            self.document.clear()
            self.draft = []
            self.refresh()

    def refresh(self):
        mask = self.document.mask() != 0
        if self.view.get() == "Mask":
            self._preview = Image.fromarray(mask.astype(np.uint8) * 255)
        elif self.view.get() == "Image":
            self._preview = Image.fromarray(self.image)
        else:
            overlay = self.image.copy()
            # An empty mask must not obscure the photograph the user needs to draw on.
            if mask.any():
                overlay[~mask] //= 3
            overlay[mask] = ((overlay[mask].astype(np.uint16) * 3 + [40, 210, 150]) // 4).astype(
                np.uint8
            )
            self._preview = Image.fromarray(overlay)
        self.region_list.delete(0, "end")
        for index, region in enumerate(self.document.regions):
            self.region_list.insert(
                "end", f"{index + 1}. {region.kind.capitalize()} · {len(region.vertices)} vertices"
            )
        self.coverage.set(f"Included area: {mask.mean():.1%}")
        self.destination.set(f"Output: {self.output}")
        dirty = " *" if self.document.dirty else ""
        self.root.title(f"CoastSnap mask editor — {self.target.name}{dirty}")
        self.schedule_render()

    def schedule_render(self):
        if not self._render_pending:
            self._render_pending = True
            self.root.after_idle(self.render)

    def render(self):
        self._render_pending = False
        width, height = max(self.canvas.winfo_width(), 1), max(self.canvas.winfo_height(), 1)
        frame = Image.new("RGB", (width, height), "#172330")
        h, w = self.image.shape[:2]
        left, top = np.maximum(np.floor(self.offset), 0).astype(int)
        right, bottom = np.minimum(
            np.ceil(self.offset + [w * self.zoom, h * self.zoom]), [width, height]
        ).astype(int)
        if right > left and bottom > top:
            box = (
                (left - self.offset[0]) / self.zoom,
                (top - self.offset[1]) / self.zoom,
                (right - self.offset[0]) / self.zoom,
                (bottom - self.offset[1]) / self.zoom,
            )
            resampling = (
                Image.Resampling.NEAREST if self.view.get() == "Mask" else Image.Resampling.BILINEAR
            )
            tile = self._preview.transform(
                (right - left, bottom - top), Image.Transform.EXTENT, box, resample=resampling
            )
            frame.paste(tile, (left, top))
        self._photo = self.ImageTk.PhotoImage(frame, master=self.root)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self._photo)
        for region in self.document.regions:
            points = (np.array(region.vertices) + 0.5) * self.zoom + self.offset
            self.canvas.create_polygon(
                points.ravel().tolist(),
                fill="",
                width=2,
                outline="#53e3ae" if region.kind == "include" else "#ff877c",
            )
        if self.draft:
            points = (np.array(self.draft) + 0.5) * self.zoom + self.offset
            color = "#53e3ae" if self.kind.get() == "include" else "#ff877c"
            if len(points) > 1:
                self.canvas.create_line(points.ravel().tolist(), fill=color, width=2, dash=(5, 3))
            for x, y in points:
                self.canvas.create_oval(x - 4, y - 4, x + 4, y + 4, fill=color, outline="white")

    def save(self, choose=False):
        if self.draft:
            self.messages.showinfo(
                "Finish polygon",
                "Finish or cancel the current polygon before saving.",
                parent=self.root,
            )
            return False
        output = self.output
        if choose:
            selected = self.dialogs.asksaveasfilename(
                parent=self.root,
                title="Save target mask",
                initialdir=str(output.parent),
                initialfile=output.name,
                defaultextension=".png",
                filetypes=[("PNG mask", "*.png")],
                confirmoverwrite=False,
            )
            if not selected:
                return False
            output = Path(selected)
        paths = (*mask_output_paths(output), output.with_name(output.stem + "_polygons.json"))
        if any(path.exists() for path in paths):
            if not self.messages.askyesno(
                "Replace mask files",
                "Replace the existing mask, preview and polygon files for this name?",
                parent=self.root,
            ):
                return False
        try:
            save_document(self.document, self.image, self.target, output)
        except (ValueError, OSError) as exc:
            self.messages.showerror("Could not save mask", str(exc), parent=self.root)
            return False
        self.output = output
        self.refresh()
        self.status.set(
            f"Saved {output.name}, {output.stem}_preview.png and {output.stem}_polygons.json"
        )
        return True

    def load(self):
        if (self.document.dirty or self.draft) and not self.messages.askyesno(
            "Open polygons",
            "Discard unsaved edits and open another polygon file?",
            parent=self.root,
        ):
            return
        selected = self.dialogs.askopenfilename(
            parent=self.root,
            title="Open mask polygons",
            initialdir=str(self.output.parent),
            filetypes=[("Polygon JSON", "*.json")],
        )
        if not selected:
            return
        try:
            data = json.loads(Path(selected).read_text(encoding="utf-8"))
            self.document.load(data)
        except (ValueError, OSError) as exc:
            self.messages.showerror("Could not open polygons", str(exc), parent=self.root)
            return
        self.draft = []
        self.status.set("Polygons loaded. Check the preview against this target before saving.")
        self.refresh()

    def close(self):
        if self.document.dirty or self.draft:
            answer = self.messages.askyesnocancel(
                "Unsaved mask", "Save the mask before closing?", parent=self.root
            )
            if answer is None or (answer and not self.save()):
                return
        self.root.destroy()


def launch_mask_editor(target: Path, output: Path):
    """Import Tk only on interactive use; batch registration remains headless."""
    # Fail on input errors before opening a window.
    if not target.is_file():
        raise ValueError(f"Target image does not exist: {target}")
    if output.suffix.lower() != ".png":
        raise ValueError("Use a .png output for a lossless binary mask")
    try:
        import tkinter as tk
    except ImportError as exc:
        raise ValueError(
            "The editor needs Tkinter. Install Python's Tk support (python3-tk on Ubuntu)."
        ) from exc
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        raise ValueError(
            "The mask editor needs a desktop display with Tk support. Run it on your local computer; use --polygons on a headless server."
        ) from exc
    try:
        MaskEditor(root, target, output)
        root.mainloop()
    finally:
        try:
            root.destroy()
        except tk.TclError:
            pass
