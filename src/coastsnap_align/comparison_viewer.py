"""Target comparison helpers and an independent photo-review command."""

from functools import partial
from pathlib import Path

from PIL import Image, ImageOps

from .viewer import PhotoCache, PhotoViewer, decode_photo, discover_photos


def load_target(path):
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"Target image does not exist: {path}")
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def comparison_photos(folder, target):
    paths = [p for p in discover_photos(folder) if p.resolve() != Path(target).resolve()]
    if not paths:
        raise ValueError("No aligned photos found after excluding the target image")
    return paths


class TargetComparisonViewer(PhotoViewer):
    """Same-position target/photo switching, with a fixed decoded target in memory."""

    navigation_help = "Left / Right: previous / next photo · Space: switch target / aligned photo"

    def __init__(self, root, paths, target, *, preload=3, cache_mb=128, cache=None):
        import tkinter as tk
        from tkinter import ttk

        self.target = Path(target)
        self.target_image = load_target(target)
        self.showing_target = False
        self._target_photo = None
        self._target_bounds = None
        if cache is None:
            cache = PhotoCache(
                paths,
                preload,
                cache_mb * 1024**2,
                decoder=partial(decode_photo, expected_size=self.target_image.size),
            )
        super().__init__(root, paths, cache=cache)
        self.toggle_text = tk.StringVar(master=root, value="Show target  [Space]")
        self.mode = tk.StringVar(master=root, value="Aligned photo")
        footer = ttk.Frame(root, padding=(10, 0, 10, 10))
        footer.grid(row=2, column=0, sticky="ew")
        footer.columnconfigure(0, weight=1)
        ttk.Label(footer, textvariable=self.mode).grid(row=0, column=0, sticky="w")
        self.toggle_button = ttk.Button(
            footer, textvariable=self.toggle_text, command=self.toggle_target, state="disabled"
        )
        self.toggle_button.grid(row=0, column=1)

        # Handle Space before button-class bindings so it cannot also activate Next.
        def bind_space(widget):
            widget.bind("<KeyPress-space>", self.toggle_target)
            widget.bind("<KeyRelease-space>", lambda event: "break")
            for child in widget.winfo_children():
                bind_space(child)

        bind_space(root)
        self.root.title("CoastSnap target comparison")

    def show_ready(self):
        previous_index = self.displayed_index
        super().show_ready()
        if self._display_key is None:
            return
        # During a resize the old aligned preview remains visible until its new
        # size finishes loading. Keep the target at that same displayed size.
        bounds = self._display_key[1]
        if self._target_bounds != bounds:
            preview = self.target_image.copy()
            preview.thumbnail(bounds, Image.Resampling.LANCZOS)
            photo = self.ImageTk.PhotoImage(preview, master=self.root)
            if self.showing_target:
                self.canvas.itemconfigure(self._image_item, image=photo)
            self._target_photo = photo
            self._target_bounds = bounds
        if self.displayed_index != previous_index:
            self.showing_target = False
        self._apply_display()

    def _apply_display(self):
        photo = self._target_photo if self.showing_target else self._photo
        if photo is not None:
            self.canvas.itemconfigure(self._image_item, image=photo)
        self.toggle_button.configure(
            state="normal"
            if self._target_photo is not None and self._photo is not None
            else "disabled"
        )
        self.toggle_text.set(
            "Show aligned photo  [Space]" if self.showing_target else "Show target  [Space]"
        )
        self.mode.set(f"TARGET · {self.target.name}" if self.showing_target else "ALIGNED PHOTO")
        name = (
            self.paths[self.displayed_index].name
            if self.displayed_index is not None
            else "Loading…"
        )
        self.root.title(
            f"CoastSnap target comparison — {'TARGET' if self.showing_target else 'ALIGNED'} — {name}"
        )

    def toggle_target(self, event=None):
        if self._target_photo is not None and self._photo is not None:
            self.showing_target = not self.showing_target
            self._apply_display()
        return "break"


def launch_comparison(folder, target, *, preload=3, cache_mb=128):
    paths = comparison_photos(folder, target)
    if type(preload) is not int or preload < 0 or type(cache_mb) is not int or cache_mb < 1:
        raise ValueError("preload must be nonnegative and cache-mb must be positive")
    # Validate the target before opening a window.
    if not Path(target).is_file():
        raise ValueError(f"Target image does not exist: {target}")
    try:
        import tkinter as tk
    except ImportError as exc:
        raise ValueError("The viewer needs Tkinter (python3-tk on Ubuntu)") from exc
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        raise ValueError("The viewer needs a desktop display with Tk support") from exc
    viewer = None
    try:
        viewer = TargetComparisonViewer(root, paths, target, preload=preload, cache_mb=cache_mb)
        root.mainloop()
    finally:
        if viewer is not None:
            viewer.close()
        else:
            root.destroy()
