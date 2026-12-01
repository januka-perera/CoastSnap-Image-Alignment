"""Simple arrow-key photo viewer with bounded background preloading."""

import re
import threading
from collections import OrderedDict, deque
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageOps

from .images import IMAGE_SUFFIXES


def discover_photos(folder):
    folder = Path(folder)
    if not folder.is_dir():
        raise ValueError(f"Image directory does not exist: {folder}")
    paths = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES]
    paths.sort(
        key=lambda p: [int(s) if s.isdigit() else s.casefold() for s in re.split(r"(\d+)", p.name)]
    )
    if not paths:
        raise ValueError("No photos found. Choose a folder containing the collected aligned images")
    return paths


def decode_photo(path, bounds, *, expected_size=None):
    """Decode/resize off the UI thread, retaining original aspect and orientation."""
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        if expected_size is not None and image.size != expected_size:
            raise ValueError(
                f"Photo dimensions {image.size} differ from target dimensions {expected_size}; "
                "choose images aligned to this target"
            )
        image.thumbnail(bounds, Image.Resampling.LANCZOS)
        return image


@dataclass
class Frame:
    image: Image.Image | None = None
    error: str | None = None

    @property
    def byte_size(self):
        return self.image.width * self.image.height * 3 if self.image else 0


class PhotoCache:
    """One decoder worker, latest-request priority, and a bounded photo cache.

    No Tk work happens in the worker. The requested photo is pinned so prefetching
    cannot evict it before the UI displays it. Obsolete queued work is discarded.
    """

    def __init__(self, paths, preload=3, cache_bytes=128 * 1024**2, decoder=decode_photo):
        if type(preload) is not int or preload < 0:
            raise ValueError("preload must be a nonnegative integer")
        if type(cache_bytes) is not int or cache_bytes < 1:
            raise ValueError("cache size must be positive")
        self.paths, self.preload, self.limit, self.decoder = (
            tuple(paths),
            preload,
            cache_bytes,
            decoder,
        )
        self._condition = threading.Condition()
        self._cache = OrderedDict()
        self._bytes = 0
        self._queue = deque()
        self._wanted = {}
        self._requested = self._loading = None
        self._closed = False
        self._worker = threading.Thread(target=self._run, name="photo-preloader", daemon=True)
        self._worker.start()

    def request(self, index, bounds):
        if not 0 <= index < len(self.paths) or min(bounds) < 1:
            raise ValueError("Invalid photo index or viewport size")
        bounds = tuple(bounds)
        order = [index]
        for distance in range(1, min(self.preload, len(self.paths) - 1) + 1):
            order.extend(
                i for i in (index + distance, index - distance) if 0 <= i < len(self.paths)
            )
        with self._condition:
            if self._closed:
                return
            self._requested = (index, bounds)
            # Old sizes are no longer useful after a resize.
            for key in list(self._cache):
                if key[1] != bounds:
                    self._bytes -= self._cache.pop(key).byte_size
            self._wanted = {(i, bounds): rank for rank, i in enumerate(order)}
            self._queue = deque(
                (i, bounds)
                for i in order
                if (i, bounds) not in self._cache and (i, bounds) != self._loading
            )
            self._condition.notify()

    def get(self, index, bounds):
        with self._condition:
            key = (index, tuple(bounds))
            frame = self._cache.get(key)
            if frame is not None:
                self._cache.move_to_end(key)
            return frame

    @property
    def byte_size(self):
        with self._condition:
            return self._bytes

    def close(self):
        with self._condition:
            self._closed = True
            self._queue.clear()
            self._cache.clear()
            self._bytes = 0
            self._condition.notify()
        self._worker.join(timeout=0.2)

    def _run(self):
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._closed or self._queue)
                if self._closed:
                    return
                key = self._loading = self._queue.popleft()
            index, bounds = key
            try:
                frame = Frame(image=self.decoder(self.paths[index], bounds))
            except Exception as exc:
                frame = Frame(error=f"{type(exc).__name__}: {exc}")
            with self._condition:
                self._loading = None
                if self._closed:
                    return
                if key not in self._wanted:
                    continue
                self._cache[key] = frame
                self._bytes += frame.byte_size
                while self._bytes > self.limit and len(self._cache) > 1:
                    # Retain closer neighbors before more distant prefetches.
                    # Otherwise a small cache could evict "next" to load "next+3".
                    victim = max(
                        (k for k in self._cache if k != self._requested),
                        key=lambda k: self._wanted.get(
                            k, len(self.paths) + abs(k[0] - self._requested[0])
                        ),
                    )
                    self._bytes -= self._cache.pop(victim).byte_size


class PhotoViewer:
    navigation_help = (
        "Left / Right: previous / next photo · nearby photos preload in the background"
    )

    def __init__(self, root, paths, *, preload=3, cache_mb=128, cache=None):
        import tkinter as tk
        from tkinter import ttk

        from PIL import ImageTk

        self.root, self.paths, self.ImageTk = root, tuple(paths), ImageTk
        self.cache = cache if cache is not None else PhotoCache(paths, preload, cache_mb * 1024**2)
        self.requested_index = 0
        self.displayed_index = None
        self._bounds = None
        self._display_key = None
        self._photo = None
        self._closed = False
        self._resize_timer = self._poll_timer = None
        self.caption = tk.StringVar(master=root, value=f"Opening {self.paths[0].name}…")
        self.status = tk.StringVar(master=root, value="Loading first photo…")
        root.title("CoastSnap photo viewer")
        root.geometry("1100x800")
        root.minsize(500, 350)
        root.rowconfigure(0, weight=1)
        root.columnconfigure(0, weight=1)
        self.canvas = tk.Canvas(root, background="#101820", highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self._image_item = self.canvas.create_image(0, 0, anchor="center")
        controls = ttk.Frame(root, padding=10)
        controls.grid(row=1, column=0, sticky="ew")
        controls.columnconfigure(1, weight=1)
        self.previous = ttk.Button(controls, text="← Previous", command=lambda: self.step(-1))
        self.previous.grid(row=0, column=0, padx=(0, 12))
        ttk.Label(controls, textvariable=self.caption, anchor="center", wraplength=750).grid(
            row=0, column=1, sticky="ew"
        )
        self.next = ttk.Button(controls, text="Next →", command=lambda: self.step(1))
        self.next.grid(row=0, column=2, padx=(12, 0))
        ttk.Label(controls, textvariable=self.status).grid(
            row=1, column=0, columnspan=3, sticky="w", pady=(6, 0)
        )
        root.bind("<Left>", lambda event: self.step(-1))
        root.bind("<Right>", lambda event: self.step(1))
        root.bind("<Home>", lambda event: self.navigate(0))
        root.bind("<End>", lambda event: self.navigate(len(self.paths) - 1))
        root.bind("<Escape>", lambda event: self.close())
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.canvas.bind("<Configure>", self.resize)
        self._update_buttons()
        self._poll_timer = root.after(30, self.poll)

    def _update_buttons(self):
        self.previous.configure(state="disabled" if self.requested_index == 0 else "normal")
        self.next.configure(
            state="disabled" if self.requested_index == len(self.paths) - 1 else "normal"
        )

    def resize(self, event):
        self.canvas.coords(self._image_item, event.width / 2, event.height / 2)
        if self._resize_timer is not None:
            self.root.after_cancel(self._resize_timer)
        self._resize_timer = self.root.after(100, self.request_current)

    def request_current(self):
        self._resize_timer = None
        bounds = (self.canvas.winfo_width(), self.canvas.winfo_height())
        if min(bounds) <= 1 or self._closed:
            return
        self._bounds = bounds
        self.cache.request(self.requested_index, bounds)
        self.status.set(
            f"Loading {self.requested_index + 1} / {len(self.paths)} · current photo stays visible"
        )
        self.show_ready()

    def step(self, delta):
        self.navigate(self.requested_index + delta)
        return "break"

    def navigate(self, index):
        index = max(0, min(index, len(self.paths) - 1))
        if index != self.requested_index:
            self.requested_index = index
            self._update_buttons()
            self.request_current()
        return "break"

    def show_ready(self):
        if self._bounds is None:
            return
        key = (self.requested_index, self._bounds)
        if key == self._display_key:
            self.status.set(self.navigation_help)
            return
        frame = self.cache.get(*key)
        if frame is None:
            return
        if frame.error:
            self.status.set(f"Cannot open {self.paths[self.requested_index].name}: {frame.error}")
            return
        # Build the new Tk image first. Do not clear the canvas or release the old
        # PhotoImage while decoding/loading, so transitions never insert a blank.
        photo = self.ImageTk.PhotoImage(frame.image, master=self.root)
        self.canvas.itemconfigure(self._image_item, image=photo)
        self._photo = photo
        self._display_key = key
        self.displayed_index = self.requested_index
        name = self.paths[self.displayed_index].name
        self.caption.set(f"{self.displayed_index + 1} / {len(self.paths)} · {name}")
        self.root.title(f"CoastSnap photo viewer — {name}")
        self.status.set(self.navigation_help)

    def poll(self):
        if not self._closed:
            self.show_ready()
            self._poll_timer = self.root.after(30, self.poll)

    def close(self):
        if self._closed:
            return
        self._closed = True
        for timer in (self._poll_timer, self._resize_timer):
            if timer is not None:
                self.root.after_cancel(timer)
        self.cache.close()
        self.root.destroy()


def launch_viewer(folder, *, preload=3, cache_mb=128):
    paths = discover_photos(folder)
    if type(preload) is not int or preload < 0 or type(cache_mb) is not int or cache_mb < 1:
        raise ValueError("preload must be nonnegative and cache-mb must be positive")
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
        viewer = PhotoViewer(root, paths, preload=preload, cache_mb=cache_mb)
        root.mainloop()
    finally:
        if viewer is not None:
            viewer.close()
        else:
            root.destroy()
