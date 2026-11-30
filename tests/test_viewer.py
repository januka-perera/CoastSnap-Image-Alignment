import os
import threading
import time
from pathlib import Path

import pytest
from PIL import Image

from coastsnap_align.cli import main
from coastsnap_align.viewer import PhotoCache, PhotoViewer, decode_photo, discover_photos


def wait_for(predicate, update=lambda: None):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        update()
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("Timed out waiting for background photo loading")


def test_discovery_uses_natural_order_and_only_files_in_chosen_folder(tmp_path):
    for name in ("image10.PNG", "image2.png", "image1.jpg", "notes.txt"):
        (tmp_path / name).touch()
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested" / "image3.png").touch()
    assert [p.name for p in discover_photos(tmp_path)] == [
        "image1.jpg",
        "image2.png",
        "image10.PNG",
    ]
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="No photos"):
        discover_photos(empty)


def test_decode_fits_without_distorting_and_honors_orientation(tmp_path):
    path = tmp_path / "photo.jpg"
    image = Image.new("RGB", (200, 100), (180, 100, 60))
    exif = Image.Exif()
    exif[274] = 6
    image.save(path, exif=exif)
    preview = decode_photo(path, (100, 100))
    assert preview.size == (50, 100)
    assert preview.mode == "RGB"


def test_preloads_next_photo_before_navigation_and_reuses_it():
    calls = []

    def decode(path, bounds):
        calls.append(path)
        return Image.new("RGB", (20, 20), "white")

    paths = [Path(f"{i}.png") for i in range(4)]
    cache = PhotoCache(paths, preload=2, decoder=decode)
    try:
        cache.request(0, (100, 100))
        wait_for(lambda: cache.get(2, (100, 100)) is not None)
        preloaded = cache.get(1, (100, 100))
        cache.request(1, (100, 100))
        assert cache.get(1, (100, 100)) is preloaded
        assert calls.count(paths[1]) == 1
    finally:
        cache.close()


def test_memory_limit_pins_current_and_prioritizes_nearest_next():
    calls = []

    def decode(path, bounds):
        calls.append(path)
        return Image.new("RGB", (20, 20), "white")

    cache = PhotoCache(
        [Path(f"{i}.png") for i in range(4)], preload=3, cache_bytes=2400, decoder=decode
    )
    try:
        cache.request(0, (100, 100))
        wait_for(lambda: len(calls) == 4)
        assert cache.get(0, (100, 100)) is not None
        assert cache.get(1, (100, 100)) is not None
        assert cache.byte_size <= 2400
    finally:
        cache.close()


def test_rapid_navigation_replaces_obsolete_queued_work():
    started, release = threading.Event(), threading.Event()
    calls = []

    def decode(path, bounds):
        calls.append(int(path.stem))
        if path.stem == "0":
            started.set()
            assert release.wait(5)
        return Image.new("RGB", (20, 20), "white")

    cache = PhotoCache([Path(f"{i}.png") for i in range(6)], preload=1, decoder=decode)
    try:
        cache.request(0, (100, 100))
        assert started.wait(5)
        cache.request(4, (100, 100))
        release.set()
        wait_for(lambda: cache.get(4, (100, 100)) is not None)
        assert calls[:2] == [0, 4]
        assert cache.get(0, (100, 100)) is None
    finally:
        release.set()
        cache.close()


def test_bad_photo_does_not_stop_preloading():
    def decode(path, bounds):
        if path.stem == "0":
            raise OSError("Broken photo")
        return Image.new("RGB", (20, 20), "white")

    cache = PhotoCache([Path("0.png"), Path("1.png")], decoder=decode)
    try:
        cache.request(0, (100, 100))
        wait_for(lambda: cache.get(1, (100, 100)) is not None)
        assert "Broken photo" in cache.get(0, (100, 100)).error
        assert cache.get(1, (100, 100)).image is not None
    finally:
        cache.close()


def test_viewer_cli_dispatch(tmp_path, monkeypatch):
    import coastsnap_align.viewer as module

    calls = []
    monkeypatch.setattr(module, "launch_viewer", lambda *args, **kw: calls.append((args, kw)))
    assert main(["view", "--images", str(tmp_path)]) == 0
    assert calls == [((tmp_path,), {"preload": 3, "cache_mb": 128})]


@pytest.mark.skipif(
    os.environ.get("COASTSNAP_TEST_GUI") != "1", reason="Needs Tk and a desktop/Xvfb display"
)
def test_current_photo_and_filename_stay_visible_until_next_photo_is_ready(
    tmp_path, tk_application
):
    import tkinter as tk

    paths = [tmp_path / "1.png", tmp_path / "2.png"]
    for path, color in zip(paths, ((200, 40, 40), (40, 200, 40))):
        Image.new("RGB", (80, 60), color).save(path)
    started, release = threading.Event(), threading.Event()

    def slow_decode(path, bounds):
        if path == paths[1]:
            started.set()
            assert release.wait(5)
        return decode_photo(path, bounds)

    cache = PhotoCache(paths, decoder=slow_decode)
    root = tk.Toplevel(tk_application)
    viewer = PhotoViewer(root, paths, cache=cache)
    try:
        wait_for(lambda: viewer.displayed_index == 0, root.update)
        assert started.wait(5)
        original_photo = viewer._photo
        canvas_item = viewer._image_item
        viewer.next.invoke()
        root.update()
        assert viewer.displayed_index == 0
        assert viewer._photo is original_photo
        assert viewer.canvas.itemcget(canvas_item, "image") == str(original_photo)
        assert tuple(root.tk.call(str(original_photo), "get", 20, 20)) == (200, 40, 40)
        assert "1.png" in viewer.caption.get()
        release.set()
        wait_for(lambda: viewer.displayed_index == 1, root.update)
        assert viewer._image_item == canvas_item
        assert tuple(root.tk.call(str(viewer._photo), "get", 20, 20)) == (40, 200, 40)
        assert "2.png" in viewer.caption.get()
        viewer.previous.invoke()
        assert viewer.displayed_index == 0  # Already preloaded: synchronous switch.
        assert "Loading" not in viewer.status.get()
    finally:
        release.set()
        viewer.close()
