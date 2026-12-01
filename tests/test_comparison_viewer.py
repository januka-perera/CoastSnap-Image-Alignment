import os
import threading
import time
from functools import partial

import pytest
from PIL import Image

from coastsnap_align.cli import main
from coastsnap_align.comparison_viewer import TargetComparisonViewer, comparison_photos, load_target
from coastsnap_align.viewer import PhotoCache, decode_photo


def test_target_is_oriented_and_excluded_from_photo_sequence(tmp_path):
    target = tmp_path / "target.jpg"
    exif = Image.Exif()
    exif[274] = 6
    Image.new("RGB", (200, 100), "red").save(target, exif=exif)
    assert load_target(target).size == (100, 200)
    with pytest.raises(ValueError, match="excluding the target"):
        comparison_photos(tmp_path, target)
    aligned = tmp_path / "aligned.png"
    Image.new("RGB", (100, 200), "blue").save(aligned)
    assert comparison_photos(tmp_path, target) == [aligned]


def test_comparison_rejects_wrong_dimensions_instead_of_rescaling_to_look_aligned(tmp_path):
    path = tmp_path / "wrong.png"
    Image.new("RGB", (200, 100), "blue").save(path)
    with pytest.raises(ValueError, match="differ from target"):
        decode_photo(path, (100, 100), expected_size=(100, 200))
    assert decode_photo(path, (100, 100), expected_size=(200, 100)).size == (100, 50)


def test_comparison_cli_is_separate_from_basic_viewer(tmp_path, monkeypatch):
    import coastsnap_align.comparison_viewer as module

    calls = []
    target = tmp_path / "target.png"
    monkeypatch.setattr(module, "launch_comparison", lambda *args, **kw: calls.append((args, kw)))
    assert main(["compare", "--images", str(tmp_path), "--target", str(target)]) == 0
    assert calls == [((tmp_path, target), {"preload": 3, "cache_mb": 128})]


def pump(root, predicate):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        root.update()
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("Timed out waiting for comparison viewer")


@pytest.mark.skipif(
    os.environ.get("COASTSNAP_TEST_GUI") != "1", reason="Needs Tk and a desktop/Xvfb display"
)
def test_space_switches_target_and_aligned_pixels_at_the_same_position(tmp_path, tk_application):
    import tkinter as tk

    target = tmp_path / "target.png"
    photo = tmp_path / "photo.png"
    Image.new("RGB", (160, 120), (200, 50, 50)).save(target)
    Image.new("RGB", (160, 120), (50, 200, 50)).save(photo)
    root = tk.Toplevel(tk_application)
    viewer = TargetComparisonViewer(root, [photo], target)
    try:
        pump(root, lambda: viewer.displayed_index == 0)
        item = viewer._image_item
        position = viewer.canvas.coords(item)
        assert tuple(root.tk.call(str(viewer._photo), "get", 20, 20)) == (50, 200, 50)
        # Space must not activate a focused Next/Previous/button class binding.
        for widget in (viewer.canvas, viewer.next, viewer.previous, viewer.toggle_button):
            widget.event_generate("<KeyPress-space>")
            widget.event_generate("<KeyRelease-space>")
            root.update()
            assert viewer.showing_target
            assert viewer.displayed_index == 0
            assert viewer.canvas.itemcget(item, "image") == str(viewer._target_photo)
            assert tuple(root.tk.call(str(viewer._target_photo), "get", 20, 20)) == (200, 50, 50)
            assert viewer.canvas.coords(item) == position
            viewer.toggle_button.invoke()
            assert not viewer.showing_target
            assert viewer.canvas.itemcget(item, "image") == str(viewer._photo)
        target_photo = viewer._target_photo
        root.update()
        assert viewer._target_photo is target_photo  # Polling does not reread or recreate it.
    finally:
        viewer.close()


@pytest.mark.skipif(
    os.environ.get("COASTSNAP_TEST_GUI") != "1", reason="Needs Tk and a desktop/Xvfb display"
)
def test_target_stays_visible_while_next_aligned_image_loads(tmp_path, tk_application):
    import tkinter as tk

    target, first, second = [tmp_path / name for name in ("target.png", "1.png", "2.png")]
    for path, color in ((target, "red"), (first, "green"), (second, "blue")):
        Image.new("RGB", (160, 120), color).save(path)
    started, release = threading.Event(), threading.Event()

    def decode(path, bounds):
        if path == second:
            started.set()
            assert release.wait(5)
        return decode_photo(path, bounds, expected_size=(160, 120))

    cache = PhotoCache([first, second], decoder=decode)
    root = tk.Toplevel(tk_application)
    viewer = TargetComparisonViewer(root, [first, second], target, cache=cache)
    try:
        pump(root, lambda: viewer.displayed_index == 0)
        assert started.wait(5)
        viewer.toggle_target()
        target_photo = viewer._target_photo
        viewer.next.invoke()
        root.update()
        assert viewer.displayed_index == 0 and viewer.showing_target
        assert viewer.canvas.itemcget(viewer._image_item, "image") == str(target_photo)
        release.set()
        pump(root, lambda: viewer.displayed_index == 1)
        assert not viewer.showing_target
        assert tuple(root.tk.call(str(viewer._photo), "get", 20, 20)) == (0, 0, 255)
        viewer.toggle_target()
        assert viewer._target_photo is target_photo
        assert viewer.canvas.itemcget(viewer._image_item, "image") == str(target_photo)
    finally:
        release.set()
        viewer.close()


def test_wrong_sized_photo_is_reported_by_background_loader(tmp_path):
    photo = tmp_path / "wrong.png"
    Image.new("RGB", (100, 100)).save(photo)
    cache = PhotoCache([photo], decoder=partial(decode_photo, expected_size=(160, 120)))
    try:
        deadline = time.monotonic() + 5
        cache.request(0, (400, 300))
        while cache.get(0, (400, 300)) is None and time.monotonic() < deadline:
            time.sleep(0.01)
        assert "differ from target" in cache.get(0, (400, 300)).error
    finally:
        cache.close()


@pytest.mark.skipif(
    os.environ.get("COASTSNAP_TEST_GUI") != "1", reason="Needs Tk and a desktop/Xvfb display"
)
def test_resize_keeps_target_and_photo_at_the_same_scale_while_loading(tmp_path, tk_application):
    import tkinter as tk

    target, photo = tmp_path / "target.png", tmp_path / "photo.png"
    Image.new("RGB", (1600, 1200), "red").save(target)
    Image.new("RGB", (1600, 1200), "blue").save(photo)
    started, release = threading.Event(), threading.Event()
    first_bounds = []

    def decode(path, bounds):
        if not first_bounds:
            first_bounds.append(bounds)
        elif bounds != first_bounds[0]:
            started.set()
            assert release.wait(5)
        return decode_photo(path, bounds, expected_size=(1600, 1200))

    cache = PhotoCache([photo], decoder=decode)
    root = tk.Toplevel(tk_application)
    viewer = TargetComparisonViewer(root, [photo], target, cache=cache)
    try:
        pump(root, lambda: viewer.displayed_index == 0)
        viewer.toggle_target()
        original_target, original_aligned = viewer._target_photo, viewer._photo
        root.geometry("700x500")
        pump(root, started.is_set)
        assert viewer._target_photo is original_target
        assert viewer._photo is original_aligned
        assert (original_target.width(), original_target.height()) == (
            original_aligned.width(),
            original_aligned.height(),
        )
        release.set()
        pump(root, lambda: viewer._target_photo is not original_target)
        assert viewer.showing_target
        assert (viewer._target_photo.width(), viewer._target_photo.height()) == (
            viewer._photo.width(),
            viewer._photo.height(),
        )
        assert viewer.canvas.itemcget(viewer._image_item, "image") == str(viewer._target_photo)
    finally:
        release.set()
        viewer.close()
