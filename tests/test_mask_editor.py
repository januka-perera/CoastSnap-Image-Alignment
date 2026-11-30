import json
import os
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from coastsnap_align.cli import main, parser
from coastsnap_align.images import polygon_mask, rasterize_polygons, read_mask, read_rgb
from coastsnap_align.mask_editor import MaskDocument, save_document

INCLUDE = [[10, 10], [80, 10], [80, 60], [10, 60]]
EXCLUDE = [[20, 20], [30, 20], [30, 30], [20, 30]]


@pytest.fixture(scope="module")
def tk_application():
    import tkinter as tk

    # Reuse one interpreter, as in the application; test windows are Toplevels.
    application = tk.Tk()
    application.withdraw()
    yield application
    application.destroy()


def test_document_starts_excluded_and_exclusions_override_later_inclusions():
    document = MaskDocument((80, 100))
    assert not document.mask().any()
    assert not document.dirty
    document.add("exclude", EXCLUDE)
    document.add("include", INCLUDE)
    mask = document.mask()
    assert mask[15, 15] == 255
    assert mask[25, 25] == mask[0, 0] == 0
    assert document.dirty
    document.mark_saved()
    assert not document.dirty
    document.clear()
    assert not document.mask().any()
    document.undo()
    np.testing.assert_array_equal(document.mask(), mask)
    assert not document.dirty
    document.remove(0)
    assert document.mask()[25, 25] == 255
    document.undo()
    assert document.mask()[25, 25] == 0


@pytest.mark.parametrize(
    "data", [{"exclude": [EXCLUDE]}, {"include": [INCLUDE], "exclude": [EXCLUDE]}]
)
def test_json_load_preserves_existing_mask_semantics(data):
    document = MaskDocument((80, 100))
    document.load(data)
    np.testing.assert_array_equal(document.mask(), rasterize_polygons((80, 100), data))
    reloaded = MaskDocument((80, 100))
    reloaded.load(document.polygons())
    np.testing.assert_array_equal(reloaded.mask(), document.mask())


def test_invalid_loaded_polygon_does_not_discard_edits():
    document = MaskDocument((80, 100))
    document.add("include", INCLUDE)
    previous = document.polygons()
    with pytest.raises(ValueError):
        document.load({"include": [[[0, 0], [1, 1], [200, 50]]]})
    assert document.polygons() == previous
    with pytest.raises(ValueError, match="non-collinear"):
        document.add("include", [[1, 1], [2, 2], [3, 3]])
    with pytest.raises(ValueError, match="lists"):
        document.load({"include": None})


def test_export_is_full_resolution_binary_and_reusable_in_json_command(tmp_path):
    image = np.full((80, 100, 3), 180, np.uint8)
    target = tmp_path / "target.png"
    Image.fromarray(image).save(target)
    document = MaskDocument(image.shape)
    document.add("include", INCLUDE)
    document.add("exclude", EXCLUDE)
    output = tmp_path / "masks" / "target_mask.png"
    paths = save_document(document, image, target, output)
    assert all(path.exists() for path in paths)
    assert not document.dirty
    with Image.open(output) as mask:
        assert mask.mode == "L" and mask.size == (100, 80)
        assert set(np.unique(np.asarray(mask))) == {0, 255}
    np.testing.assert_array_equal(read_mask(output, image.shape[:2]), document.mask() != 0)
    roundtrip = tmp_path / "roundtrip.png"
    polygon_mask(target, paths[2], roundtrip)
    np.testing.assert_array_equal(read_mask(roundtrip, image.shape[:2]), document.mask() != 0)
    with Image.open(paths[1]) as preview:
        assert np.asarray(preview)[0, 0, 0] == 45


def test_export_rejects_empty_mask_and_output_collisions(tmp_path):
    image = np.zeros((80, 100, 3), np.uint8)
    document = MaskDocument(image.shape)
    target, output = tmp_path / "target.png", tmp_path / "mask.png"
    with pytest.raises(ValueError, match="empty"):
        save_document(document, image, target, output)
    assert not output.exists()
    document.include_whole_image()
    with pytest.raises(ValueError, match="overwrite"):
        save_document(document, image, target, target)
    # The preview must not overwrite the target either.
    with pytest.raises(ValueError, match="overwrite"):
        save_document(document, image, tmp_path / "mask_preview.png", output)


def test_interactive_cli_dispatch_and_existing_json_command(tmp_path, monkeypatch):
    import coastsnap_align.mask_editor as editor

    target, output = tmp_path / "target.png", tmp_path / "mask.png"
    calls = []
    monkeypatch.setattr(editor, "launch_mask_editor", lambda *args: calls.append(args))
    assert main(["mask", "--interactive", "--target", str(target), "--output", str(output)]) == 0
    assert calls == [(target, output)]
    with pytest.raises(SystemExit):
        parser().parse_args(["mask", "--target", str(target), "--output", str(output)])
    Image.fromarray(np.zeros((80, 100, 3), np.uint8)).save(target)
    polygons = tmp_path / "regions.json"
    polygons.write_text(json.dumps({"include": [INCLUDE]}), encoding="utf-8")
    assert (
        main(
            ["mask", "--target", str(target), "--polygons", str(polygons), "--output", str(output)]
        )
        == 0
    )
    assert read_mask(output, (80, 100))[15, 15]


def test_masks_follow_exif_oriented_target_dimensions(tmp_path):
    target = tmp_path / "rotated.jpg"
    image = Image.new("RGB", (100, 80), "white")
    exif = Image.Exif()
    exif[274] = 6  # Rotate 90 degrees clockwise on display.
    image.save(target, exif=exif)
    oriented = read_rgb(target)
    assert oriented.shape[:2] == (100, 80)
    document = MaskDocument(oriented.shape)
    document.include_whole_image()
    output = tmp_path / "mask.png"
    save_document(document, oriented, target, output)
    assert read_mask(output, oriented.shape[:2]).all()


@pytest.mark.skipif(
    os.environ.get("COASTSNAP_TEST_GUI") != "1", reason="Needs Tk and a desktop/Xvfb display"
)
@pytest.mark.parametrize("delayed_layout", [False, True])
@pytest.mark.parametrize("suffix", [".png", ".jpg"])
def test_editor_shows_target_on_first_open_without_manual_fit(
    tmp_path, delayed_layout, suffix, tk_application
):
    import tkinter as tk

    from coastsnap_align.mask_editor import MaskEditor

    target = tmp_path / ("target" + suffix)
    Image.new("RGB", (1600, 1200), (180, 120, 60)).save(target)
    root = tk.Toplevel(tk_application)
    try:
        if delayed_layout:
            root.withdraw()
        editor = MaskEditor(root, target, tmp_path / "mask.png")
        root.update()
        if delayed_layout:
            root.deiconify()
            root.update()
        width, height = editor.canvas.winfo_width(), editor.canvas.winfo_height()
        # Launch normally, without the explicit fit() that older GUI tests used.
        assert max(1600 * editor.zoom / width, 1200 * editor.zoom / height) > 0.9
        center = np.array([width, height]) / 2
        np.testing.assert_allclose(editor.image_point(*center), [799.5, 599.5], atol=1)
        # Check the pixels actually sent to Tk, not just the widget's dimensions.
        pixel = root.tk.call(str(editor._photo), "get", width // 2, height // 2)
        assert tuple(pixel) == tuple(editor.image[600, 800])
        assert not editor.document.mask().any()
        editor.view.set("Image")
        editor.refresh()
        root.update()
        pixel = root.tk.call(str(editor._photo), "get", width // 2, height // 2)
        assert tuple(pixel) == tuple(editor.image[600, 800])
        # Resizing after startup must not discard a user's zoom/pan.
        editor.zoom_at(1.5)
        zoom = editor.zoom
        root.geometry("1100x720")
        root.update()
        assert editor.zoom == zoom
    finally:
        root.destroy()


@pytest.mark.skipif(
    os.environ.get("COASTSNAP_TEST_GUI") != "1", reason="Needs Tk and a desktop/Xvfb display"
)
def test_tk_click_zoom_pan_undo_and_save_roundtrip(tmp_path, monkeypatch, tk_application):
    import tkinter as tk

    from coastsnap_align.mask_editor import MaskEditor

    target, output = tmp_path / "target.png", tmp_path / "mask.png"
    Image.fromarray(np.full((80, 100, 3), 180, np.uint8)).save(target)
    root = tk.Toplevel(tk_application)
    try:
        editor = MaskEditor(root, target, output)
        root.update()
        editor.fit()
        root.update()
        assert editor.canvas.winfo_width() > 100
        for x, y in INCLUDE:
            display = (np.array([x, y]) + 0.5) * editor.zoom + editor.offset
            editor.canvas.event_generate("<Button-1>", x=round(display[0]), y=round(display[1]))
            editor.canvas.event_generate(
                "<ButtonRelease-1>", x=round(display[0]), y=round(display[1])
            )
            root.update()
        editor.canvas.event_generate("<Button-3>", x=round(display[0]), y=round(display[1]))
        root.update()
        assert editor.document.mask()[15, 15] == 255
        anchor = np.array([220, 150])
        point_before = (anchor - editor.offset) / editor.zoom
        editor.zoom_at(2, anchor)
        np.testing.assert_allclose((anchor - editor.offset) / editor.zoom, point_before)
        # Panning must not add a vertex or change stored polygon coordinates.
        before = editor.document.polygons()
        editor.click(SimpleNamespace(x=220, y=150, state=1))
        editor.pan_motion(SimpleNamespace(x=240, y=180))
        editor.end_pan(None)
        assert editor.document.polygons() == before and not editor.draft
        editor.kind.set("exclude")
        for x, y in EXCLUDE:
            display = (np.array([x, y]) + 0.5) * editor.zoom + editor.offset
            editor.click(SimpleNamespace(x=display[0], y=display[1], state=0))
        editor.finish_polygon()
        assert editor.document.mask()[25, 25] == 0
        assert editor.save()
        assert not read_mask(output, (80, 100))[25, 25]
        # Existing editable JSON can be re-opened without typing coordinates.
        editor.document.clear()
        monkeypatch.setattr(editor.messages, "askyesno", lambda *a, **kw: True)
        monkeypatch.setattr(
            editor.dialogs, "askopenfilename", lambda **kw: str(tmp_path / "mask_polygons.json")
        )
        editor.load()
        np.testing.assert_array_equal(editor.document.mask() != 0, read_mask(output, (80, 100)))
        # Cancelling a draft and undoing edits leaves the target unchanged.
        editor.draft = [[4, 4], [5, 5]]
        editor.cancel_polygon()
        assert not editor.draft
        editor.undo()
        editor.view.set("Mask")
        editor.refresh()
        root.update()
        assert editor._photo.width() == editor.canvas.winfo_width()
        assert read_rgb(target).shape == (80, 100, 3)
    finally:
        root.destroy()
