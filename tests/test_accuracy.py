import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from coastsnap_align.backends.selection import select_target_keypoints
from coastsnap_align.cli import config_from_args, parser
from coastsnap_align.config import RunConfig


def configuration(**kwargs):
    return RunConfig(target="target", images="images", mask="mask", output="output", **kwargs)


def test_presets_and_explicit_overrides_are_reproducible():
    standard = configuration()
    assert (standard.max_image_size, standard.max_keypoints, standard.flex_descriptor_size) == (
        1600,
        4096,
        512,
    )
    assert not standard.flex_refine and standard.target_grid_size == 0
    accurate = configuration(accuracy_mode="accurate")
    assert (accurate.max_image_size, accurate.max_keypoints, accurate.flex_descriptor_size) == (
        2400,
        8192,
        768,
    )
    assert accurate.flex_refine and accurate.flex_refine_size == 768
    assert accurate.lightglue_depth_confidence == accurate.lightglue_width_confidence == -1
    assert accurate.target_grid_size == 8 and accurate.target_keypoint_multiplier == 4
    override = configuration(accuracy_mode="accurate", max_keypoints=1024, flex_refine=False)
    assert override.max_keypoints == 1024 and not override.flex_refine
    assert RunConfig.from_dict(override.to_dict()).to_dict() == override.to_dict()


def test_cli_overrides_json_and_json_overrides_preset(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text(
        json.dumps(
            {
                "target": "target",
                "images": "images",
                "mask": "mask",
                "output": "output",
                "max_image_size": 1600,
                "max_keypoints": 4096,
            }
        )
    )
    args = parser().parse_args(
        [
            "run",
            "--config",
            str(path),
            "--accuracy-mode",
            "accurate",
            "--max-keypoints",
            "1024",
            "--no-flex-refine",
            "--target-grid-size",
            "0",
        ]
    )
    config = config_from_args(args)
    assert config.accuracy_mode == "accurate"
    assert config.max_image_size == 1600
    assert config.max_keypoints == 1024
    assert config.flex_descriptor_size == 768
    assert not config.flex_refine and config.target_grid_size == 0


@pytest.mark.parametrize(
    "values",
    [
        {"accuracy_mode": "maximum"},
        {"flex_refine": "yes"},
        {"flex_refine_size": 513},
        {"target_keypoint_multiplier": 0},
        {"target_grid_size": -1},
        {"target_grid_size": 1.5},
        {"lightglue_depth_confidence": -0.5},
        {"lightglue_width_confidence": float("nan")},
    ],
)
def test_invalid_accuracy_settings(values):
    with pytest.raises(ValueError):
        configuration(**values).validate()


def test_spatial_selection_does_not_spend_budget_on_one_textured_region():
    dense = np.column_stack([np.linspace(1, 20, 100), np.linspace(1, 20, 100)])
    points = np.vstack([dense, [[75, 25], [25, 75], [75, 75]]])
    scores = np.linspace(1, 0.1, len(points))
    selected = select_target_keypoints(points, scores, np.ones((100, 100), bool), 4, 2)
    assert set(selected) == {0, 100, 101, 102}
    assert len(np.unique(selected)) == 4


def test_mask_is_applied_before_selection_and_invalid_points_never_get_selected():
    points = np.array([[1, 1], [80, 80], [81, 80], [82, 80], [83, 80], [np.nan, 1], [-1, 0]])
    scores = np.array([1, 0.5, 0.4, 0.3, np.nan, 1, 1])
    mask = np.zeros((100, 100), bool)
    mask[50:, 50:] = True
    selected = select_target_keypoints(points, scores, mask, 2)
    assert selected.tolist() == [1, 2]
    assert select_target_keypoints(points, scores, np.zeros_like(mask), 2).size == 0


@pytest.mark.parametrize("method", ["lightglue", "flexglue"])
def test_adapter_applies_settings_and_filters_all_target_feature_fields(monkeypatch, method):
    torch = pytest.importorskip("torch")
    from coastsnap_align.backends.glue import GlueBackend

    class Detector:
        def __init__(self, **kwargs):
            self.options = kwargs

        def eval(self):
            return self

        def to(self, device):
            return self

        def extract(self, image, **kwargs):
            count = min(6, self.options["max_num_keypoints"])
            points = torch.tensor(
                [[1, 1], [5, 1], [1, 5], [5, 5], [3, 3], [7, 7]], dtype=torch.float32
            )[:count]
            if self.options["origin"] == "corner":
                points += 0.5
            return {
                "keypoints": points[None],
                "descriptors": torch.arange(count, dtype=torch.float32)[None, :, None].repeat(
                    1, 1, 4
                ),
                "keypoint_scores": torch.linspace(1, 0.5, 6)[None, :count],
                "image_size": torch.tensor([[8.0, 8.0]]),
            }

    class Matcher:
        def __init__(self, **kwargs):
            self.options = kwargs

        def eval(self):
            return self

        def to(self, device):
            return self

        def predict(self, first, second):
            count = min(first["keypoints"].shape[1], second["keypoints"].shape[1])
            indices = torch.arange(count)
            return {
                "matches": [torch.stack([indices, indices], -1)],
                "scores": [torch.ones(count)],
                "keypoints0": first["keypoints"],
                "keypoints1": second["keypoints"],
                "covisibility_score": torch.tensor([0.9]),
            }

        def __call__(self, data):
            return self.predict(data["image0"], data["image1"])

        def match(self, first, second, **kwargs):
            assert first["image"].shape == second["image"].shape == (1, 3, 8, 8)
            return self.predict(first, second)

    monkeypatch.setitem(
        sys.modules, "lightglue", SimpleNamespace(SuperPoint=Detector, LightGlue=Matcher)
    )
    monkeypatch.setitem(sys.modules, "flexglue", SimpleNamespace(FlexGlue=Matcher))
    monkeypatch.setitem(
        sys.modules, "flexglue.utils", SimpleNamespace(pack_matches=lambda data: data)
    )
    config = configuration(accuracy_mode="accurate", max_keypoints=2, device="cpu")
    backend = GlueBackend(method, config)
    if method == "lightglue":
        assert (
            backend.matcher.options["depth_confidence"]
            == backend.matcher.options["width_confidence"]
            == -1
        )
    else:
        assert backend.matcher.options["refine"] is True
        assert (
            backend.matcher.options["refine_resize"]
            == backend.matcher.options["describe_resize"]
            == 768
        )
    image = np.zeros((8, 8, 3), np.uint8)
    mask = np.zeros((8, 8), bool)
    mask[:, :4] = True
    backend.prepare_target(image, mask)
    assert backend.target_count == 2
    np.testing.assert_array_equal(backend.target_features["descriptors"][0, :, 0].numpy(), [0, 2])
    assert backend.target_features["image_size"].shape == (1, 2)
    matches = backend.match(image)
    matches.validate()
    assert matches.metadata["target_detected_keypoints"] == 6
    assert matches.metadata["target_mask_eligible_keypoints"] == 3
    assert matches.metadata["target_selected_keypoints"] == 2
    np.testing.assert_array_equal(matches.target, [[1, 1], [1, 5]])
