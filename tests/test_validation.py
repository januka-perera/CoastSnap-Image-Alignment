import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from coastsnap_align.backends.base import Matches
from coastsnap_align.cli import config_from_args, parser
from coastsnap_align.config import GraphConfig, RunConfig
from coastsnap_align.geometry import project
from coastsnap_align.graph_pipeline import run_graph
from coastsnap_align.pipeline import run
from coastsnap_align.validation import IndependentValidation, Observations


@pytest.fixture
def textured():
    rng = np.random.default_rng(9)
    image = cv2.GaussianBlur(rng.integers(40, 220, (360, 480, 3), dtype=np.uint8), (3, 3), 0)
    for i in range(100):
        center = tuple(rng.integers([25, 25], [455, 335]).tolist())
        color = tuple(rng.integers(0, 255, 3).tolist())
        cv2.circle(image, center, int(rng.integers(3, 12)), color, -1)
        if i % 5 == 0:
            cv2.putText(image, str(i), center, cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    mask = np.zeros(image.shape[:2], bool)
    mask[20:-20, 20:-20] = True
    matrix = np.array([[1, 0, -17], [0, 1, -11], [0, 0, 1.0]])
    source = cv2.warpPerspective(image, np.linalg.inv(matrix), (480, 360))
    return image, mask, source, matrix


def settings(**overrides):
    values = dict(
        target="t",
        images="i",
        mask="m",
        output="o",
        device="cpu",
        validation_max_points=80,
        validation_exclusion_radius=4,
    )
    return RunConfig(**{**values, **overrides})


def test_real_sift_validation_detects_bad_transform_without_clipping(textured, tmp_path):
    target, mask, source, truth = textured
    validator = IndependentValidation(target, mask, settings())
    observation = validator.observations("source", source)
    assert len(observation.source) >= 30
    good = validator.assess("source", source, truth, tmp_path)
    assert good["validation_status"] == "passed", good
    assert good["validation_error_p95_px"] < 1
    bad = truth.copy()
    bad[0, 2] += 20
    flagged = validator.assess("source", source, bad, tmp_path)
    assert flagged["review_required"] and flagged["validation_status"] == "review"
    assert flagged["validation_error_median_px"] > 19
    assert flagged["validation_matches"] == good["validation_matches"]
    with np.load(tmp_path / "validation_matches.npz") as data:
        assert len(data["source"]) == good["validation_matches"]
        assert np.min(data["error_px"]) > 18  # No RANSAC or residual-based censoring.


def test_reserved_points_excluded_at_both_endpoints_and_source_cache_shared(textured):
    target, mask, source, _ = textured
    validator = IndependentValidation(target, mask, settings())
    observation = validator.observations("source", source)
    assert not validator.eligible("source", observation.source).any()
    assert not validator.eligible(None, observation.target, anchor=True).any()
    allowed = validator.training_mask(None, mask, np.ones(2), anchor=True)
    points = np.rint(observation.target).astype(int)
    assert not allowed[points[:, 1], points[:, 0]].any()
    assert np.count_nonzero(allowed) < np.count_nonzero(mask)
    # Accessing these observations again must not reload/rematch or depend on a method's fit.
    assert validator.observations("source", lambda: pytest.fail("cache missed")) is observation


def test_validation_original_pixels_with_differing_resolutions(textured, tmp_path):
    target, mask, _, _ = textured
    truth = np.array([[0.5, 0, -8], [0, 0.5, -6], [0, 0, 1.0]])
    source = cv2.warpPerspective(target, np.linalg.inv(truth), (960, 720))
    validator = IndependentValidation(target, mask, settings(validation_max_image_size=480))
    row = validator.assess("large", source, truth, tmp_path)
    assert row["validation_status"] == "passed", row
    assert row["validation_error_p95_px"] < 1.5


def test_low_texture_validation_is_unknown_not_a_pass(tmp_path):
    image = np.full((100, 150, 3), 120, np.uint8)
    mask = np.ones(image.shape[:2], bool)
    validator = IndependentValidation(image, mask, settings())
    row = validator.assess("blank", image, np.eye(3), tmp_path)
    assert row["validation_status"] == "insufficient" and row["review_required"]
    assert row["validation_error_median_px"] is None
    assert row["validation_error_p95_px"] is None
    assert validator.training_mask(None, mask, np.ones(2), anchor=True).all()
    json.dumps(row, allow_nan=False)


def test_good_errors_with_clustered_validation_still_require_review(textured, tmp_path):
    target, mask, _, _ = textured
    validator = IndependentValidation(target, mask, settings())
    points = np.array([[60 + i, 60 + i % 3] for i in range(15)], float)
    validator.cache["clustered"] = Observations(points, points)
    row = validator.assess("clustered", target, np.eye(3), tmp_path)
    assert row["validation_error_median_px"] == 0
    assert row["validation_status"] == "insufficient" and row["review_required"]


def test_validation_exception_and_nonfinite_projection_are_not_passes(
    textured, tmp_path, monkeypatch
):
    target, mask, source, _ = textured
    validator = IndependentValidation(target, mask, settings())
    monkeypatch.setattr(
        validator, "_features", lambda *args: (_ for _ in ()).throw(RuntimeError("test failure"))
    )
    error = validator.assess("error", source, np.eye(3), tmp_path)
    assert error["validation_status"] == "error" and error["review_required"]
    assert "test failure" in error["review_reason"]
    points = np.array([[x, y] for x in (40, 150, 300) for y in (40, 120, 200, 300)], float)
    validator.cache["nonfinite"] = Observations(points, points)
    invalid = validator.assess("nonfinite", source, np.zeros((3, 3)), tmp_path)
    assert invalid["review_required"] and invalid["validation_error_median_px"] is None
    json.dumps(invalid, allow_nan=False)


class OffsetBackend:
    """Internally exact but wrong source->anchor match geometry."""

    def __init__(self, method, config):
        self.offset = 0 if method == "good" else 20

    def prepare_target(self, image, mask):
        self.mask = mask

    def synchronize(self):
        pass

    def match(self, image):
        dst = np.array([[x, y] for x in range(50, 420, 15) for y in range(50, 300, 15)], float)
        pixels = np.rint(dst).astype(int)
        dst = dst[self.mask[pixels[:, 1], pixels[:, 0]]]
        src = dst + [17 - self.offset, 11]
        return Matches(src, dst, np.ones(len(src)), len(src), len(dst))


@pytest.mark.parametrize("workflow", ["single", "graph"])
def test_review_flags_do_not_refit_or_discard_and_holdout_is_real(textured, tmp_path, workflow):
    target, mask, source, _ = textured
    inputs = tmp_path / "images"
    inputs.mkdir()
    Image.fromarray(target).save(tmp_path / "target.png")
    Image.fromarray(mask.astype(np.uint8) * 255).save(tmp_path / "mask.png")
    Image.fromarray(source).save(inputs / "source.png")
    config_class = GraphConfig if workflow == "graph" else RunConfig
    config = config_class(
        target=str(tmp_path / "target.png"),
        mask=str(tmp_path / "mask.png"),
        images=str(inputs),
        output=str(tmp_path / "out"),
        methods=("good", "bad"),
        device="cpu",
        warmup=False,
        save_diagnostics=False,
        validation_max_points=80,
        validation_exclusion_radius=4,
    )
    summary = (run_graph if workflow == "graph" else run)(config, OffsetBackend)
    root = Path(config.output)
    rows = [json.loads(line) for line in (root / "results.jsonl").read_text().splitlines()]
    good, bad = rows
    assert good["validation_status"] == "passed", good
    assert bad["validation_status"] == "review", bad
    assert good["status"] == bad["status"] == "accepted"  # Fit QC is separate from review.
    assert good["validation_matches"] == bad["validation_matches"]
    assert summary["bad"]["review_required"] == 1
    assert summary["good"]["validation_passed"] == 1
    assert (root / bad["review_image"]).exists()
    assert not (root / "review_good").exists()
    assert (root / "plots" / "validation.png").exists()
    assert (root / "registration_mask.png").exists()
    review = list(csv.DictReader((root / "review.csv").open(encoding="utf-8")))
    assert len(review) == 1 and review[0]["method"] == "bad"
    # Validate the observation exclusion using the actual stored fitting correspondences.
    from scipy.spatial import cKDTree

    for row in rows:
        folder = root / row["artifacts"]
        with (
            np.load(folder / "matches.npz") as fit,
            np.load(folder / "validation_matches.npz") as check,
        ):
            assert (
                np.min(cKDTree(check["source"]).query(fit["source"])[0])
                > config.validation_exclusion_radius
            )
            # For the one-edge graph, saved reference points are anchor observations.
            assert (
                np.min(cKDTree(check["target"]).query(fit["target"])[0])
                > config.validation_exclusion_radius
            )


@pytest.mark.parametrize(
    "overrides",
    [
        {"validation_max_median_error": 0},
        {"validation_max_p95_error": float("nan")},
        {"validation_max_p95_error": 2},
        {"validation_min_matches": 3},
        {"validation_ratio": 1},
        {"validation_exclusion_radius": True},
        {"validation": "yes"},
    ],
)
def test_validation_configuration_rejects_invalid_values(overrides):
    with pytest.raises(ValueError):
        settings(**overrides).validate()


def test_validation_cli_and_json_precedence(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {
                "target": "t",
                "images": "i",
                "mask": "m",
                "output": "o",
                "validation_max_median_error": 4,
                "validation_max_p95_error": 10,
            }
        )
    )
    args = parser().parse_args(["graph", "--config", str(path), "--validation-max-p95-error", "12"])
    cfg = config_from_args(args, GraphConfig)
    assert cfg.validation_max_median_error == 4 and cfg.validation_max_p95_error == 12
    args = parser().parse_args(["run", "--config", str(path), "--no-validation"])
    assert not config_from_args(args).validation


def test_graph_reserves_observations_across_indirect_links_and_all_rounds(textured, tmp_path):
    from scipy.spatial import cKDTree

    target, mask, _, _ = textured
    transforms = {
        0: np.eye(3),
        1: np.array([[1, 0, -17], [0, 1, -11], [0, 0, 1.0]]),
        2: np.array([[1, 0, 9], [0, 1, -6], [0, 0, 1.0]]),
    }
    inputs = tmp_path / "images"
    inputs.mkdir()
    for node, matrix in transforms.items():
        image = cv2.warpPerspective(target, np.linalg.inv(matrix), (480, 360))
        image[0, 0, 0] = node
        Image.fromarray(image).save(
            tmp_path / "target.png" if node == 0 else inputs / f"{node}.png"
        )
    Image.fromarray(mask.astype(np.uint8) * 255).save(tmp_path / "mask.png")

    class IndirectBackend:
        def __init__(self, *args):
            pass

        def synchronize(self):
            pass

        def prepare_target(self, image, stable):
            self.target, self.mask = int(image[0, 0, 0]), stable

        def match(self, image):
            source = int(image[0, 0, 0])
            if {source, self.target} == {0, 2}:
                return Matches(np.empty((0, 2)), np.empty((0, 2)), np.empty(0), 0, 0)
            common = np.array(
                [[x, y] for x in range(60, 400, 12) for y in range(60, 300, 12)], float
            )
            src = project(common, np.linalg.inv(transforms[source]))
            dst = project(common, np.linalg.inv(transforms[self.target]))
            pixels = np.rint(dst).astype(int)
            keep = self.mask[pixels[:, 1], pixels[:, 0]]
            return Matches(src[keep], dst[keep], np.ones(keep.sum()), len(src), len(dst))

    config = GraphConfig(
        target=str(tmp_path / "target.png"),
        mask=str(tmp_path / "mask.png"),
        images=str(inputs),
        output=str(tmp_path / "out"),
        device="cpu",
        methods=("test",),
        warmup=False,
        save_diagnostics=False,
        validation_max_points=80,
        validation_exclusion_radius=4,
    )
    summary = run_graph(config, IndirectBackend)
    assert summary["test"]["validation_passed"] == 2
    root = Path(config.output)
    graph = json.loads((root / "test" / "graph.json").read_text())
    rows = [json.loads(line) for line in (root / "results.jsonl").read_text().splitlines()]
    assert not rows[1]["direct_anchor_edge"]
    trees = {}
    with np.load(root / "validation_target.npz") as data:
        trees[0] = cKDTree(data["target"])
    for row in rows:
        with np.load(root / row["artifacts"] / "validation_matches.npz") as data:
            trees[row["node_id"]] = cKDTree(data["source"])
    for edge in graph["edges"]:
        if edge["status"] != "accepted":
            continue
        with np.load(root / "test" / edge["correspondences"]) as points:
            assert np.min(trees[edge["source_id"]].query(points["source"])[0]) > 4
            assert np.min(trees[edge["target_id"]].query(points["target"])[0]) > 4
