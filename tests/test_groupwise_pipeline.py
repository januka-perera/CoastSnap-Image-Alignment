import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from coastsnap_align.backends.base import Matches
from coastsnap_align.cli import config_from_args, main, parser
from coastsnap_align.config import GroupwiseConfig
from coastsnap_align.geometry import project
from coastsnap_align.groupwise_pipeline import run_groupwise


def truth(node):
    return np.array(
        [
            [0.5 if node == 2 else 1, 0, 4 * node],
            [0, 0.5 if node == 2 else 1, 2 * node],
            [0, 0, 1.0],
        ]
    )


class EnsembleBackend:
    masks = []

    def __init__(self, *args):
        pass

    def synchronize(self):
        pass

    def prepare_target(self, image, mask):
        self.target, self.mask = int(image[0, 0, 0]), mask
        self.masks.append(mask.copy())

    def match(self, image):
        source, target = int(image[0, 0, 0]), self.target
        if 3 in (source, target) or {source, target} == {0, 2}:
            return Matches(np.empty((0, 2)), np.empty((0, 2)), np.empty(0), 0, 0)
        common = np.array([[x, y] for x in range(20, 85, 8) for y in range(20, 65, 8)], float)

        def working(node):
            original = project(common, np.linalg.inv(truth(node)))
            return (original + 0.5) / (2 if node == 2 else 1) - 0.5

        src, dst = working(source), working(target)
        pixels = np.rint(dst).astype(int)
        keep = self.mask[pixels[:, 1], pixels[:, 0]]
        return Matches(src[keep], dst[keep], np.ones(keep.sum()), len(src), len(dst))


@pytest.fixture
def group_dataset(tmp_path, monkeypatch):
    # Synthetic backend tests do not depend on optional neural-library loading.
    from coastsnap_align import groupwise_pipeline

    monkeypatch.setattr(groupwise_pipeline, "environment", lambda: {"test_backend": True})
    images = tmp_path / "images"
    images.mkdir()
    for node in range(4):
        shape = (160, 200) if node == 2 else (80, 100)
        image = np.random.default_rng(node).integers(0, 255, (*shape, 3), dtype=np.uint8)
        image[:, :, 0] = node
        Image.fromarray(image).save(
            tmp_path / "annotation.png" if node == 0 else images / f"{node}.png"
        )
    (images / "broken.jpg").write_text("corrupt")
    mask = np.zeros((80, 100), np.uint8)
    mask[15:70, 15:90] = 255
    Image.fromarray(mask).save(tmp_path / "mask.png")
    return GroupwiseConfig(
        mask_reference=str(tmp_path / "annotation.png"),
        images=str(images),
        mask=str(tmp_path / "mask.png"),
        output=str(tmp_path / "out"),
        methods=("lightglue", "flexglue"),
        max_image_size=100,
        device="cpu",
        warmup=False,
        validation=False,
        save_diagnostics=False,
        group_cache_images=1,
    )


def test_groupwise_both_methods_one_mask_indirect_paths_and_all_outputs(group_dataset):
    EnsembleBackend.masks = []
    summary = run_groupwise(group_dataset, EnsembleBackend)
    root = Path(group_dataset.output)
    rows = [json.loads(line) for line in (root / "results.jsonl").read_text().splitlines()]
    assert len(rows) == 10
    checks = np.array([[25, 25], [75, 60], [40, 35]], float)
    for method in group_dataset.methods:
        assert summary[method]["accepted"] == 3, summary[method]
        assert summary[method]["rejected"] == summary[method]["error"] == 1
        own = [r for r in rows if r["method"] == method]
        reference = np.array(own[0]["source_to_consensus"])
        assert not np.allclose(reference, np.eye(3))
        for row in own[:3]:
            assert row["status"] == "accepted" and row["consensus_refinement_used"]
            matrix = np.linalg.inv(reference) @ np.array(row["source_to_consensus"])
            np.testing.assert_allclose(
                project(checks, matrix), project(checks, truth(row["node_id"])), atol=1e-4
            )
            assert (root / row["aligned_image"]).exists()
            assert (root / row["artifacts"] / "propagated_mask.png").exists()
            with Image.open(root / row["aligned_image"]) as image:
                assert image.size == (100, 80)
        group = json.loads((root / method / "group.json").read_text())
        assert group["fixed_image"] is None
        assert [s["phase"] for s in group["stages"]] == ["coarse", "masked_1", "masked_2"]
        assert all(s["refinement"]["used"] for s in group["stages"])
        assert (root / method / "training_tracks.npz").exists()
        assert (root / method / "consensus_preview.png").exists()
        assert (root / method / "mask_reference_aligned.png").exists()
        assert len(list((root / f"aligned_{method}").glob("*.png"))) == 3
    assert any(mask.all() for mask in EnsembleBackend.masks)  # Unmasked bootstrap.
    assert any(not mask.all() for mask in EnsembleBackend.masks)  # Automatic mask transfer.
    assert (root / "plots" / "groupwise.png").exists()
    with pytest.raises(ValueError, match="new or empty"):
        run_groupwise(group_dataset, EnsembleBackend)


def test_groupwise_failure_reports_every_image(group_dataset):
    def unavailable(*args):
        raise RuntimeError("model unavailable")

    summary = run_groupwise(group_dataset, unavailable)
    assert all(s["error"] == s["attempted"] == 5 for s in summary.values())


def test_holdout_observations_are_excluded_from_coarse_and_masked_fits(group_dataset, monkeypatch):
    from dataclasses import replace

    from scipy.spatial import cKDTree

    from coastsnap_align import groupwise_pipeline
    from coastsnap_align.groupwise_geometry import Track
    from coastsnap_align.groupwise_validation import GroupValidation

    cfg = group_dataset
    cfg.validation = True
    cfg.validation_exclusion_radius = 3
    common = np.array([[x, y] for x in (20, 44, 68, 84) for y in (20, 44, 60)], float)
    observations = {i: project(common, np.linalg.inv(truth(i))) for i in range(3)}

    def reserve(paths, shapes, pairs, seed_mask, config):
        validator = GroupValidation([], shapes, [], seed_mask, replace(config, validation=False))
        validator.config = config
        validator.tracks = [
            Track({i: observations[i][k] for i in range(3)}) for k in range(len(common))
        ]
        validator.trees = {i: cKDTree(points) for i, points in observations.items()}
        return validator

    monkeypatch.setattr(groupwise_pipeline, "GroupValidation", reserve)
    summary = run_groupwise(cfg, EnsembleBackend)
    root = Path(cfg.output)
    for method in cfg.methods:
        assert summary[method]["validation_passed"] == 3, summary[method]
        group = json.loads((root / method / "group.json").read_text())
        for edge in group["edges"]:
            if "correspondences" not in edge:
                continue
            with np.load(root / method / edge["correspondences"]) as data:
                for key, node in (("source", edge["source_id"]), ("target", edge["target_id"])):
                    assert (
                        cKDTree(observations[node]).query(data[key])[0].min()
                        > cfg.validation_exclusion_radius
                    )
    assert (root / "plots" / "validation.png").exists()


def test_groupwise_no_save_aligned_and_nonconvergence_review(group_dataset):
    group_dataset.save_aligned = False
    group_dataset.methods = ("test",)
    group_dataset.group_max_nfev = 1
    summary = run_groupwise(group_dataset, EnsembleBackend)
    assert summary["test"]["accepted"] == 3
    root = Path(group_dataset.output)
    assert not (root / "aligned_test").exists()
    # A solver may converge immediately on exact synthetic constraints, so the
    # dedicated noisy geometry test verifies the explicit fallback condition.


def test_groupwise_cli_config_paths_and_separation(tmp_path, monkeypatch):
    path = tmp_path / "group.json"
    path.write_text(
        json.dumps(
            dict(
                mask_reference="photo.jpg",
                mask="mask.png",
                images="photos",
                output="out",
                group_rounds=1,
            )
        )
    )
    args = parser().parse_args(["groupwise", "--config", str(path), "--group-rounds", "3"])
    cfg = config_from_args(args, GroupwiseConfig)
    assert cfg.group_rounds == 3 and cfg.mask_reference == str((tmp_path / "photo.jpg").resolve())
    assert "target" not in cfg.to_dict()
    from coastsnap_align import groupwise_pipeline

    seen = []
    monkeypatch.setattr(
        groupwise_pipeline,
        "run_groupwise",
        lambda config: seen.append(config) or {"test": {"accepted": 1}},
    )
    assert main(["groupwise", "--config", str(path)]) == 0
    assert isinstance(seen[0], GroupwiseConfig)
    for mode in ("run", "graph"):
        with pytest.raises(SystemExit):
            parser().parse_args([mode, "--group-rounds", "2"])


@pytest.mark.parametrize(
    "settings",
    [
        {"model": "affine"},
        {"group_rounds": 0},
        {"group_min_track_views": 1},
        {"group_track_radius": float("nan")},
    ],
)
def test_groupwise_config_rejects_invalid_values(settings):
    with pytest.raises(ValueError):
        GroupwiseConfig(mask_reference="p", mask="m", images="i", output="o", **settings).validate()
