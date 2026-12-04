from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from coastsnap_align.config import GroupwiseConfig
from coastsnap_align.geometry import project
from coastsnap_align.groupwise_geometry import Track, group_pairs
from coastsnap_align.groupwise_validation import GroupValidation


def test_sift_tracks_are_reserved_without_geometry_and_predict_leave_one_out(tmp_path, monkeypatch):
    rng = np.random.default_rng(22)
    image = cv2.GaussianBlur(rng.integers(40, 220, (240, 320, 3), dtype=np.uint8), (3, 3), 0)
    for i in range(70):
        center = tuple(rng.integers([25, 25], [295, 215]).tolist())
        cv2.circle(
            image, center, int(rng.integers(3, 10)), tuple(rng.integers(0, 255, 3).tolist()), -1
        )
    paths, shapes, poses = [], {}, {}
    for node in range(4):
        poses[node] = np.array([[1, 0, -node * 5], [0, 1, -node * 3], [0, 0, 1.0]])
        source = cv2.warpPerspective(image, np.linalg.inv(poses[node]), (320, 240))
        path = tmp_path / f"{node}.png"
        Image.fromarray(source).save(path)
        paths.append(path)
        shapes[node] = (240, 320)
    mask = np.zeros((240, 320), bool)
    mask[20:-20, 20:-20] = True
    cfg = GroupwiseConfig(validation_max_points=60, validation_exclusion_radius=3)
    # Descriptor-only validation must never estimate a homography or clip by fit residuals.
    monkeypatch.setattr(
        cv2,
        "findHomography",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("geometry in validation")),
    )
    validator = GroupValidation(paths, shapes, group_pairs(4, 2, 3), mask, cfg)
    assert not validator.error, validator.error
    assert len(validator.tracks) >= 20
    stable = validator.stable_tracks(poses)
    assert len(stable) >= 20
    for node in range(4):
        row = validator.assess(node, poses, stable, mask, 400, tmp_path)
        assert row["validation_status"] == "passed", row
        assert row["validation_error_p95_px"] < 1.5
        assert not validator.eligible(node, validator.trees[node].data).any()
        assert not validator.training_mask(node, mask, np.ones(2)).all()
    bad = {node: matrix.copy() for node, matrix in poses.items()}
    bad[1][0, 2] += 20
    row = validator.assess(1, bad, stable, mask, 400, tmp_path)
    assert row["review_required"] and row["validation_error_median_px"] > 19
    assert row["validation_matches"] >= 20


def test_validation_tracks_need_not_include_annotation_photograph(tmp_path):
    cfg = GroupwiseConfig(validation=False)
    shapes = {i: (100, 150) for i in range(4)}
    mask = np.ones((100, 150), bool)
    validator = GroupValidation([], shapes, [], mask, cfg)
    validator.config.validation = True
    poses = {i: np.array([[1, 0, i * 2], [0, 1, 0], [0, 0, 1.0]]) for i in range(4)}
    common = np.array([[x, y] for x in (20, 50, 90, 120) for y in (20, 50, 80)], float)
    validator.tracks = [
        Track({i: project([p], np.linalg.inv(poses[i]))[0] for i in (1, 2, 3)}) for p in common
    ]
    tracks = validator.stable_tracks(poses)
    for node in (1, 2, 3):
        row = validator.assess(node, poses, tracks, mask, np.hypot(100, 150), tmp_path)
        assert row["validation_status"] == "passed"
    row = validator.assess(0, poses, tracks, mask, np.hypot(100, 150), tmp_path)
    assert row["validation_status"] == "insufficient" and row["review_required"]
    assert (tmp_path / "validation_matches.npz").exists()


def test_group_validation_failure_is_flagged(tmp_path, monkeypatch):
    monkeypatch.setattr(
        cv2, "SIFT_create", lambda **kwargs: (_ for _ in ()).throw(RuntimeError("SIFT unavailable"))
    )
    validator = GroupValidation([], {0: (80, 100)}, [], np.ones((80, 100), bool), GroupwiseConfig())
    row = validator.assess(0, {0: np.eye(3)}, [], np.ones((80, 100), bool), 128, Path(tmp_path))
    assert row["validation_status"] == "error" and row["review_required"]
