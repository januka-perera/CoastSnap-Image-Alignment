import numpy as np
import pytest

from coastsnap_align.config import GroupwiseConfig
from coastsnap_align.geometry import project
from coastsnap_align.graph_geometry import Edge
from coastsnap_align.groupwise_geometry import (
    Track,
    build_tracks,
    canvas_transforms,
    consensus_frame,
    group_pairs,
    refine_group,
)
from coastsnap_align.groupwise_pipeline import transferred_mask


def translation(x, y=0):
    return np.array([[1, 0, x], [0, 1, y], [0, 0, 1.0]])


def test_pair_proposals_are_sparse_and_do_not_require_a_mask_image_star():
    pairs = group_pairs(100, 2, 0)
    assert (0, 1) in pairs and (0, 99) not in pairs
    assert len(pairs) < 2 * 100
    assert len(group_pairs(100, 2, 3)) < 5 * 100


def test_track_merging_enforces_one_observation_per_image():
    points = np.array([[10, 10], [40, 40]], float)
    edges = [
        Edge(0, 1, points, points, np.eye(3), 3),
        Edge(1, 2, points + 0.2, points, np.eye(3), 2),
        Edge(2, 0, points[:1], points[1:], np.eye(3), 1),
    ]
    tracks, info = build_tracks(edges, 1, 3)
    assert len(tracks) == 2 and all(len(t.observations) == 3 for t in tracks)
    assert info["merge_conflicts"] >= 1


def noisy_tracks():
    rng = np.random.default_rng(19)
    shapes = {i: (480, 640) for i in range(4)}
    truth = {
        0: np.eye(3),
        1: translation(16, -9),
        2: translation(-20, 12),
        3: np.array([[1.005, 0.008, 30], [-0.006, 0.995, 19], [0.00002, -0.00001, 1]]),
    }
    common = rng.uniform([60, 60], [540, 380], (60, 2))
    tracks = [
        Track(
            {
                i: project([point], np.linalg.inv(matrix))[0] + rng.normal(0, 0.2, 2)
                for i, matrix in truth.items()
            }
        )
        for point in common
    ]
    initial = {i: translation(i * 3, -i) @ matrix for i, matrix in truth.items()}
    return tracks, initial, truth, shapes


def test_all_poses_and_landmarks_are_jointly_optimized_with_correct_analytic_jacobian(monkeypatch):
    from coastsnap_align import groupwise_geometry

    original = groupwise_geometry.least_squares
    checked = []

    def verify(fun, x0, **kwargs):
        direction = np.random.default_rng(1).normal(size=len(x0))
        direction /= np.linalg.norm(direction)
        finite = (fun(x0 + 1e-7 * direction) - fun(x0 - 1e-7 * direction)) / 2e-7
        analytic = kwargs["jac"](x0) @ direction
        np.testing.assert_allclose(analytic, finite, atol=2e-4, rtol=1e-5)
        checked.append(True)
        return original(fun, x0, **kwargs)

    monkeypatch.setattr(groupwise_geometry, "least_squares", verify)
    tracks, initial, truth, shapes = noisy_tracks()
    cfg = GroupwiseConfig(group_max_nfev=200)
    poses, used_tracks, landmarks, info = refine_group(tracks, initial, shapes, cfg)
    assert checked and info["used"], info
    assert info["fixed_image"] is None and info["cost_after"] < info["cost_before"]
    provisional, norms = consensus_frame(initial, shapes)
    assert (
        np.linalg.norm(poses[0] - provisional[0] @ norms[0]) > 1e-4
    )  # Annotation pose actually updates.
    checks = np.array([[100, 100], [500, 100], [500, 350], [100, 350]])
    for node in (1, 2, 3):
        relative = np.linalg.inv(poses[0]) @ poses[node]
        assert (
            np.max(np.linalg.norm(project(checks, relative) - project(checks, truth[node]), axis=1))
            < 0.8
        )
    assert len(used_tracks) == len(landmarks) == 60
    canvas, shape, _ = canvas_transforms(poses, shapes, cfg.group_max_canvas_pixels)
    assert shape == (480, 640) and not np.allclose(canvas[0], np.eye(3))


def test_nonconvergence_is_explicit_and_keeps_a_safe_provisional_consensus():
    tracks, initial, _, shapes = noisy_tracks()
    poses, _, _, info = refine_group(tracks, initial, shapes, GroupwiseConfig(group_max_nfev=1))
    assert poses and not info["used"] and not info["converged"]
    assert "reason" in info


def test_mask_transfer_is_invariant_to_moving_the_entire_ensemble():
    mask = np.zeros((100, 140), bool)
    mask[20:80, 30:110] = True
    poses = {0: translation(5, 2), 1: translation(-8, 7)}
    change = np.array([[1.03, 0.01, 15], [-0.01, 1.02, 8], [0.0001, -0.0001, 1]])
    a = transferred_mask(1, poses, mask, mask.shape)
    b = transferred_mask(1, {i: change @ g for i, g in poses.items()}, mask, mask.shape)
    np.testing.assert_array_equal(a, b)


def test_unsupported_and_track_disconnected_images_are_not_optimized():
    tracks, initial, _, shapes = noisy_tracks()
    initial[4] = np.eye(3)
    shapes[4] = (480, 640)
    poses, _, _, _ = refine_group(tracks, initial, shapes, GroupwiseConfig(group_max_nfev=200))
    assert 4 not in poses
    poses, _, _, info = refine_group(
        [Track({1: np.array([1, 2]), 2: np.array([1, 2])})], initial, shapes, GroupwiseConfig()
    )
    assert not poses and not info["used"]


def test_canvas_memory_limit():
    with pytest.raises(ValueError, match="canvas"):
        canvas_transforms({0: np.eye(3)}, {0: (10000, 10000)}, 100)
