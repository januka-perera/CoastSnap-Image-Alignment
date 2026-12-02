from types import SimpleNamespace

import numpy as np
import pytest

from coastsnap_align.config import GraphConfig
from coastsnap_align.geometry import estimate, project
from coastsnap_align.graph_geometry import (
    Edge,
    candidate_pairs,
    components,
    edge_errors,
    initialize_graph,
    prune_triangle_cycles,
    refine_graph,
)
from coastsnap_align.graph_pipeline import propagated_mask, scale_matrix
from coastsnap_align.images import original_points


def translation(x, y=0):
    return np.array([[1, 0, x], [0, 1, y], [0, 0, 1.0]])


def make_edge(source, target, matrix, quality=1):
    points = np.array([[x, y] for y in (30, 70, 110) for x in (30, 80, 140)], float)
    return Edge(source, target, points, project(points, matrix), matrix, quality)


def test_sparse_candidates_include_anchor_local_and_long_range_links():
    pairs = candidate_pairs(100, neighbors=2, keyframes=3)
    assert pairs == sorted(set(pairs))
    assert {(0, i) for i in range(1, 100)} <= set(pairs)
    assert (46, 48) in pairs and (1, 90) in pairs
    assert len(pairs) < 6 * 100
    assert candidate_pairs(1) == []
    assert candidate_pairs(4, 0, 0) == [(0, 1), (0, 2), (0, 3)]


def test_initialization_recovers_neighbor_path_and_keeps_disconnected_components():
    edges = [make_edge(1, 0, translation(5)), make_edge(2, 1, translation(7))]
    transforms, parents = initialize_graph(edges, shapes={i: (160, 200) for i in range(4)})
    np.testing.assert_allclose(transforms[2], translation(12))
    assert parents == {1: 0, 2: 1}
    assert components(4, edges) == [[0, 1, 2], [3]]


def test_bad_measured_triangle_removes_weak_edge():
    edges = [
        make_edge(1, 0, translation(5), 10),
        make_edge(2, 1, translation(5), 9),
        make_edge(2, 0, translation(50), 1),
    ]
    assert prune_triangle_cycles(edges, {i: (160, 200) for i in range(3)}, 12) == 1
    assert [e.active for e in edges] == [True, True, False]
    assert edges[-1].record["status"] == "cycle_rejected"
    transforms, _ = initialize_graph(edges)
    np.testing.assert_allclose(transforms[2], translation(10))


def test_mask_propagation_uses_transform_direction_and_pixel_centers():
    mask = np.zeros((80, 100), bool)
    mask[20:60, 30:80] = True
    own = propagated_mask(mask, translation(10, 5), np.ones(2), mask.shape)
    assert own[15:55, 20:70].all()
    assert own.sum() == mask.sum()
    eroded = propagated_mask(mask, translation(10, 5), np.ones(2), mask.shape, 2)
    assert eroded.sum() == 36 * 46
    scale = np.array([2.0, 2.0])
    checks = np.array([[15, 10], [30, 20], [40, 30]], float)
    np.testing.assert_allclose(project(checks, scale_matrix(scale)), original_points(checks, scale))
    small = propagated_mask(mask, np.eye(3), scale, (40, 50))
    assert small[15, 20] and not small[5, 5]


def noisy_graph():
    rng = np.random.default_rng(42)
    shapes = {i: (480, 640) for i in range(4)}
    truth = {
        0: np.eye(3),
        1: translation(-16, 9),
        2: np.array([[1.01, 0.008, 28], [-0.006, 0.99, -17], [0.00004, -0.00003, 1]]),
        3: translation(40, 26),
    }
    edges = []
    for source, target in candidate_pairs(4):
        common = rng.uniform([60, 60], [540, 380], (60, 2))
        src = project(common, np.linalg.inv(truth[source])) + rng.normal(0, 0.35, (60, 2))
        dst = project(common, np.linalg.inv(truth[target])) + rng.normal(0, 0.35, (60, 2))
        matrix, _ = estimate(src, dst, GraphConfig())
        edges.append(Edge(source, target, src, dst, matrix, 1))
    # A deliberately drifted initialization verifies actual joint correction.
    initial = {i: translation(2 * i, -i) @ matrix for i, matrix in truth.items()}
    return edges, initial, truth, shapes


def test_joint_refinement_reduces_held_out_error_with_fixed_anchor():
    edges, initial, truth, shapes = noisy_graph()
    fitted, info = refine_graph(edges, initial, shapes, GraphConfig(graph_max_nfev=200))
    assert info["used"], info
    assert info["cost_after"] < info["cost_before"]
    np.testing.assert_array_equal(fitted[0], np.eye(3))
    checks = np.array([[x, y] for y in (80, 240, 390) for x in (80, 320, 550)], float)
    for node in (1, 2, 3):
        before = np.linalg.norm(
            project(checks, initial[node]) - project(checks, truth[node]), axis=1
        )
        after = np.linalg.norm(project(checks, fitted[node]) - project(checks, truth[node]), axis=1)
        assert np.max(after) < 0.8
        assert np.mean(after) < np.mean(before) / 5
    assert max(np.median(edge_errors(e, fitted, shapes)) for e in edges) < 1


def test_unconverged_refinement_preserves_initial_transforms():
    edges, initial, _, shapes = noisy_graph()
    fitted, info = refine_graph(edges, initial, shapes, GraphConfig(graph_max_nfev=1))
    assert not info["used"] and not info["converged"]
    for node in initial:
        np.testing.assert_array_equal(fitted[node], initial[node])


def test_invalid_optimizer_geometry_preserves_initial_transforms(monkeypatch):
    from coastsnap_align import graph_geometry

    edges, initial, _, shapes = noisy_graph()

    def collapsed_fit(fun, x0, **kwargs):
        return SimpleNamespace(x=np.zeros_like(x0), success=True, cost=0, nfev=1, message="test")

    monkeypatch.setattr(graph_geometry, "least_squares", collapsed_fit)
    fitted, info = refine_graph(edges, initial, shapes, GraphConfig())
    assert not info["used"] and "footprint" in info["reason"]
    for node in initial:
        np.testing.assert_array_equal(fitted[node], initial[node])


@pytest.mark.parametrize(
    "settings",
    [
        {"model": "affine"},
        {"graph_rounds": 0},
        {"graph_max_points": 3},
        {"graph_loss_scale": float("nan")},
        {"graph_neighbors": -1},
        {"graph_mask_erosion": True},
    ],
)
def test_graph_config_rejects_invalid_settings(settings):
    config = GraphConfig(target="t", images="i", mask="m", output="o", **settings)
    with pytest.raises(ValueError):
        config.validate()
