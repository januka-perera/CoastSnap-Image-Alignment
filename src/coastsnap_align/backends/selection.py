"""Mask eligibility and deterministic spatial balancing of target features."""

import numpy as np

from ..images import points_in_mask


def select_target_keypoints(points, scores, mask, budget, grid_size=0):
    """Select up to budget original indices after masking, never before it.

    Within each grid cell, stronger keypoints come first. Round-robin ranks
    across occupied cells prevent a single textured region using the budget.
    With no cap/balancing needed, retain detector order for legacy equivalence.
    """
    points = np.asarray(points, dtype=float)
    scores = np.asarray(scores, dtype=float)
    eligible = np.flatnonzero(points_in_mask(points, mask) & np.isfinite(scores))
    if len(eligible) <= budget:
        return eligible
    if grid_size == 0:
        return eligible[np.argsort(-scores[eligible], kind="stable")[:budget]]
    h, w = mask.shape
    cells_xy = np.floor((points[eligible] + 0.5) / [w, h] * grid_size).astype(int)
    cells_xy = np.clip(cells_xy, 0, grid_size - 1)
    cells = cells_xy[:, 1] * grid_size + cells_xy[:, 0]
    order = np.lexsort((eligible, -scores[eligible], cells))
    ordered_cells = cells[order]
    starts = np.flatnonzero(np.r_[True, ordered_cells[1:] != ordered_cells[:-1]])
    ranks = np.arange(len(order)) - np.repeat(starts, np.diff(np.r_[starts, len(order)]))
    selected = np.lexsort((eligible[order], -scores[eligible[order]], ranks))[:budget]
    # Detector order is convenient for downstream matching and stable across calls.
    return np.sort(eligible[order[selected]])
