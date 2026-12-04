"""Multi-view tracks and joint homography/landmark fitting with a collective gauge."""

from collections import deque
from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import csr_matrix

from .geometry import project, validate_footprint
from .graph_geometry import coordinate_normalizer, normalize


@dataclass
class Track:
    observations: dict  # image id -> one original-pixel observation


def group_pairs(count, neighbors, keyframes):
    """Sparse filename neighbours and equally spaced keyframes; no anchor star."""
    landmarks = np.linspace(0, count, min(count, keyframes) + 2)[1:-1].astype(int)
    pairs = set()
    for node in range(count):
        for other in [
            *range(max(0, node - neighbors), min(count, node + neighbors + 1)),
            *landmarks,
        ]:
            if node != other:
                pairs.add(tuple(sorted((node, int(other)))))
    return sorted(pairs)


def build_tracks(edges, radius, min_views=2, max_tracks=None):
    """Merge nearby same-image observations; reject unions containing duplicate views.

    This also works with FlexGlue's pair-dependent predicted coordinates. The
    representative coordinate is kept fixed while hashing, preventing chain drift.
    """
    buckets, points, parents, views = {}, [], [], []
    conflicts = 0

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def observation(node, point):
        cell = tuple(np.floor(point / radius).astype(int))
        candidates = [
            index
            for dx, dy in product((-1, 0, 1), repeat=2)
            for index in buckets.get((node, cell[0] + dx, cell[1] + dy), [])
        ]
        if candidates:
            closest = min(candidates, key=lambda i: np.linalg.norm(points[i][1] - point))
            if np.linalg.norm(points[closest][1] - point) <= radius:
                return closest
        index = len(points)
        points.append((node, np.array(point, float)))
        parents.append(index)
        views.append({node})
        buckets.setdefault((node, *cell), []).append(index)
        return index

    for edge in sorted(
        (e for e in edges if e.active), key=lambda e: (-e.quality, e.source, e.target)
    ):
        for src, dst in zip(edge.source_points, edge.target_points):
            a, b = root(observation(edge.source, src)), root(observation(edge.target, dst))
            if a == b:
                continue
            if views[a] & views[b]:
                conflicts += 1
                continue
            if len(views[a]) < len(views[b]):
                a, b = b, a
            parents[b] = a
            views[a] |= views[b]
    groups = {}
    for index, (node, point) in enumerate(points):
        groups.setdefault(root(index), {})[node] = point
    tracks = [Track(group) for group in groups.values() if len(group) >= min_views]
    tracks.sort(key=lambda t: (-len(t.observations), tuple(t.observations)))
    if max_tracks is not None and len(tracks) > max_tracks:
        # Spread the retained budget over images rather than filling it with one pair.
        queues = {}
        for index, track in enumerate(tracks):
            for node in track.observations:
                queues.setdefault(node, deque()).append(index)
        selected = []
        chosen = set()
        while queues and len(selected) < max_tracks:
            for node in sorted(list(queues)):
                queue = queues[node]
                while queue and queue[0] in chosen:
                    queue.popleft()
                if not queue:
                    del queues[node]
                    continue
                index = queue.popleft()
                selected.append(tracks[index])
                chosen.add(index)
                if len(selected) == max_tracks:
                    break
        tracks = selected
    return tracks, {"tracks": len(tracks), "merge_conflicts": conflicts}


def consensus_frame(initial, shapes):
    """Put the ensemble near the identity in normalized image coordinates."""
    norms = {i: coordinate_normalizer(shapes[i]) for i in initial}
    base = norms[0]
    poses = {i: normalize(base @ matrix @ np.linalg.inv(norms[i])) for i, matrix in initial.items()}
    average = np.mean(list(poses.values()), axis=0)
    if np.linalg.cond(average) > 1e8:
        raise ValueError("Cannot define a stable ensemble frame from provisional homographies")
    change = np.linalg.inv(average)
    return {i: normalize(change @ matrix) for i, matrix in poses.items()}, norms


def refine_group(tracks, initial, shapes, config):
    """Optimize ALL image poses and shared 2-D landmarks; no image pose is fixed.

    Reprojection is evaluated in native image planes (normalized to the median
    original image diagonal), avoiding a collapsing common-frame objective.
    Eight collective mean-pose residuals fix the arbitrary projective frame.
    An analytic sparse Jacobian avoids dense-gauge finite-difference colouring.
    """
    nodes = set(initial)
    while True:
        active = [Track({i: p for i, p in t.observations.items() if i in nodes}) for t in tracks]
        active = [t for t in active if len(t.observations) >= config.group_min_track_views]
        adjacency = {i: set() for i in nodes}
        for track in active:
            first, *others = track.observations
            for node in others:
                adjacency[first].add(node)
                adjacency[node].add(first)
        connected, stack = set(), [0] if 0 in nodes else []
        while stack:
            node = stack.pop()
            if node not in connected:
                connected.add(node)
                stack.extend(adjacency[node] - connected)
        counts = {i: sum(i in t.observations for t in active) for i in connected}
        supported = {i for i in connected if counts[i] >= config.min_inliers}
        if supported == nodes:
            break
        nodes = supported
    nodes = sorted(nodes)
    if 0 not in nodes or len(nodes) < 3:
        return (
            {},
            [],
            {},
            {"used": False, "reason": "Need three images with sufficient shared-track support"},
        )
    if not active:
        return {}, [], {}, {"used": False, "reason": "No multi-view tracks"}
    poses, norms = consensus_frame({i: initial[i] for i in nodes}, shapes)
    node_index = {node: k for k, node in enumerate(nodes)}
    image_ids, landmark_ids, measurements = [], [], []
    landmarks = []
    for k, track in enumerate(active):
        landmarks.append(
            np.median(
                [
                    project([point], poses[i] @ norms[i])[0]
                    for i, point in track.observations.items()
                ],
                axis=0,
            )
        )
        for i, point in track.observations.items():
            image_ids.append(node_index[i])
            landmark_ids.append(k)
            measurements.append(project([point], norms[i])[0])
    image_ids, landmark_ids = np.array(image_ids), np.array(landmark_ids)
    measurements, landmarks = np.array(measurements), np.array(landmarks)
    nposes, nobs = 8 * len(nodes), len(image_ids)
    pose0 = np.array([poses[i].ravel()[:8] for i in nodes])
    x0 = np.r_[pose0.ravel(), landmarks.ravel()]
    target_mean = pose0.mean(axis=0)
    diagonal = float(np.median([np.hypot(*shapes[i]) for i in nodes]))
    try:
        for node in nodes:
            validate_footprint(
                np.diag([diagonal, diagonal, 1.0]) @ poses[node] @ norms[node], shapes[node]
            )
    except ValueError as exc:
        return (
            {},
            [],
            {},
            {
                "used": False,
                "fixed_image": None,
                "reason": f"Invalid provisional ensemble frame: {exc}",
            },
        )
    prior, gauge = 1e-4, 1e4

    def evaluate(x):
        matrices = np.column_stack([x[:nposes].reshape(-1, 8), np.ones(len(nodes))]).reshape(
            -1, 3, 3
        )
        try:
            inverse = np.linalg.inv(matrices)
        except np.linalg.LinAlgError:
            return matrices, None, None, None
        homogeneous = np.column_stack([x[nposes:].reshape(-1, 2), np.ones(len(active))])
        q = np.einsum("nij,nj->ni", inverse[image_ids], homogeneous[landmark_ids])
        z = q[:, 2]
        if not np.isfinite(q).all() or np.any(np.abs(z) < 1e-10):
            return matrices, None, None, None
        return matrices, inverse, q, q[:, :2] / z[:, None]

    def residuals(x):
        matrices, inverse, q, predicted = evaluate(x)
        data = (
            np.full(2 * nobs, 1e6)
            if predicted is None
            else ((predicted - measurements) * diagonal).ravel()
        )
        return np.r_[
            data,
            (x[:nposes] - x0[:nposes]) * prior,
            (matrices.reshape(-1, 9)[:, :8].mean(axis=0) - target_mean) * gauge,
        ]

    def jacobian(x):
        matrices, inverse, q, predicted = evaluate(x)
        rows, cols, values = [], [], []
        if predicted is not None:
            projection = np.zeros((nobs, 2, 3))
            projection[:, 0, 0] = projection[:, 1, 1] = 1 / q[:, 2]
            projection[:, :, 2] = -q[:, :2] / q[:, 2, None] ** 2
            product_matrix = np.einsum("nij,njk->nik", projection, inverse[image_ids])
            jpose = (-product_matrix[:, :, :, None] * q[:, None, None, :]).reshape(nobs, 2, 9)[
                :, :, :8
            ] * diagonal
            jpoint = product_matrix[:, :, :2] * diagonal
            data_rows = np.arange(2 * nobs).reshape(nobs, 2, 1)
            rows.extend(
                [
                    np.broadcast_to(data_rows, jpose.shape).ravel(),
                    np.broadcast_to(data_rows, jpoint.shape).ravel(),
                ]
            )
            cols.extend(
                [
                    np.broadcast_to(
                        8 * image_ids[:, None, None] + np.arange(8), jpose.shape
                    ).ravel(),
                    np.broadcast_to(
                        nposes + 2 * landmark_ids[:, None, None] + np.arange(2), jpoint.shape
                    ).ravel(),
                ]
            )
            values.extend([jpose.ravel(), jpoint.ravel()])
        indices = np.arange(nposes)
        rows.extend([2 * nobs + indices, 2 * nobs + nposes + indices % 8])
        cols.extend([indices, indices])
        values.extend([np.full(nposes, prior), np.full(nposes, gauge / len(nodes))])
        return csr_matrix(
            (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
            shape=(2 * nobs + nposes + 8, len(x0)),
        )

    before = residuals(x0)
    scale = config.group_loss_scale
    cost_before = float(np.sum(scale**2 * (np.sqrt(1 + (before / scale) ** 2) - 1)))
    info = {
        "used": False,
        "images": len(nodes),
        "tracks": len(active),
        "observations": nobs,
        "gauge": "collective mean of all normalized homographies",
        "fixed_image": None,
        "cost_before": cost_before,
    }
    try:
        result = least_squares(
            residuals,
            x0,
            jac=jacobian,
            method="trf",
            loss="soft_l1",
            f_scale=scale,
            x_scale="jac",
            max_nfev=config.group_max_nfev,
            ftol=1e-6,
            xtol=1e-6,
            gtol=1e-6,
        )
        info.update(
            converged=bool(result.success),
            evaluations=int(result.nfev),
            cost_after=float(result.cost),
            message=str(result.message),
        )
        matrices, inverse, q, predicted = evaluate(result.x)
        candidate = {i: normalize(matrices[k] @ norms[i]) for k, i in enumerate(nodes)}
        for i, matrix in candidate.items():
            validate_footprint(np.diag([diagonal, diagonal, 1.0]) @ matrix, shapes[i])
            if np.linalg.cond(matrices[node_index[i]]) > 1e8:
                raise ValueError("Ill-conditioned ensemble pose")
        if not result.success or result.cost > cost_before + 1e-7 * max(1, cost_before):
            raise ValueError("Group solver did not converge to a non-increasing robust cost")
        if np.max(np.abs(matrices.reshape(-1, 9)[:, :8].mean(axis=0) - target_mean)) > 1e-3:
            raise ValueError("Collective projective-frame constraint was not satisfied")
        info["used"] = True
        info["collective_gauge_error"] = float(
            np.max(np.abs(matrices.reshape(-1, 9)[:, :8].mean(axis=0) - target_mean))
        )
        return (
            candidate,
            active,
            {k: p for k, p in enumerate(result.x[nposes:].reshape(-1, 2))},
            info,
        )
    except (ValueError, np.linalg.LinAlgError) as exc:
        info["reason"] = str(exc)
        # Safe provisional consensus, explicitly marked as unrefined in reports.
        return (
            {i: normalize(poses[i] @ norms[i]) for i in nodes},
            active,
            dict(enumerate(landmarks)),
            info,
        )


def canvas_transforms(poses, shapes, max_pixels):
    h, w = np.rint(np.median([shapes[i] for i in poses], axis=0)).astype(int)
    if int(h) * int(w) > max_pixels:
        raise ValueError("Consensus canvas exceeds group_max_canvas_pixels")
    diagonal = float(np.median([np.hypot(*shapes[i]) for i in poses]))
    canvas = np.array([[diagonal, 0, (w - 1) / 2], [0, diagonal, (h - 1) / 2], [0, 0, 1.0]])
    return (
        {i: normalize(canvas @ matrix) for i, matrix in poses.items()},
        (int(h), int(w)),
        diagonal,
    )
