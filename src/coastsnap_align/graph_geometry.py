"""Image graph initialization, measured-cycle filtering and joint homography fitting."""

import heapq
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import csr_matrix

from .geometry import project, validate_footprint


@dataclass
class Edge:
    source: int
    target: int
    source_points: np.ndarray
    target_points: np.ndarray
    matrix: np.ndarray  # Original source pixels -> original target pixels.
    quality: float
    record: dict = field(default_factory=dict)
    active: bool = True

    def mapping(self, source, target):
        if (source, target) == (self.source, self.target):
            return self.matrix
        if (source, target) == (self.target, self.source):
            return np.linalg.inv(self.matrix)
        raise ValueError("The requested nodes are not endpoints of this edge")


def normalize(matrix):
    matrix = np.asarray(matrix, dtype=float)
    if not np.isfinite(matrix).all() or abs(matrix[2, 2]) < 1e-12:
        raise ValueError("Homography cannot be normalized")
    return matrix / matrix[2, 2]


def candidate_pairs(count, neighbors=2, keyframes=3):
    """Anchor probes + filename neighbours + evenly spaced long-range keyframes."""
    pairs = {(0, i) for i in range(1, count)}
    landmarks = np.linspace(1, count - 1, min(keyframes, count - 1), dtype=int) if count > 1 else []
    for i in range(1, count):
        others = list(range(max(1, i - neighbors), min(count, i + neighbors + 1)))
        for j in [*others, *landmarks]:
            if i != j:
                pairs.add(tuple(sorted((i, int(j)))))
    return sorted(pairs)


def initialize_graph(edges, anchor=0, shapes=None):
    """Maximum-quality spanning tree, with the anchor fixed at identity."""
    adjacency = {}
    for index, edge in enumerate(edges):
        if edge.active:
            adjacency.setdefault(edge.source, []).append((index, edge.target))
            adjacency.setdefault(edge.target, []).append((index, edge.source))
    transforms, parents, queue = {anchor: np.eye(3)}, {}, []

    def enqueue(node):
        for index, neighbor in adjacency.get(node, []):
            heapq.heappush(queue, (-edges[index].quality, index, node, neighbor))

    enqueue(anchor)
    while queue:
        _, index, parent, node = heapq.heappop(queue)
        if node in transforms:
            continue
        try:
            candidate = normalize(transforms[parent] @ edges[index].mapping(node, parent))
            if shapes is not None:
                validate_footprint(candidate, shapes[node])
        except ValueError:
            continue
        transforms[node] = candidate
        parents[node] = parent
        enqueue(node)
    return transforms, parents


def components(count, edges):
    adjacency = {i: set() for i in range(count)}
    for edge in edges:
        if edge.active:
            adjacency[edge.source].add(edge.target)
            adjacency[edge.target].add(edge.source)
    unseen, groups = set(adjacency), []
    while unseen:
        stack, group = [min(unseen)], []
        while stack:
            node = stack.pop()
            if node not in unseen:
                continue
            unseen.remove(node)
            group.append(node)
            stack.extend(sorted(adjacency[node] & unseen, reverse=True))
        groups.append(sorted(group))
    return groups


def prune_triangle_cycles(edges, shapes, threshold):
    """Compare independent measured edges, not algebraically closed fitted poses."""
    scale = np.hypot(*shapes[0])
    removed = 0
    while True:
        lookup = {tuple(sorted((e.source, e.target))): e for e in edges if e.active}
        adjacency = {}
        for a, b in lookup:
            adjacency.setdefault(a, set()).add(b)
            adjacency.setdefault(b, set()).add(a)
        worst = None
        for a in sorted(adjacency):
            triangles = (
                (b, c)
                for b in sorted(n for n in adjacency[a] if n > a)
                for c in sorted(adjacency[a] & adjacency[b])
                if c > b
            )
            for b, c in triangles:
                ab, bc, ac = lookup[a, b], lookup[b, c], lookup[a, c]
                points = ac.source_points if ac.source == a else ac.target_points
                direct = project(points, ac.mapping(a, c))
                indirect = project(points, bc.mapping(b, c) @ ab.mapping(a, b))
                error = float(
                    np.median(np.linalg.norm(direct - indirect, axis=1))
                    * scale
                    / np.hypot(*shapes[c])
                )
                if not np.isfinite(error):
                    error = 1e6
                for edge in (ab, bc, ac):
                    edge.record["measured_cycle_error_px"] = max(
                        edge.record.get("measured_cycle_error_px", 0), error
                    )
                if not np.isfinite(error) or error > threshold:
                    weakest = min((ab, bc, ac), key=lambda e: (e.quality, e.source, e.target))
                    if worst is None or error > worst[0]:
                        worst = error, weakest
        if worst is None:
            return removed
        error, edge = worst
        edge.active = False
        edge.record.update(
            status="cycle_rejected",
            reason=f"Measured triangle disagreement {error:.3g} anchor-equivalent pixels",
        )
        removed += 1


def coordinate_normalizer(shape):
    h, w = shape
    diagonal = np.hypot(h, w)
    return np.array(
        [
            [1 / diagonal, 0, -(w - 1) / (2 * diagonal)],
            [0, 1 / diagonal, -(h - 1) / (2 * diagonal)],
            [0, 0, 1.0],
        ]
    )


def edge_errors(edge, transforms, shapes):
    """Symmetric transfer errors normalized to the anchor's image diagonal."""
    relative = np.linalg.inv(transforms[edge.target]) @ transforms[edge.source]
    forward = np.linalg.norm(project(edge.source_points, relative) - edge.target_points, axis=1)
    backward = np.linalg.norm(
        project(edge.target_points, np.linalg.inv(relative)) - edge.source_points, axis=1
    )
    return (
        np.hypot(
            forward / np.hypot(*shapes[edge.target]), backward / np.hypot(*shapes[edge.source])
        )
        * np.hypot(*shapes[0])
        / np.sqrt(2)
    )


def refine_graph(edges, initial, shapes, config):
    """Sparse robust symmetric-transfer fitting, with the anchor removed from variables.

    Residuals are in each endpoint's own image coordinates, normalized by its
    diagonal and expressed in anchor-equivalent pixels. This avoids rewarding
    a collapsing common-frame transform. Invalid/unconverged fits retain the tree.
    """
    nodes = sorted(set(initial) - {0})
    active = [e for e in edges if e.active and e.source in initial and e.target in initial]
    info = {"used": False, "connected_images": len(initial) - 1}
    if not nodes or not active:
        return initial.copy(), {**info, "reason": "No anchor-connected constraints"}
    norm = {i: coordinate_normalizer(shapes[i]) for i in initial}
    offsets = {node: 8 * i for i, node in enumerate(nodes)}
    normalized = {
        i: normalize(norm[0] @ matrix @ np.linalg.inv(norm[i])) for i, matrix in initial.items()
    }
    x0 = np.concatenate([normalized[i].ravel()[:8] for i in nodes])
    data = [
        (e, project(e.source_points, norm[e.source]), project(e.target_points, norm[e.target]))
        for e in active
    ]
    diagonal = np.hypot(*shapes[0])

    def matrices(x):
        return {
            0: np.eye(3),
            **{i: np.r_[x[offsets[i] : offsets[i] + 8], 1.0].reshape(3, 3) for i in nodes},
        }

    def residuals(x):
        mats = matrices(x)
        values = []
        for edge, src, dst in data:
            try:
                relative = np.linalg.solve(mats[edge.target], mats[edge.source])
                first = (project(src, relative) - dst) * diagonal
                second = (project(dst, np.linalg.inv(relative)) - src) * diagonal
                value = np.r_[first.ravel(), second.ravel()]
            except np.linalg.LinAlgError:
                value = np.full(4 * len(src), 1e6)
            values.append(
                np.clip(np.nan_to_num(value, nan=1e6, posinf=1e6, neginf=-1e6), -1e6, 1e6)
            )
        # Weak, normalized-coordinate regularization stabilizes poorly constrained parameters.
        return np.r_[np.concatenate(values), (x - x0) * 1e-3]

    # Construct CSR blocks directly: Python list-per-row sparse matrices become
    # expensive when thousands of edges each contribute hundreds of points.
    column_blocks, row_counts = [], []
    for edge in active:
        size = 4 * len(edge.source_points)
        columns = np.concatenate(
            [
                np.arange(offsets[node], offsets[node] + 8, dtype=np.int32)
                for node in (edge.source, edge.target)
                if node != 0
            ]
        )
        column_blocks.append(np.tile(np.sort(columns), size))
        row_counts.append(np.full(size, len(columns), dtype=np.int32))
    indices = np.concatenate([*column_blocks, np.arange(len(x0), dtype=np.int32)])
    counts = np.concatenate([*row_counts, np.ones(len(x0), dtype=np.int32)])
    indptr = np.r_[0, np.cumsum(counts)]
    sparsity = csr_matrix(
        (np.ones(len(indices), dtype=bool), indices, indptr),
        shape=(len(counts), len(x0)),
    )
    before = residuals(x0)
    scale = config.graph_loss_scale
    cost_before = float(np.sum(scale**2 * (np.sqrt(1 + (before / scale) ** 2) - 1)))
    try:
        result = least_squares(
            residuals,
            x0,
            jac_sparsity=sparsity,
            method="trf",
            loss="soft_l1",
            f_scale=scale,
            x_scale="jac",
            max_nfev=config.graph_max_nfev,
            ftol=1e-6,
            xtol=1e-6,
            gtol=1e-6,
        )
    except (ValueError, np.linalg.LinAlgError) as exc:
        return initial.copy(), {**info, "reason": f"Optimizer failed: {exc}"}
    info.update(
        converged=bool(result.success),
        evaluations=int(result.nfev),
        message=str(result.message),
        cost_before=cost_before,
        cost_after=float(result.cost),
    )
    try:
        candidate = {
            i: normalize(np.linalg.inv(norm[0]) @ matrix @ norm[i])
            for i, matrix in matrices(result.x).items()
        }
        for node, matrix in candidate.items():
            validate_footprint(matrix, shapes[node])
            if np.linalg.cond(norm[0] @ matrix @ np.linalg.inv(norm[node])) > 1e8:
                raise ValueError("Ill-conditioned global transform")
        if not result.success or result.cost > cost_before + 1e-7 * max(1.0, cost_before):
            raise ValueError("Optimizer did not converge to a non-increasing robust cost")
    except (ValueError, np.linalg.LinAlgError) as exc:
        return initial.copy(), {**info, "reason": str(exc)}
    return candidate, {**info, "used": True}
