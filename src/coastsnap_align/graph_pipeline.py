"""Masked registration graph, global refinement, and original-image export."""

import csv
import gc
import json
import logging
import random
import sys
import time
import traceback
from collections import OrderedDict, deque
from datetime import datetime, timezone

import cv2
import numpy as np
from PIL import Image

from .backends import backend_names, create_backend
from .backends.selection import select_target_keypoints
from .geometry import RegistrationRejected, estimate, project, validate_footprint, warp
from .graph_geometry import (
    Edge,
    candidate_pairs,
    components,
    edge_errors,
    initialize_graph,
    normalize,
    prune_triangle_cycles,
    refine_graph,
)
from .images import original_points, points_in_mask, read_mask, read_rgb, resize_for_matching
from .metrics import ncc, spatial_coverage
from .pipeline import (
    _collect_aligned,
    _folder_name,
    discover,
    environment,
    fingerprint,
    write_json,
    write_review_report,
)
from .reporting import save_diagnostics, validation_plots
from .validation import prepare_validation, validation_defaults, validation_summary

LOG = logging.getLogger(__name__)


def scale_matrix(scale):
    sx, sy = scale
    return np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1.0]])


def inside(points, shape):
    h, w = shape
    return (
        np.isfinite(points).all(axis=1)
        & (points[:, 0] >= 0)
        & (points[:, 0] <= w - 1)
        & (points[:, 1] >= 0)
        & (points[:, 1] <= h - 1)
    )


class ImageStore:
    """Bounded working-image cache; originals are read again only for final export."""

    def __init__(self, paths, config):
        self.paths, self.config, self.cache, self.errors, self.shapes = (
            paths,
            config,
            OrderedDict(),
            {},
            {},
        )
        for i, path in enumerate(paths):
            try:
                with Image.open(path) as image:
                    w, h = image.size
                    if image.getexif().get(274) in (5, 6, 7, 8):
                        w, h = h, w
                    self.shapes[i] = (h, w)
            except (OSError, ValueError) as exc:
                self.errors[i] = str(exc)

    def get(self, node):
        if node in self.errors:
            raise OSError(self.errors[node])
        if node not in self.cache:
            self.cache[node] = resize_for_matching(
                read_rgb(self.paths[node]), self.config.max_image_size
            )
            while len(self.cache) > self.config.graph_cache_images:
                self.cache.popitem(last=False)
        self.cache.move_to_end(node)
        return self.cache[node]


def propagated_mask(anchor_mask, to_anchor, scale, working_shape, erosion=0):
    """Pull an anchor mask into working-image coordinates, with nearest sampling."""
    h, w = working_shape
    mask = cv2.warpPerspective(
        anchor_mask.astype(np.uint8),
        np.linalg.inv(to_anchor @ scale_matrix(scale)),
        (w, h),
        flags=cv2.INTER_NEAREST,
    ).astype(bool)
    if erosion:
        mask = cv2.erode(
            mask.astype(np.uint8),
            np.ones((2 * erosion + 1,) * 2, np.uint8),
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        ).astype(bool)
    return mask


def _pair(
    backend,
    source,
    target,
    store,
    transforms,
    target_mask,
    anchor_mask,
    config,
    record,
    validator=None,
):
    source_image, source_scale = store.get(source)
    target_image, target_scale = store.get(target)
    if validator is not None:
        validator.observations(store.paths[source], lambda: read_rgb(store.paths[source]))
    backend.synchronize()
    begin = time.perf_counter()
    matches = backend.match(source_image)
    backend.synchronize()
    record["match_seconds"] = time.perf_counter() - begin
    matches.validate()
    record.update(
        source_keypoints=matches.source_keypoints,
        target_keypoints=matches.target_keypoints,
        backend_metadata=matches.metadata,
    )
    src, dst = (
        original_points(matches.source, source_scale),
        original_points(matches.target, target_scale),
    )
    keep = (
        inside(src, store.shapes[source])
        & points_in_mask(matches.target, target_mask)
        & np.isfinite(matches.scores)
        & points_in_mask(project(dst, transforms[target]), anchor_mask)
    )
    if source in transforms:
        keep &= points_in_mask(project(src, transforms[source]), anchor_mask)
    if validator is not None:
        keep &= validator.eligible(store.paths[source], src)
        keep &= validator.eligible(store.paths[target], dst, anchor=target == 0)
    src, dst, scores = src[keep], dst[keep], matches.scores[keep]
    record.update(raw_matches=len(keep), matches=len(src))
    matrix, inliers = estimate(src, dst, config)
    candidate = normalize(transforms[target] @ matrix)
    validate_footprint(candidate, store.shapes[source])
    # A newly connected source has no mask until this provisional transform exists.
    for _ in range(3):
        stable = points_in_mask(project(src, candidate), anchor_mask)
        if stable.all():
            break
        src, dst, scores = src[stable], dst[stable], scores[stable]
        record["matches"] = len(src)
        matrix, inliers = estimate(src, dst, config)
        candidate = normalize(transforms[target] @ matrix)
        validate_footprint(candidate, store.shapes[source])
    if not points_in_mask(project(src, candidate), anchor_mask).all():
        raise RegistrationRejected("Provisional source mask did not stabilize")
    validate_footprint(matrix, store.shapes[source])
    error = np.linalg.norm(project(src, matrix) - dst, axis=1)
    target_points_work = (dst + 0.5) / target_scale - 0.5
    coverage = spatial_coverage(target_points_work[inliers], target_mask)
    working_h = np.linalg.inv(scale_matrix(target_scale)) @ matrix @ scale_matrix(source_scale)
    support = (
        cv2.warpPerspective(
            np.ones(source_image.shape[:2], np.uint8),
            working_h,
            (target_mask.shape[1], target_mask.shape[0]),
            flags=cv2.INTER_NEAREST,
        )
        != 0
    )
    overlap = float(np.count_nonzero(support & target_mask) / target_mask.sum())
    record.update(
        inliers=int(inliers.sum()),
        inlier_ratio=float(inliers.mean()),
        median_error_target_px=float(np.median(error[inliers])),
        coverage=coverage,
        overlap=overlap,
    )
    checks = [
        (record["inliers"] < config.min_inliers, "Too few inliers"),
        (record["inlier_ratio"] < config.min_inlier_ratio, "Low inlier ratio"),
        (record["median_error_target_px"] > config.max_median_error, "Large pairwise fit residual"),
        (coverage < config.min_coverage, "Insufficient spatial coverage"),
        (overlap < config.min_overlap, "Insufficient mask overlap"),
    ]
    reasons = [reason for failed, reason in checks if failed]
    if reasons:
        raise RegistrationRejected("; ".join(reasons))
    indices = np.flatnonzero(inliers)
    selected = select_target_keypoints(
        target_points_work[indices], scores[indices], target_mask, config.graph_max_points, 8
    )
    indices = indices[selected]
    quality = (
        record["inliers"]
        * record["inlier_ratio"]
        * coverage
        / (1 + record["median_error_target_px"])
    )
    record.update(status="accepted", reason="", optimization_points=len(indices), quality=quality)
    return Edge(
        source, target, src[indices], dst[indices], normalize(matrix), quality, record
    ), candidate


def build_masked_graph(
    backend, store, anchor_mask, config, pairs, initial, method_dir, phase, records, validator=None
):
    transforms = {i: matrix.copy() for i, matrix in initial.items()}
    frontier = deque(sorted(transforms))
    adjacency = {i: [] for i in range(len(store.paths))}
    for a, b in pairs:
        adjacency[a].append(b)
        adjacency[b].append(a)
    attempted, edges = set(), []
    while frontier:
        target = frontier.popleft()
        try:
            image, scale = store.get(target)
            mask = propagated_mask(
                anchor_mask, transforms[target], scale, image.shape[:2], config.graph_mask_erosion
            )
            if validator is not None:
                mask = validator.training_mask(
                    store.paths[target],
                    mask,
                    scale,
                    lambda: read_rgb(store.paths[target]),
                    anchor=target == 0,
                )
            if not mask.any():
                raise RegistrationRejected("Propagated stable mask is empty")
            backend.prepare_target(image, mask)
            backend.synchronize()
            preparation_error = None
        except Exception as exc:
            preparation_error = f"Target preparation: {type(exc).__name__}: {exc}"
        for source in adjacency[target]:
            key = tuple(sorted((source, target)))
            if key in attempted:
                continue
            attempted.add(key)
            record = {
                "round": phase,
                "source_id": source,
                "target_id": target,
                "status": "error",
                "reason": "",
                "match_seconds": None,
            }
            try:
                if preparation_error:
                    raise RegistrationRejected(preparation_error)
                edge, candidate = _pair(
                    backend,
                    source,
                    target,
                    store,
                    transforms,
                    mask,
                    anchor_mask,
                    config,
                    record,
                    validator,
                )
                artifact = f"edges/r{phase:02d}_{source:06d}_{target:06d}.npz"
                np.savez_compressed(
                    method_dir / artifact,
                    source=edge.source_points,
                    target=edge.target_points,
                    source_to_target=edge.matrix,
                )
                record["correspondences"] = artifact
                edges.append(edge)
                if source not in transforms:
                    transforms[source] = candidate
                    frontier.append(source)
            except RegistrationRejected as exc:
                record.update(status="rejected", reason=str(exc))
            except Exception as exc:
                record.update(status="error", reason=f"{type(exc).__name__}: {exc}")
                (
                    method_dir / "edges" / f"r{phase:02d}_{source:06d}_{target:06d}_error.txt"
                ).write_text(traceback.format_exc(), encoding="utf-8")
                LOG.exception("Graph pair %s -> %s failed", source, target)
            records.append(record)
            with (method_dir / "pairs.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, allow_nan=False) + "\n")
        LOG.info(
            "Graph round %s: prepared image %s, %s connected images, %s attempted pairs",
            phase,
            target,
            len(transforms) - 1,
            len(attempted),
        )
    return edges


def _solve(edges, store, config):
    prune_triangle_cycles(edges, store.shapes, config.graph_cycle_threshold)
    attempts, rejected = [], 0
    while True:
        initial, parents = initialize_graph(edges, shapes=store.shapes)
        transforms, info = refine_graph(edges, initial, store.shapes, config)
        attempts.append(info)
        removed = 0
        for edge in edges:
            if edge.active and edge.source in transforms and edge.target in transforms:
                value = float(np.median(edge_errors(edge, transforms, store.shapes)))
                edge.record["global_transfer_median_px"] = value if np.isfinite(value) else None
                if not np.isfinite(value) or value > config.graph_cycle_threshold:
                    edge.active = False
                    edge.record.update(
                        status="global_rejected", reason="Large globally inconsistent pair residual"
                    )
                    removed += 1
        rejected += removed
        if not removed:
            break
    info = {**info, "global_rejected_edges": rejected}
    if len(attempts) > 1:
        info["pruning_refinements"] = attempts
    for edge in edges:
        edge.record["active"] = (
            edge.active and edge.source in transforms and edge.target in transforms
        )
    return transforms, parents, info


def _export(
    node, path, folder, anchor, anchor_mask, transforms, edges, store, config, validator=None
):
    row = {
        "status": "rejected",
        "graph_status": "unregistered",
        "reason": "No trusted masked path to the anchor",
        **validation_defaults(config.validation),
    }
    if node in store.errors:
        return {
            **row,
            "status": "error",
            "graph_status": "read_error",
            "reason": store.errors[node],
        }
    if node not in transforms:
        return row
    try:
        incident = [
            e
            for e in edges
            if e.active
            and node in (e.source, e.target)
            and e.source in transforms
            and e.target in transforms
        ]
        source_points, reference_points = [], []
        for edge in incident:
            other = edge.target if node == edge.source else edge.source
            own = edge.source_points if node == edge.source else edge.target_points
            opposite = edge.target_points if node == edge.source else edge.source_points
            source_points.extend(own)
            reference_points.extend(project(opposite, transforms[other]))
        src, dst = np.asarray(source_points), np.asarray(reference_points)
        residuals = np.linalg.norm(project(src, transforms[node]) - dst, axis=1)
        source = read_rgb(path)
        validate_footprint(transforms[node], source.shape)
        aligned, valid = warp(source, transforms[node], anchor.shape)
        overlap = float(np.count_nonzero(valid & anchor_mask) / anchor_mask.sum())
        coverage = spatial_coverage(project(src, transforms[node]), anchor_mask)
        reasons = []
        if np.median(residuals) > config.graph_cycle_threshold:
            reasons.append("Large final graph consistency residual")
        if overlap < config.min_overlap:
            reasons.append("Insufficient anchor-mask overlap")
        if coverage < config.min_coverage:
            reasons.append("Insufficient anchor-mask feature coverage")
        accepted = not reasons
        row.update(
            status="accepted" if accepted else "rejected",
            graph_status="registered" if accepted else "quality_rejected",
            reason="; ".join(reasons),
            neighbors=len(incident),
            direct_anchor_edge=any(0 in (e.source, e.target) for e in incident),
            optimization_points=len(src),
            graph_error_median_px=float(np.median(residuals)),
            graph_error_rmse_px=float(np.sqrt(np.mean(residuals**2))),
            graph_error_p95_px=float(np.percentile(residuals, 95)),
            mask_overlap_fraction=overlap,
            inlier_mask_coverage_fraction=coverage,
            ncc_after=ncc(aligned, anchor, valid & anchor_mask),
            source_to_target=transforms[node].tolist(),
        )
        if validator is not None:
            row.update(validator.assess(path, source, transforms[node], folder))
        np.savez_compressed(
            folder / "matches.npz",
            source=src,
            target=dst,
            forward_error_px=residuals,
            source_to_target=transforms[node],
        )
        if config.save_aligned:
            Image.fromarray(aligned).save(
                folder / ("aligned.png" if accepted else "rejected_candidate.png")
            )
            Image.fromarray(valid.astype(np.uint8) * 255).save(folder / "valid_pixels.png")
            own_mask = propagated_mask(anchor_mask, transforms[node], np.ones(2), source.shape[:2])
            Image.fromarray(own_mask.astype(np.uint8) * 255).save(folder / "propagated_mask.png")
        if config.save_diagnostics:
            save_diagnostics(
                folder,
                source,
                anchor,
                aligned,
                valid,
                src,
                dst,
                np.ones(len(src), bool),
                anchor_mask,
            )
    except Exception as exc:
        row.update(
            status="error", graph_status="export_error", reason=f"{type(exc).__name__}: {exc}"
        )
        (folder / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        LOG.exception("Graph export failed: %s", path)
    return row


def _write_results(rows, output):
    with (output / "results.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    columns = sorted(set().union(*(row.keys() for row in rows)) - {"source_to_target"})
    with (output / "results.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    write_review_report(rows, output)


def graph_plots(rows, output, methods):
    from .reporting import _pyplot

    plt = _pyplot()
    output.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    bottom = np.zeros(len(methods))
    for state, color in (("accepted", "#408f64"), ("rejected", "#d49b38"), ("error", "#bb4d4d")):
        counts = [sum(r["method"] == m and r["status"] == state for r in rows) for m in methods]
        axes[0].bar(methods, counts, bottom=bottom, label=state, color=color)
        bottom += counts
    axes[0].set_title("All attempted source images")
    axes[0].legend()
    for method in methods:
        own = [r for r in rows if r["method"] == method]
        x = [i for i, row in enumerate(own) if row.get("graph_error_median_px") is not None]
        axes[1].plot(x, [own[i]["graph_error_median_px"] for i in x], ".", label=method)
        axes[2].plot(range(len(own)), [r.get("neighbors", 0) for r in own], ".", label=method)
    axes[1].set_title("Graph fit consistency (anchor px)")
    axes[2].set_title("Retained neighbour links per image")
    for ax in axes[1:]:
        ax.set_xlabel("Source image index (filename order)")
        ax.legend()
    fig.tight_layout()
    fig.savefig(output / "graph_comparison.png", dpi=150)
    plt.close(fig)


def run_graph(config, backend_factory=None):
    config.validate()
    started_utc = datetime.now(timezone.utc).isoformat()
    if backend_factory is None:
        unknown = set(config.methods) - set(backend_names())
        if unknown:
            raise ValueError(f"Unknown methods: {', '.join(sorted(unknown))}")
        backend_factory = create_backend
    target_path, mask_path, root, output, files = discover(config)
    anchor = read_rgb(target_path)
    mask = read_mask(mask_path, anchor.shape[:2])
    validator, registration_mask, validation_meta = prepare_validation(anchor, mask, config, files)
    if not registration_mask.any():
        raise ValueError(
            "Registration mask empty after reserving validation points; reduce exclusion radius/point count"
        )
    paths = [target_path, *files]
    store = ImageStore(paths, config)
    pairs = candidate_pairs(len(paths), config.graph_neighbors, config.graph_keyframes)
    output.mkdir(parents=True, exist_ok=True)
    Image.fromarray(anchor).save(output / "anchor.png")
    Image.fromarray(mask.astype(np.uint8) * 255).save(output / "target_mask.png")
    if validator is not None:
        validator.save_reference(output, registration_mask)
    random.seed(config.seed)
    np.random.seed(config.seed)
    manifest = {
        "workflow": "masked_homography_graph",
        "started_utc": started_utc,
        "config": config.to_dict(),
        "environment": environment(),
        "anchor": fingerprint(target_path),
        "mask": fingerprint(mask_path),
        "images": [],
        "candidate_pairs": len(pairs),
        "methods": {},
        "validation": validation_meta,
        "evaluation": "Graph fit consistency and appearance proxies; not independent accuracy",
    }
    for path in files:
        try:
            manifest["images"].append(fingerprint(path))
        except OSError as exc:
            manifest["images"].append({"path": str(path), "read_error": str(exc)})
    write_json(output / "manifest.json", manifest)
    rows, summary = [], {}
    for method in config.methods:
        if not method.replace("_", "").replace("-", "").isalnum():
            raise ValueError("Backend names must contain letters, digits, underscores or hyphens")
        method_dir = output / method
        (method_dir / "edges").mkdir(parents=True)
        if config.save_aligned:
            (output / f"aligned_{method}").mkdir()
        started = time.perf_counter()
        records, edges, rounds, transforms, parents = [], [], [], {0: np.eye(3)}, {}
        setup_error = None
        backend = None
        try:
            backend = backend_factory(method, config)
            backend.synchronize()
            if config.warmup:
                image, scale = store.get(0)
                stable = propagated_mask(
                    registration_mask, np.eye(3), scale, image.shape[:2], config.graph_mask_erosion
                )
                backend.prepare_target(image, stable)
                for i in range(1, len(paths)):
                    if i not in store.errors:
                        try:
                            backend.match(store.get(i)[0])
                            backend.synchronize()
                        except Exception:
                            LOG.warning(
                                "Graph warmup failed; regular pair attempts will report errors",
                                exc_info=True,
                            )
                        break
            for phase in range(1, config.graph_rounds + 1):
                LOG.info("%s: masked graph round %s/%s", method, phase, config.graph_rounds)
                edges = build_masked_graph(
                    backend,
                    store,
                    registration_mask,
                    config,
                    pairs,
                    transforms,
                    method_dir,
                    phase,
                    records,
                    validator,
                )
                transforms, parents, refinement = _solve(edges, store, config)
                rounds.append(
                    {
                        "round": phase,
                        "connected_images": len(transforms) - 1,
                        "retained_edges": sum(e.active for e in edges),
                        "refinement": refinement,
                    }
                )
                write_json(method_dir / "rounds.json", rounds)
        except Exception as exc:
            setup_error = f"{type(exc).__name__}: {exc}"
            (method_dir / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
            LOG.exception("Graph workflow failed: %s", method)
        finally:
            del backend
            gc.collect()
            if "torch" in sys.modules and sys.modules["torch"].cuda.is_available():
                sys.modules["torch"].cuda.empty_cache()
        for node, path in enumerate(files, 1):
            folder = method_dir / _folder_name(path.relative_to(root))
            folder.mkdir()
            if setup_error:
                row = {
                    "status": "error",
                    "graph_status": "workflow_error",
                    "reason": setup_error,
                    **validation_defaults(config.validation),
                }
            else:
                row = _export(
                    node, path, folder, anchor, mask, transforms, edges, store, config, validator
                )
            row.update(
                image=path.relative_to(root).as_posix(),
                node_id=node,
                method=method,
                artifacts=folder.relative_to(output).as_posix(),
                initialization_parent=parents.get(node),
            )
            if config.save_aligned:
                _collect_aligned(row, folder, output, method)
            write_json(folder / "result.json", row)
            LOG.info(
                "%s | %s | %s | validation=%s %s",
                method,
                row["image"],
                row["status"],
                row["validation_status"],
                row["review_reason"],
            )
            rows.append(row)
            with (output / "results.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
        own = [row for row in rows if row["method"] == method]
        counts = {
            state: sum(r["status"] == state for r in own)
            for state in ("accepted", "rejected", "error")
        }
        summary[method] = {
            "attempted": len(files),
            **validation_summary(own),
            **counts,
            "acceptance_rate": counts["accepted"] / len(files),
            "unregistered": sum(r["graph_status"] == "unregistered" for r in own),
            "accepted_without_direct_anchor_link": sum(
                r["status"] == "accepted" and not r.get("direct_anchor_edge", False) for r in own
            ),
            "final_refinement_used": bool(rounds and rounds[-1]["refinement"]["used"]),
            "pair_attempts": len(records),
            "matching_seconds": sum(r.get("match_seconds") or 0 for r in records),
            "wall_seconds": time.perf_counter() - started,
            "rounds": rounds,
        }
        for record in records:
            record["used_in_final_graph"] = bool(
                not setup_error and record["round"] == len(rounds) and record.get("active", False)
            )
        graph = {
            "final_round": len(rounds),
            "nodes": [
                {
                    "id": i,
                    "image": str(path),
                    "anchor": i == 0,
                    "connected": i in transforms,
                    "to_anchor": transforms[i].tolist() if i in transforms else None,
                }
                for i, path in enumerate(paths)
            ],
            "components": components(len(paths), edges),
            "edges": records,
            "rounds": rounds,
        }
        write_json(method_dir / "graph.json", graph)
        # Rewrite finalized pair records to include cycle/global rejection decisions.
        with (method_dir / "pairs.jsonl").open("w", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record, allow_nan=False) + "\n")
        manifest["methods"][method] = summary[method]
        write_json(output / "manifest.json", manifest)
        _write_results(rows, output)
        write_json(output / "summary.json", summary)
    graph_plots(rows, output / "plots", config.methods)
    if config.validation:
        validation_plots(rows, output / "plots", config.methods, config)
    manifest["completed_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(output / "manifest.json", manifest)
    return summary
