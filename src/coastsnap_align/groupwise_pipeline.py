"""Separate one-mask ensemble registration: rough graph -> masked tracks -> consensus."""

import csv
import gc
import json
import logging
import sys
import time
import traceback
import warnings
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image

from .backends import backend_names, create_backend
from .backends.selection import select_target_keypoints
from .geometry import RegistrationRejected, estimate, project, validate_footprint, warp
from .graph_geometry import (
    Edge,
    components,
    edge_errors,
    initialize_graph,
    normalize,
    prune_triangle_cycles,
)
from .graph_pipeline import ImageStore, inside, scale_matrix
from .groupwise_geometry import build_tracks, canvas_transforms, group_pairs, refine_group
from .groupwise_validation import GroupValidation, in_seed_mask
from .images import original_points, points_in_mask, read_mask, read_rgb
from .metrics import spatial_coverage
from .pipeline import (
    _collect_aligned,
    _folder_name,
    discover,
    environment,
    fingerprint,
    write_json,
    write_review_report,
)
from .reporting import _pyplot, save_diagnostics, validation_plots
from .validation import validation_defaults, validation_summary

LOG = logging.getLogger(__name__)


def transferred_mask(node, poses, seed_mask, shape, scale=(1, 1), erosion=0):
    """The annotation image is free to move; only RELATIVE poses transfer its mask."""
    matrix = np.linalg.inv(scale_matrix(scale)) @ np.linalg.inv(poses[node]) @ poses[0]
    h, w = shape
    mask = cv2.warpPerspective(seed_mask.astype(np.uint8), matrix, (w, h), flags=cv2.INTER_NEAREST)
    if erosion:
        mask = cv2.erode(
            mask,
            np.ones((2 * erosion + 1,) * 2, np.uint8),
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
    return mask.astype(bool)


def measure_pairs(
    backend, store, pairs, seed_mask, poses, validator, config, method_dir, phase, records
):
    edges, prepared = [], None
    for target, source in pairs:
        if poses is not None and (source not in poses or target not in poses):
            continue  # Cannot transfer the one mask to a disconnected component.
        row = {
            "phase": phase,
            "source_id": source,
            "target_id": target,
            "status": "error",
            "reason": "",
            "match_seconds": None,
        }
        try:
            target_image, target_scale = store.get(target)
            source_image, source_scale = store.get(source)
            if prepared != target:
                mask = (
                    np.ones(target_image.shape[:2], bool)
                    if poses is None
                    else transferred_mask(
                        target,
                        poses,
                        seed_mask,
                        target_image.shape[:2],
                        target_scale,
                        config.group_mask_erosion,
                    )
                )
                mask = validator.training_mask(target, mask, target_scale)
                if not mask.any():
                    raise RegistrationRejected("Automatically transferred training mask is empty")
                backend.prepare_target(target_image, mask)
                backend.synchronize()
                prepared = target
            backend.synchronize()
            begin = time.perf_counter()
            matches = backend.match(source_image)
            backend.synchronize()
            row["match_seconds"] = time.perf_counter() - begin
            matches.validate()
            src, dst = (
                original_points(matches.source, source_scale),
                original_points(matches.target, target_scale),
            )
            keep = (
                inside(src, store.shapes[source])
                & inside(dst, store.shapes[target])
                & points_in_mask(matches.target, mask)
                & np.isfinite(matches.scores)
                & validator.eligible(source, src)
                & validator.eligible(target, dst)
            )
            if poses is not None:
                keep &= in_seed_mask(source, src, poses, seed_mask) & in_seed_mask(
                    target, dst, poses, seed_mask
                )
            src, dst, scores = src[keep], dst[keep], matches.scores[keep]
            row.update(raw_matches=len(keep), matches=len(src), backend_metadata=matches.metadata)
            matrix, inliers = estimate(src, dst, config)
            validate_footprint(matrix, store.shapes[source])
            error = np.linalg.norm(project(src, matrix) - dst, axis=1)
            target_points = (dst + 0.5) / target_scale - 0.5
            coverage = spatial_coverage(target_points[inliers], mask)
            working = (
                np.linalg.inv(scale_matrix(target_scale)) @ matrix @ scale_matrix(source_scale)
            )
            support = (
                cv2.warpPerspective(
                    np.ones(source_image.shape[:2], np.uint8),
                    working,
                    (mask.shape[1], mask.shape[0]),
                    flags=cv2.INTER_NEAREST,
                )
                != 0
            )
            overlap = float(np.count_nonzero(mask & support) / mask.sum())
            row.update(
                inliers=int(inliers.sum()),
                inlier_ratio=float(inliers.mean()),
                coverage=coverage,
                overlap=overlap,
                median_error_target_px=float(np.median(error[inliers])),
            )
            reasons = []
            if row["inliers"] < config.min_inliers or row["inlier_ratio"] < config.min_inlier_ratio:
                reasons.append("Insufficient robust pair support")
            if row["median_error_target_px"] > config.max_median_error:
                reasons.append("Large pairwise fit residual")
            if coverage < config.min_coverage or overlap < config.min_overlap:
                reasons.append("Insufficient pair coverage/overlap")
            if reasons:
                raise RegistrationRejected("; ".join(reasons))
            indices = np.flatnonzero(inliers)
            selected = select_target_keypoints(
                target_points[indices], scores[indices], mask, config.group_max_points, 8
            )
            indices = indices[selected]
            quality = (
                row["inliers"]
                * row["inlier_ratio"]
                * coverage
                / (1 + row["median_error_target_px"])
            )
            row.update(status="accepted", quality=quality, optimization_points=len(indices))
            edge = Edge(source, target, src[indices], dst[indices], normalize(matrix), quality, row)
            edges.append(edge)
            artifact = f"edges/{phase}_{source:06d}_{target:06d}.npz"
            np.savez_compressed(
                method_dir / artifact,
                source=edge.source_points,
                target=edge.target_points,
                source_to_target=edge.matrix,
            )
            row["correspondences"] = artifact
        except RegistrationRejected as exc:
            row.update(status="rejected", reason=str(exc))
        except Exception as exc:
            prepared = None
            row.update(status="error", reason=f"{type(exc).__name__}: {exc}")
            (method_dir / "edges" / f"{phase}_{source:06d}_{target:06d}_error.txt").write_text(
                traceback.format_exc(), encoding="utf-8"
            )
            LOG.exception("Groupwise pair failed")
        records.append(row)
        with (method_dir / "pairs.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        LOG.info("%s: %s -> %s: %s", phase, source, target, row["status"])
    return edges


def solve_group(edges, shapes, config):
    provisional, _ = initialize_graph(edges, shapes=shapes)
    diagonal = float(np.median([np.hypot(*shapes[i]) for i in provisional]))
    threshold = config.group_cycle_threshold * np.hypot(*shapes[0]) / diagonal
    prune_triangle_cycles(edges, shapes, threshold)
    attempts = []
    while True:
        # Identity here is ONLY a provisional tree coordinate choice. The joint
        # solver includes all poses, including node zero, in its parameter vector.
        initial, _ = initialize_graph(edges, shapes=shapes)
        tracks, track_info = build_tracks(
            edges, config.group_track_radius, config.group_min_track_views, config.group_max_tracks
        )
        poses, tracks, landmarks, info = refine_group(tracks, initial, shapes, config)
        if poses:
            diagonal = float(np.median([np.hypot(*shapes[i]) for i in poses]))
        info["track_building"] = track_info
        attempts.append(info)
        removed = 0
        for edge in edges:
            active = edge.active and edge.source in poses and edge.target in poses
            if active:
                value = (
                    float(np.median(edge_errors(edge, poses, shapes)))
                    * diagonal
                    / np.hypot(*shapes[0])
                )
                edge.record["ensemble_transfer_median_px"] = value if np.isfinite(value) else None
                if not np.isfinite(value) or value > config.group_cycle_threshold:
                    edge.active = False
                    edge.record.update(
                        status="global_rejected", reason="Inconsistent with ensemble solution"
                    )
                    removed += 1
            edge.record["active"] = bool(active and edge.active)
        if not removed:
            return poses, tracks, landmarks, {**info, "pruning_attempts": attempts[:-1]}


def save_tracks(path, tracks, landmarks=None):
    ids, nodes, points = [], [], []
    for index, track in enumerate(tracks):
        for node, point in track.observations.items():
            ids.append(index)
            nodes.append(node)
            points.append(point)
    values = dict(
        track_ids=np.array(ids, int),
        node_ids=np.array(nodes, int),
        points=np.array(points).reshape(-1, 2),
    )
    if landmarks is not None:
        values["landmarks"] = np.array([landmarks[i] for i in range(len(tracks))])
    np.savez_compressed(path, **values)


def export_image(
    node,
    path,
    folder,
    poses,
    canvas,
    diagonal,
    seed_mask,
    tracks,
    landmarks,
    stable_validation,
    validator,
    store,
    reference,
    consensus_mask,
    refined,
    config,
):
    row = {
        "status": "rejected",
        "group_status": "unregistered",
        "reason": "No supported group solution in the component containing the manual mask",
        **validation_defaults(config.validation),
    }
    if node in store.errors:
        return {
            **row,
            "status": "error",
            "group_status": "read_error",
            "reason": store.errors[node],
        }
    if node not in poses:
        return row
    try:
        source = read_rgb(path)
        validate_footprint(poses[node], store.shapes[node])
        aligned, valid = warp(source, poses[node], canvas)
        native_mask = transferred_mask(node, poses, seed_mask, source.shape[:2])
        src, dst = [], []
        for k, track in enumerate(tracks):
            if node in track.observations:
                src.append(track.observations[node])
                dst.append(landmarks[k])
        src, dst = np.array(src).reshape(-1, 2), np.array(dst).reshape(-1, 2)
        native_error = np.linalg.norm(project(dst, np.linalg.inv(poses[node])) - src, axis=1)
        errors = native_error * diagonal / np.hypot(*source.shape[:2])
        finite = bool(len(errors) and np.isfinite(errors).all())
        overlap = float(np.count_nonzero(valid & consensus_mask) / max(1, consensus_mask.sum()))
        coverage = spatial_coverage(src, native_mask) if native_mask.any() else 0.0
        reasons = []
        if (
            not len(errors)
            or not np.isfinite(errors).all()
            or np.median(errors) > config.group_cycle_threshold
        ):
            reasons.append("Insufficient or inconsistent shared-landmark support")
        if overlap < config.min_overlap or coverage < config.min_coverage:
            reasons.append("Insufficient transferred-mask overlap/coverage")
        row.update(
            status="rejected" if reasons else "accepted",
            group_status="quality_rejected" if reasons else "registered",
            reason="; ".join(reasons),
            training_tracks=len(src),
            training_error_median_px=float(np.median(errors)) if finite else None,
            training_error_p95_px=float(np.percentile(errors, 95)) if finite else None,
            mask_overlap_fraction=overlap,
            inlier_mask_coverage_fraction=coverage,
            source_to_consensus=poses[node].tolist(),
            consensus_refinement_used=refined,
        )
        if config.validation:
            row.update(
                validator.assess(node, poses, stable_validation, native_mask, diagonal, folder)
            )
        if not refined:
            row.update(
                review_required=True,
                review_reason="; ".join(
                    filter(
                        None,
                        [
                            row["review_reason"],
                            "Joint group refinement did not converge; provisional consensus retained",
                        ],
                    )
                ),
            )
        np.savez_compressed(
            folder / "matches.npz",
            source=src,
            target=dst,
            error_px=errors,
            source_to_consensus=poses[node],
        )
        if config.save_aligned:
            Image.fromarray(aligned).save(
                folder
                / ("aligned.png" if row["status"] == "accepted" else "rejected_candidate.png")
            )
            Image.fromarray(valid.astype(np.uint8) * 255).save(folder / "valid_pixels.png")
            Image.fromarray(native_mask.astype(np.uint8) * 255).save(folder / "propagated_mask.png")
        if config.save_diagnostics:
            save_diagnostics(
                folder,
                source,
                reference,
                aligned,
                valid,
                src,
                dst,
                np.ones(len(src), bool),
                consensus_mask,
            )
    except Exception as exc:
        row.update(
            status="error", group_status="export_error", reason=f"{type(exc).__name__}: {exc}"
        )
        (folder / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        LOG.exception("Group export failed")
    return row


def write_tables(rows, output):
    with (output / "results.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    columns = sorted(set().union(*(r.keys() for r in rows)) - {"source_to_consensus"})
    with (output / "results.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    write_review_report(rows, output)


def preview(paths, poses, canvas, method_dir):
    """Bounded thumbnail median for inspection only; never used as a target."""
    h, w = canvas
    scale = min(1, 800 / max(h, w))
    wh = (max(1, round(w * scale)), max(1, round(h * scale)))
    frame = np.array(
        [[wh[0] / w, 0, (wh[0] / w - 1) / 2], [0, wh[1] / h, (wh[1] / h - 1) / 2], [0, 0, 1.0]]
    )
    nodes = sorted(poses)
    selected = [nodes[i] for i in np.linspace(0, len(nodes) - 1, min(9, len(nodes)), dtype=int)]
    images = []
    for node in selected:
        aligned, valid = warp(read_rgb(paths[node]), frame @ poses[node], (wh[1], wh[0]))
        values = aligned.astype(np.float32)
        values[~valid] = np.nan
        images.append(values)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        median = np.nanmedian(images, axis=0)
    Image.fromarray(np.nan_to_num(median).astype(np.uint8)).save(
        method_dir / "consensus_preview.png"
    )
    write_json(
        method_dir / "consensus_preview.json",
        {
            "canvas_shape": canvas,
            "preview_size": wh,
            "sampled_nodes": selected,
            "used_for_registration": False,
        },
    )


def plots(rows, output, methods, config):
    output.mkdir(exist_ok=True)
    plt = _pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    bottom = np.zeros(len(methods))
    for state in ("accepted", "rejected", "error"):
        counts = [sum(r["method"] == m and r["status"] == state for r in rows) for m in methods]
        axes[0].bar(methods, counts, bottom=bottom, label=state)
        bottom += counts
    axes[0].legend()
    axes[0].set_title("Groupwise fit outcomes (includes mask photograph)")
    for method in methods:
        own = [r for r in rows if r["method"] == method]
        indices = [i for i, r in enumerate(own) if r.get("training_error_median_px") is not None]
        axes[1].plot(
            indices, [own[i]["training_error_median_px"] for i in indices], ".", label=method
        )
    axes[1].set_title("Shared-landmark fit (median-image px)")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(output / "groupwise.png", dpi=150)
    plt.close(fig)
    if config.validation:
        validation_plots(rows, output, methods, config, pixel_label="median-image px")


def run_groupwise(config, backend_factory=None):
    config.validate()
    started_utc = datetime.now(timezone.utc).isoformat()
    if backend_factory is None:
        unknown = set(config.methods) - set(backend_names())
        if unknown:
            raise ValueError(f"Unknown methods: {', '.join(sorted(unknown))}")
        backend_factory = create_backend
    seed_path, mask_path, root, output, sources = discover(config)
    if len(sources) < 2:
        raise ValueError(
            "Groupwise registration needs at least three photographs including mask_reference"
        )
    paths = [seed_path, *sources]
    seed_image = read_rgb(seed_path)
    seed_mask = read_mask(mask_path, seed_image.shape[:2])
    store = ImageStore(
        paths,
        SimpleNamespace(
            max_image_size=config.max_image_size, graph_cache_images=config.group_cache_images
        ),
    )
    pairs = group_pairs(len(paths), config.group_neighbors, config.group_keyframes)
    validator = GroupValidation(paths, store.shapes, pairs, seed_mask, config)
    output.mkdir(parents=True, exist_ok=True)
    Image.fromarray(seed_image).save(output / "mask_reference.png")
    Image.fromarray(seed_mask.astype(np.uint8) * 255).save(output / "manual_mask.png")
    save_tracks(output / "reserved_validation_tracks.npz", validator.tracks)
    manifest = {
        "workflow": "one_mask_groupwise_consensus",
        "started_utc": started_utc,
        "config": config.to_dict(),
        "environment": environment(),
        "validation": validator.meta,
        "mask_reference": fingerprint(seed_path),
        "mask": fingerprint(mask_path),
        "images": [],
        "candidate_pairs": len(pairs),
        "methods": {},
        "frame": "virtual ensemble frame; no image pose is fixed during joint optimization",
    }
    for path in paths:
        try:
            manifest["images"].append(fingerprint(path))
        except OSError as exc:
            manifest["images"].append({"path": str(path), "read_error": str(exc)})
    write_json(output / "manifest.json", manifest)
    rows, summary = [], {}
    for method in config.methods:
        if not method.replace("_", "").replace("-", "").isalnum():
            raise ValueError("Invalid backend name")
        method_dir = output / method
        (method_dir / "edges").mkdir(parents=True)
        if config.save_aligned:
            (output / f"aligned_{method}").mkdir()
        records, stages, poses, tracks, landmarks, stable = [], [], {}, [], {}, []
        edges, canvas, diagonal = [], seed_image.shape[:2], float(np.hypot(*seed_image.shape[:2]))
        failure, backend = None, None
        begin = time.perf_counter()
        try:
            backend = backend_factory(method, config)
            if config.warmup:
                image, scale = store.get(0)
                allowed = validator.training_mask(0, np.ones(image.shape[:2], bool), scale)
                backend.prepare_target(image, allowed)
                for node in range(1, len(paths)):
                    if node not in store.errors:
                        try:
                            backend.match(store.get(node)[0])
                            backend.synchronize()
                        except Exception:
                            LOG.warning("Group warmup failed", exc_info=True)
                        break
            edges = measure_pairs(
                backend,
                store,
                pairs,
                seed_mask,
                None,
                validator,
                config,
                method_dir,
                "coarse",
                records,
            )
            poses, tracks, landmarks, info = solve_group(edges, store.shapes, config)
            stages.append({"phase": "coarse", "connected_images": len(poses), "refinement": info})
            write_json(method_dir / "rounds.json", stages)
            if not poses:
                raise RegistrationRejected(info.get("reason", "No supported rough group"))
            stable = validator.stable_tracks(poses)  # Freeze eligibility; no final-error censoring.
            for phase in range(1, config.group_rounds + 1):
                edges = measure_pairs(
                    backend,
                    store,
                    pairs,
                    seed_mask,
                    poses,
                    validator,
                    config,
                    method_dir,
                    f"masked_{phase}",
                    records,
                )
                poses, tracks, landmarks, info = solve_group(edges, store.shapes, config)
                stages.append(
                    {"phase": f"masked_{phase}", "connected_images": len(poses), "refinement": info}
                )
                write_json(method_dir / "rounds.json", stages)
                if not poses:
                    raise RegistrationRejected(info.get("reason", "No supported masked group"))
            normalized_poses = poses
            poses, canvas, diagonal = canvas_transforms(
                normalized_poses, store.shapes, config.group_max_canvas_pixels
            )
            # Shared landmarks follow exactly the same virtual-to-pixel frame change.
            change = poses[0] @ np.linalg.inv(normalized_poses[0])
            landmarks = {k: project([point], change)[0] for k, point in landmarks.items()}
            save_tracks(method_dir / "training_tracks.npz", tracks, landmarks)
            save_tracks(method_dir / "validation_tracks.npz", stable)
        except RegistrationRejected as exc:
            failure = ("rejected", str(exc))
        except Exception as exc:
            failure = ("error", f"{type(exc).__name__}: {exc}")
            (method_dir / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
            LOG.exception("Groupwise workflow failed: %s", method)
        finally:
            del backend
            gc.collect()
            if "torch" in sys.modules and sys.modules["torch"].cuda.is_available():
                sys.modules["torch"].cuda.empty_cache()
        reference, consensus_mask = None, None
        if not failure:
            reference, _ = warp(seed_image, poses[0], canvas)
            consensus_mask = cv2.warpPerspective(
                seed_mask.astype(np.uint8),
                poses[0],
                (canvas[1], canvas[0]),
                flags=cv2.INTER_NEAREST,
            ).astype(bool)
            if not consensus_mask.any():
                failure = ("rejected", "Transferred mask lies outside the consensus canvas")
            else:
                Image.fromarray(reference).save(method_dir / "mask_reference_aligned.png")
                Image.fromarray(consensus_mask.astype(np.uint8) * 255).save(
                    method_dir / "consensus_mask.png"
                )
        for node, path in enumerate(paths):
            relative = path.as_posix() if node == 0 else path.relative_to(root).as_posix()
            folder = method_dir / _folder_name(Path(relative))
            folder.mkdir()
            if failure:
                row = {
                    "status": failure[0],
                    "group_status": "workflow_failure",
                    "reason": failure[1],
                    **validation_defaults(config.validation),
                }
                if node in store.errors:
                    row.update(status="error", group_status="read_error", reason=store.errors[node])
            else:
                row = export_image(
                    node,
                    path,
                    folder,
                    poses,
                    canvas,
                    diagonal,
                    seed_mask,
                    tracks,
                    landmarks,
                    stable,
                    validator,
                    store,
                    reference,
                    consensus_mask,
                    stages[-1]["refinement"]["used"],
                    config,
                )
            row.update(
                method=method,
                image=relative,
                node_id=node,
                is_mask_reference=node == 0,
                artifacts=folder.relative_to(output).as_posix(),
            )
            if config.save_aligned:
                _collect_aligned(row, folder, output, method)
            write_json(folder / "result.json", row)
            rows.append(row)
            with (output / "results.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
            LOG.info(
                "%s | %s | %s | validation=%s",
                method,
                relative,
                row["status"],
                row["validation_status"],
            )
        own = [r for r in rows if r["method"] == method]
        summary[method] = {
            "attempted": len(paths),
            **{
                state: sum(r["status"] == state for r in own)
                for state in ("accepted", "rejected", "error")
            },
            **validation_summary(own),
            "acceptance_rate": sum(r["status"] == "accepted" for r in own) / len(paths),
            "pair_attempts": len(records),
            "matching_seconds": sum(r.get("match_seconds") or 0 for r in records),
            "wall_seconds": time.perf_counter() - begin,
            "includes_mask_reference": True,
            "stages": stages,
        }
        for record in records:
            record["used_in_final_graph"] = bool(
                not failure and record["phase"] == stages[-1]["phase"] and record.get("active")
            )
        write_json(
            method_dir / "group.json",
            {
                "nodes": [
                    {
                        "id": i,
                        "image": str(path),
                        "connected": i in poses and not failure,
                        "source_to_consensus": poses[i].tolist()
                        if i in poses and not failure
                        else None,
                    }
                    for i, path in enumerate(paths)
                ],
                "components": components(len(paths), edges),
                "canvas_shape": canvas,
                "fixed_image": None,
                "mask_reference_node": 0,
                "stages": stages,
                "edges": records,
            },
        )
        with (method_dir / "pairs.jsonl").open("w", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record, allow_nan=False) + "\n")
        if not failure:
            preview(paths, poses, canvas, method_dir)
        manifest["methods"][method] = summary[method]
        write_json(output / "manifest.json", manifest)
        write_tables(rows, output)
        write_json(output / "summary.json", summary)
    plots(rows, output / "plots", config.methods, config)
    manifest["completed_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(output / "manifest.json", manifest)
    return summary
