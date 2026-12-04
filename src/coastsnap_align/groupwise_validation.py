"""Descriptor-only, multi-image holdout tracks for the ensemble workflow."""

import logging
import time

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .backends.selection import select_target_keypoints
from .geometry import project
from .graph_geometry import Edge
from .groupwise_geometry import Track, build_tracks
from .images import original_points, points_in_mask, read_rgb, resize_for_matching
from .metrics import spatial_coverage

LOG = logging.getLogger(__name__)


def in_seed_mask(node, points, poses, seed_mask):
    return points_in_mask(project(points, np.linalg.inv(poses[0]) @ poses[node]), seed_mask)


class GroupValidation:
    """Raw SIFT tracks are reserved before ANY fitting, shared by both methods.

    Stable-land membership is frozen after each method's rough mask transfer.
    Eligibility uses only the mask, never a residual cutoff. Scoring predicts
    each held-out observation from other images, excluding the image scored.
    """

    def __init__(self, paths, shapes, pairs, seed_mask, config):
        self.config, self.shapes, self.seed_mask = config, shapes, seed_mask
        self.tracks, self.trees, self.error = [], {}, ""
        self.meta = {
            "enabled": config.validation,
            "method": "reserved_sift_multiview_leave_one_image_out",
        }
        if not config.validation:
            return
        begin = time.perf_counter()
        try:
            detector = cv2.SIFT_create(nfeatures=config.validation_max_keypoints)
            features = {}
            for node, path in enumerate(paths):
                if node not in shapes:
                    continue
                try:
                    image, scale = resize_for_matching(
                        read_rgb(path), config.validation_max_image_size
                    )
                    mask = seed_mask if node == 0 else None
                    small_mask = (
                        None
                        if mask is None
                        else cv2.resize(
                            mask.astype(np.uint8) * 255,
                            (image.shape[1], image.shape[0]),
                            interpolation=cv2.INTER_NEAREST,
                        )
                    )
                    keypoints, descriptors = detector.detectAndCompute(
                        cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), small_mask
                    )
                    if descriptors is None or len(descriptors) < 2:
                        continue
                    points = original_points(np.array([k.pt for k in keypoints]), scale)
                    scores = np.array([k.response for k in keypoints])
                    if mask is not None:
                        keep = points_in_mask(points, mask)
                        points, scores, descriptors = points[keep], scores[keep], descriptors[keep]
                    if len(points) < 2:
                        continue
                    _, unique = np.unique(np.rint(points).astype(int), axis=0, return_index=True)
                    unique = np.sort(unique)
                    area = seed_mask if node == 0 else np.ones(shapes[node], bool)
                    selected = unique[
                        select_target_keypoints(
                            points[unique],
                            scores[unique],
                            area,
                            config.validation_max_points * 2,
                            8,
                        )
                    ]
                    features[node] = (points, descriptors, selected)
                except Exception:
                    LOG.warning(
                        "Could not prepare group validation features: %s", path, exc_info=True
                    )
                LOG.info("Group validation features %s/%s", node + 1, len(paths))
            matcher, edges = cv2.BFMatcher(cv2.NORM_L2), []
            for index, (a, b) in enumerate(pairs, 1):
                if a not in features or b not in features:
                    continue
                pa, da, selected = features[a]
                pb, db, _ = features[b]
                # Only selected queries are searched, but ambiguity is measured against
                # the full opposite descriptor pool. Reverse search uses the full pool too.
                matches = matcher.knnMatch(da[selected], db, k=2)
                candidates = [
                    (int(selected[pair[0].queryIdx]), pair[0].trainIdx)
                    for pair in matches
                    if len(pair) == 2
                    and pair[0].distance < config.validation_ratio * pair[1].distance
                ]
                if not candidates:
                    continue
                back_ids = sorted({j for _, j in candidates})
                reverse = matcher.knnMatch(db[back_ids], da, k=2)
                back = {
                    back_ids[pair[0].queryIdx]: pair[0].trainIdx
                    for pair in reverse
                    if len(pair) == 2
                    and pair[0].distance < config.validation_ratio * pair[1].distance
                }
                accepted = [(i, j) for i, j in candidates if back.get(j) == i]
                if accepted:
                    i, j = np.array(accepted).T
                    edges.append(Edge(a, b, pa[i], pb[j], np.eye(3), 1.0))
                LOG.info("Group validation pair %s/%s", index, len(pairs))
            tracks, info = build_tracks(edges, 0.75, min_views=3)
            counts = {}
            for track in tracks:
                if any(
                    counts.get(node, 0) >= config.validation_max_points
                    for node in track.observations
                ):
                    continue
                self.tracks.append(track)
                for node in track.observations:
                    counts[node] = counts.get(node, 0) + 1
            for node in shapes:
                points = [t.observations[node] for t in self.tracks if node in t.observations]
                if points:
                    self.trees[node] = cKDTree(points)
            self.meta.update(
                raw_tracks=len(self.tracks),
                reserved_observations=sum(counts.values()),
                merge_conflicts=info["merge_conflicts"],
            )
        except Exception as exc:
            self.error = f"Group validation preparation: {type(exc).__name__}: {exc}"
            self.tracks, self.trees = [], {}
            LOG.exception("Group validation preparation failed")
        self.meta.update(error=self.error or None, setup_seconds=time.perf_counter() - begin)

    def eligible(self, node, points):
        keep = np.isfinite(points).all(axis=1)
        if node in self.trees:
            finite = keep.copy()
            keep[finite] &= (
                self.trees[node].query(points[finite])[0] > self.config.validation_exclusion_radius
            )
        return keep

    def training_mask(self, node, mask, scale):
        if node not in self.trees:
            return mask
        result = mask.astype(np.uint8).copy()
        axes = tuple(
            (np.ceil(self.config.validation_exclusion_radius / scale).astype(int) + 1).tolist()
        )
        for point in (self.trees[node].data + 0.5) / scale - 0.5:
            cv2.ellipse(result, tuple(np.rint(point).astype(int).tolist()), axes, 0, 0, 360, 0, -1)
        return result.astype(bool)

    def stable_tracks(self, poses):
        stable = []
        for track in self.tracks:
            observations = {
                node: point
                for node, point in track.observations.items()
                if node in poses and in_seed_mask(node, [point], poses, self.seed_mask)[0]
            }
            if len(observations) >= 3:
                stable.append(Track(observations))
        return stable

    def assess(self, node, poses, tracks, native_mask, diagonal, folder):
        source, predicted, ids = [], [], []
        for index, track in enumerate(tracks):
            if node not in track.observations:
                continue
            others = [
                project([point], poses[other])[0]
                for other, point in track.observations.items()
                if other != node and other in poses
            ]
            if len(others) < 2:
                continue
            estimate = np.median(others, axis=0)
            predicted.append(project([estimate], np.linalg.inv(poses[node]))[0])
            source.append(track.observations[node])
            ids.append(index)
        src, dst = np.array(source).reshape(-1, 2), np.array(predicted).reshape(-1, 2)
        native_errors = np.linalg.norm(src - dst, axis=1)
        errors = native_errors * diagonal / np.hypot(*self.shapes[node])
        finite = bool(np.isfinite(errors).all())
        median = float(np.median(errors)) if len(errors) and finite else None
        p95 = float(np.percentile(errors, 95)) if len(errors) and finite else None
        coverage = spatial_coverage(src, native_mask) if native_mask.any() else 0.0
        reasons, status = [], "passed"
        if self.error:
            reasons.append(self.error)
            status = "error"
        elif (
            len(src) < self.config.validation_min_matches
            or coverage < self.config.validation_min_coverage
        ):
            status = "insufficient"
            reasons.append(
                f"Insufficient held-out multi-view support: {len(src)} tracks, coverage {coverage:.3g}"
            )
        if not finite:
            reasons.append("Non-finite leave-one-image-out prediction")
        if median is not None and median > self.config.validation_max_median_error:
            reasons.append(
                f"Validation median {median:.3g} exceeds {self.config.validation_max_median_error:g}"
            )
        if p95 is not None and p95 > self.config.validation_max_p95_error:
            reasons.append(
                f"Validation p95 {p95:.3g} exceeds {self.config.validation_max_p95_error:g}"
            )
        if reasons and status == "passed":
            status = "review"
        np.savez_compressed(
            folder / "validation_matches.npz",
            source=src,
            predicted_source=dst,
            error_px=errors,
            native_error_px=native_errors,
            track_ids=ids,
        )
        return {
            "validation_status": status,
            "review_required": bool(reasons),
            "review_reason": "; ".join(reasons),
            "validation_method": self.meta["method"],
            "validation_matches": len(src),
            "validation_coverage_fraction": coverage,
            "validation_error_median_px": median,
            "validation_error_p95_px": p95,
            "validation_error_units": "median-image-diagonal equivalent original pixels",
            "validation_error_median_native_px": float(np.median(native_errors))
            if len(errors) and finite
            else None,
            "validation_error_p95_native_px": float(np.percentile(native_errors, 95))
            if len(errors) and finite
            else None,
        }
