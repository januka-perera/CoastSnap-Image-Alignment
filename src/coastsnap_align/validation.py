"""Reserved SIFT observations for post-fit QC, never used to estimate a transform."""

import logging
import time
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from .backends.selection import select_target_keypoints
from .geometry import project
from .images import original_points, points_in_mask, read_rgb, resize_for_matching
from .metrics import spatial_coverage

LOG = logging.getLogger(__name__)


def validation_defaults(enabled):
    return {
        "validation_status": "not_run" if enabled else "disabled",
        "review_required": False,
        "review_reason": "",
        "validation_matches": 0,
        "validation_coverage_fraction": None,
        "validation_error_median_px": None,
        "validation_error_p95_px": None,
    }


@dataclass
class Observations:
    source: np.ndarray
    target: np.ndarray
    error: str = ""

    def __post_init__(self):
        self.tree = cKDTree(self.source) if len(self.source) else None


class IndependentValidation:
    """Same descriptor-only matches for every method, cached without source images.

    Anchor observations are reserved before matching. Each source's validation
    observations are determined before that image can enter any geometric fit.
    Nearby locations are excluded on both endpoints, across all graph rounds.
    Neural descriptors can still see image context: this is held-out geometric
    evidence, not statistical independence or ground-truth accuracy.
    """

    def __init__(self, anchor, mask, config):
        self.config, self.mask, self.cache = config, mask, {}
        self.anchor_points = np.empty((0, 2))
        self.descriptors, self.reserved = None, np.empty(0, int)
        self.error = ""
        try:
            self.detector = cv2.SIFT_create(nfeatures=config.validation_max_keypoints)
            points, descriptors, responses = self._features(anchor, mask)
            # SIFT may report several orientations at one physical location.
            _, unique = np.unique(np.rint(points).astype(int), axis=0, return_index=True)
            unique = np.sort(unique)
            selected = select_target_keypoints(
                points[unique], responses[unique], mask, config.validation_max_points, 8
            )
            self.anchor_points, self.descriptors = points, descriptors
            self.reserved = unique[selected]
        except Exception as exc:
            self.error = f"Validation target: {type(exc).__name__}: {exc}"
        self.anchor_tree = (
            cKDTree(self.anchor_points[self.reserved]) if len(self.reserved) else None
        )

    def _features(self, image, mask=None):
        small, scale = resize_for_matching(image, self.config.validation_max_image_size)
        working_mask = None
        if mask is not None:
            working_mask = cv2.resize(
                mask.astype(np.uint8) * 255,
                (small.shape[1], small.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
        keypoints, descriptors = self.detector.detectAndCompute(
            cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), working_mask
        )
        points = original_points(np.array([k.pt for k in keypoints]).reshape(-1, 2), scale)
        responses = np.array([k.response for k in keypoints])
        if mask is not None:
            keep = points_in_mask(points, mask)
            points, responses = points[keep], responses[keep]
            if descriptors is not None:
                descriptors = descriptors[keep]
        return points, descriptors, responses

    def observations(self, key, image):
        if key not in self.cache:
            empty = np.empty((0, 2))
            observation = Observations(empty, empty, self.error)
            if not self.error and self.descriptors is not None and len(self.descriptors) >= 2:
                try:
                    if callable(image):
                        image = image()
                    source, descriptors, _ = self._features(image)
                    if descriptors is not None and len(descriptors) >= 2:
                        matcher = cv2.BFMatcher(cv2.NORM_L2)

                        def ratio_matches(first, second):
                            return {
                                pair[0].queryIdx: pair[0].trainIdx
                                for pair in matcher.knnMatch(first, second, k=2)
                                if len(pair) == 2
                                and pair[0].distance
                                < self.config.validation_ratio * pair[1].distance
                            }

                        forward = ratio_matches(descriptors, self.descriptors)
                        reverse = ratio_matches(self.descriptors, descriptors)
                        reserved = set(self.reserved.tolist())
                        pairs = [
                            (s, t)
                            for s, t in forward.items()
                            if t in reserved and reverse.get(t) == s
                        ]
                        if pairs:
                            a, b = np.array(pairs).T
                            observation = Observations(source[a], self.anchor_points[b])
                except Exception as exc:
                    observation.error = f"Validation source: {type(exc).__name__}: {exc}"
            self.cache[key] = observation
        return self.cache[key]

    def save_reference(self, output, training_mask):
        Image.fromarray(training_mask.astype(np.uint8) * 255).save(output / "registration_mask.png")
        np.savez_compressed(
            output / "validation_target.npz", target=self.anchor_points[self.reserved]
        )

    def eligible(self, key, points, image=None, *, anchor=False):
        tree = self.anchor_tree if anchor else self.observations(key, image).tree
        finite = np.isfinite(points).all(axis=1)
        keep = finite.copy()
        if tree is not None:
            keep[finite] = tree.query(points[finite])[0] > self.config.validation_exclusion_radius
        return keep

    def training_mask(self, key, mask, scale, image=None, *, anchor=False):
        """Conservative working mask; final original-coordinate exclusion is exact."""
        points = (
            self.anchor_points[self.reserved] if anchor else self.observations(key, image).source
        )
        allowed = mask.astype(np.uint8).copy()
        axes = tuple(
            (
                np.ceil(self.config.validation_exclusion_radius / np.asarray(scale)).astype(int) + 1
            ).tolist()
        )
        for point in (points + 0.5) / scale - 0.5:
            cv2.ellipse(allowed, tuple(np.rint(point).astype(int).tolist()), axes, 0, 0, 360, 0, -1)
        return allowed.astype(bool)

    def assess(self, key, image, matrix, folder):
        observation = self.observations(key, image)
        src, dst = observation.source, observation.target
        errors = np.linalg.norm(project(src, matrix) - dst, axis=1)
        finite = bool(np.isfinite(errors).all())
        median = float(np.median(errors)) if len(errors) and finite else None
        p95 = float(np.percentile(errors, 95)) if len(errors) and finite else None
        coverage = spatial_coverage(dst, self.mask)
        reasons = []
        state = "passed"
        if observation.error:
            state = "error"
            reasons.append(observation.error)
        elif (
            len(src) < self.config.validation_min_matches
            or coverage < self.config.validation_min_coverage
        ):
            state = "insufficient"
            reasons.append(
                f"Insufficient validation support: {len(src)} matches, coverage {coverage:.3g}"
            )
        if not finite:
            reasons.append("Non-finite projected validation observations")
        if median is not None and median > self.config.validation_max_median_error:
            reasons.append(
                f"Validation median {median:.3g} px exceeds {self.config.validation_max_median_error:g}"
            )
        if p95 is not None and p95 > self.config.validation_max_p95_error:
            reasons.append(
                f"Validation p95 {p95:.3g} px exceeds {self.config.validation_max_p95_error:g}"
            )
        if reasons and state == "passed":
            state = "review"
        np.savez_compressed(
            folder / "validation_matches.npz", source=src, target=dst, error_px=errors
        )
        return {
            "validation_method": "sift_mutual_ratio_reserved",
            "validation_status": state,
            "review_required": bool(reasons),
            "review_reason": "; ".join(reasons),
            "validation_matches": len(src),
            "validation_coverage_fraction": coverage,
            "validation_error_median_px": median,
            "validation_error_p95_px": p95,
        }


def validation_summary(rows):
    return {
        "review_required": sum(bool(r.get("review_required")) for r in rows),
        "validation_passed": sum(r.get("validation_status") == "passed" for r in rows),
        "validation_insufficient": sum(r.get("validation_status") == "insufficient" for r in rows),
        "validation_errors": sum(r.get("validation_status") == "error" for r in rows),
    }


def prepare_validation(anchor, mask, config, paths):
    """Reserve all observations before either method starts, sharing setup cost."""
    if not config.validation:
        return None, mask, {"enabled": False}
    begin = time.perf_counter()
    validator = IndependentValidation(anchor, mask, config)
    for index, path in enumerate(paths, 1):
        observation = validator.observations(path, lambda path=path: read_rgb(path))
        LOG.info(
            "Validation preparation %s/%s: %s (%s reserved matches)%s",
            index,
            len(paths),
            path.name,
            len(observation.source),
            f" - {observation.error}" if observation.error else "",
        )
    training_mask = validator.training_mask(None, mask, np.ones(2), anchor=True)
    return (
        validator,
        training_mask,
        {
            "enabled": True,
            "method": "sift_mutual_ratio_reserved",
            "reserved_anchor_points": len(validator.reserved),
            "target_error": validator.error or None,
            "setup_seconds": time.perf_counter() - begin,
        },
    )
