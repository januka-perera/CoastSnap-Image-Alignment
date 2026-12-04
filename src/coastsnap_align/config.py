"""Shared settings; all geometric thresholds use original-image pixels."""

import math
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path


@dataclass
class RunConfig:
    target: str = ""
    images: str = ""
    mask: str = ""
    output: str = ""
    methods: tuple[str, ...] = ("lightglue", "flexglue")
    device: str = "cuda"
    recursive: bool = False
    accuracy_mode: str = "standard"
    max_image_size: int | None = None
    max_keypoints: int | None = None
    model: str = "homography"
    ransac_threshold: float = 3.0
    ransac_confidence: float = 0.999
    ransac_iterations: int = 10000
    min_matches: int = 12
    min_inliers: int = 10
    min_inlier_ratio: float = 0.2
    max_median_error: float = 3.0
    min_overlap: float = 0.1
    min_coverage: float = 0.01
    seed: int = 42
    warmup: bool = True
    save_aligned: bool = True
    save_diagnostics: bool = True
    flex_sparse: bool = False
    flex_descriptor_size: int | None = None
    flex_refine: bool | None = None
    flex_refine_size: int | None = None
    lightglue_depth_confidence: float | None = None
    lightglue_width_confidence: float | None = None
    target_keypoint_multiplier: int | None = None
    target_grid_size: int | None = None
    match_threshold: float = 0.1
    validation: bool = True
    validation_max_image_size: int = 1600
    validation_max_keypoints: int = 6000
    validation_max_points: int = 200
    validation_exclusion_radius: float = 12.0
    validation_ratio: float = 0.7
    validation_min_matches: int = 12
    validation_min_coverage: float = 0.1
    validation_max_median_error: float = 3.0
    validation_max_p95_error: float = 8.0
    backend_options: dict[str, dict] = field(default_factory=dict)

    def __post_init__(self):
        if self.accuracy_mode not in ("standard", "accurate"):
            raise ValueError("accuracy_mode must be standard or accurate")
        accurate = self.accuracy_mode == "accurate"
        defaults = {
            "max_image_size": 2400 if accurate else 1600,
            "max_keypoints": 8192 if accurate else 4096,
            "flex_descriptor_size": 768 if accurate else 512,
            "flex_refine": accurate,
            "flex_refine_size": 768 if accurate else 512,
            "lightglue_depth_confidence": -1.0 if accurate else 0.95,
            "lightglue_width_confidence": -1.0 if accurate else 0.99,
            "target_keypoint_multiplier": 4 if accurate else 1,
            "target_grid_size": 8 if accurate else 0,
        }
        for name, value in defaults.items():
            if getattr(self, name) is None:
                setattr(self, name, value)

    @classmethod
    def from_dict(cls, data):
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown settings: {', '.join(sorted(unknown))}")
        data = dict(data)
        if "methods" in data:
            if not isinstance(data["methods"], (list, tuple)):
                raise ValueError("methods must be a list of backend names")
            data["methods"] = tuple(data["methods"])
        cfg = cls(**data)
        cfg.validate()
        return cfg

    def validate(self):
        if self.accuracy_mode not in ("standard", "accurate"):
            raise ValueError("accuracy_mode must be standard or accurate")
        for name in ("target", "images", "mask", "output"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                raise ValueError(f"{name} is required")
        if not self.methods or any(not isinstance(m, str) or not m for m in self.methods):
            raise ValueError("At least one backend name is required")
        if len(set(self.methods)) != len(self.methods):
            raise ValueError("Method names must be unique")
        if self.save_aligned and any(
            f"{prefix}_{method}" in self.methods
            for method in self.methods
            for prefix in ("aligned", "review")
        ):
            raise ValueError(
                "Method names must not collide with aligned_<method> or review_<method> collection folders"
            )
        if self.model not in {"homography", "affine", "similarity"}:
            raise ValueError("model must be homography, affine or similarity")
        if (
            self.device != "cpu"
            and self.device != "cuda"
            and not (self.device.startswith("cuda:") and self.device[5:].isdigit())
        ):
            raise ValueError("device must be cpu, cuda, or cuda:N")
        for name in (
            "max_image_size",
            "max_keypoints",
            "ransac_iterations",
            "min_matches",
            "min_inliers",
            "flex_descriptor_size",
            "flex_refine_size",
            "target_keypoint_multiplier",
            "validation_max_image_size",
            "validation_max_keypoints",
            "validation_max_points",
            "validation_min_matches",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.min_matches < 4 or self.min_inliers < 4:
            raise ValueError("min_matches and min_inliers must be at least 4")
        if (
            not 4
            <= self.validation_min_matches
            <= self.validation_max_points
            <= self.validation_max_keypoints
        ):
            raise ValueError(
                "Require 4 <= validation_min_matches <= validation_max_points <= validation_max_keypoints"
            )
        if self.flex_descriptor_size % 8:
            raise ValueError("flex_descriptor_size must be divisible by 8")
        if self.flex_refine_size % 8:
            raise ValueError("flex_refine_size must be divisible by 8")
        if type(self.target_grid_size) is not int or self.target_grid_size < 0:
            raise ValueError("target_grid_size must be zero (disabled) or a positive integer")
        for name in ("lightglue_depth_confidence", "lightglue_width_confidence"):
            value = getattr(self, name)
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or not (value == -1 or 0 <= value <= 1)
            ):
                raise ValueError(f"{name} must be -1 (disabled) or between zero and one")
        for name in ("ransac_threshold", "max_median_error"):
            value = getattr(self, name)
            if not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in (
            "validation_exclusion_radius",
            "validation_max_median_error",
            "validation_max_p95_error",
        ):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.validation_max_p95_error < self.validation_max_median_error:
            raise ValueError("validation_max_p95_error must be >= validation_max_median_error")
        for name in ("validation_ratio", "validation_min_coverage"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value < 1:
                raise ValueError(f"{name} must be strictly between zero and one")
        for name in (
            "min_inlier_ratio",
            "min_overlap",
            "min_coverage",
            "match_threshold",
            "ransac_confidence",
        ):
            value = getattr(self, name)
            if (
                not isinstance(value, (float, int))
                or not math.isfinite(value)
                or not 0 <= value <= 1
            ):
                raise ValueError(f"{name} must be between zero and one")
        if not 0 < self.ransac_confidence < 1:
            raise ValueError("ransac_confidence must be strictly between zero and one")
        if type(self.seed) is not int or not 0 <= self.seed < 2**31:
            raise ValueError("seed must be a nonnegative 32-bit signed integer")
        for name in (
            "recursive",
            "warmup",
            "save_aligned",
            "save_diagnostics",
            "flex_sparse",
            "flex_refine",
            "validation",
        ):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be true or false")
        if not isinstance(self.backend_options, dict) or any(
            not isinstance(key, str) or not isinstance(value, dict)
            for key, value in self.backend_options.items()
        ):
            raise ValueError("backend_options must map method names to setting objects")

    def to_dict(self):
        return asdict(self)


def resolve_config_paths(data, base: Path):
    """Resolve file paths relative to the configuration file, not the working directory."""
    for key in {"target", "mask_reference", "images", "mask", "output"} & data.keys():
        if not isinstance(data[key], str) or not data[key]:
            raise ValueError(f"{key} must be a nonempty path string")
    return {
        k: str((base / v).resolve())
        if k in {"target", "mask_reference", "images", "mask", "output"}
        else v
        for k, v in data.items()
    }


@dataclass
class GraphConfig(RunConfig):
    """Separate workflow settings; target is the fixed output/mask anchor."""

    graph_neighbors: int = 2
    graph_keyframes: int = 3
    graph_rounds: int = 2
    graph_max_points: int = 200
    graph_max_nfev: int = 100
    graph_cycle_threshold: float = 12.0
    graph_loss_scale: float = 4.0
    graph_mask_erosion: int = 2
    graph_cache_images: int = 8

    def validate(self):
        super().validate()
        if self.model != "homography":
            raise ValueError("The graph workflow requires model=homography")
        for name in ("graph_neighbors", "graph_keyframes", "graph_mask_erosion"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        for name in ("graph_rounds", "graph_max_points", "graph_max_nfev", "graph_cache_images"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.graph_max_points < 4:
            raise ValueError("graph_max_points must be at least four")
        for name in ("graph_cycle_threshold", "graph_loss_scale"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")


@dataclass
class GroupwiseConfig(RunConfig):
    """Separate ensemble workflow; mask_reference supplies annotation coordinates only."""

    mask_reference: str = ""
    group_neighbors: int = 2
    group_keyframes: int = 3
    group_rounds: int = 2
    group_max_points: int = 200
    group_max_tracks: int = 5000
    group_max_nfev: int = 100
    group_mask_erosion: int = 2
    group_cache_images: int = 8
    group_min_track_views: int = 3
    group_track_radius: float = 3.0
    group_cycle_threshold: float = 12.0
    group_loss_scale: float = 4.0
    group_max_canvas_pixels: int = 40_000_000

    def validate(self):
        if not self.mask_reference:
            self.mask_reference = self.target
        if (
            self.target
            and self.mask_reference
            and Path(self.target).resolve() != Path(self.mask_reference).resolve()
        ):
            raise ValueError(
                "target and mask_reference must refer to the same annotation photograph"
            )
        self.target = self.mask_reference  # Reuse input discovery; no pose is fixed by this field.
        super().validate()
        if self.model != "homography":
            raise ValueError("The groupwise workflow requires model=homography")
        for name in ("group_neighbors", "group_keyframes", "group_mask_erosion"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        for name in (
            "group_rounds",
            "group_max_points",
            "group_max_tracks",
            "group_max_nfev",
            "group_cache_images",
            "group_min_track_views",
            "group_max_canvas_pixels",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.group_max_points < 4 or self.group_max_tracks < 4 or self.group_min_track_views < 2:
            raise ValueError(
                "Require at least four group points/tracks and at least two views per track"
            )
        for name in ("group_track_radius", "group_cycle_threshold", "group_loss_scale"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")

    def to_dict(self):
        values = super().to_dict()
        values.pop("target")
        return values
