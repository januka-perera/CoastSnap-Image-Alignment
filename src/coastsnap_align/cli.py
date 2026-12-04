"""Command-line entry point. JSON configuration paths are relative to their file."""

import argparse
import json
import logging
from pathlib import Path

from .backends import backend_names
from .config import GraphConfig, GroupwiseConfig, RunConfig, resolve_config_paths


def parser():
    result = argparse.ArgumentParser(
        prog="coastsnap-align", description="Masked CoastSnap registration"
    )
    sub = result.add_subparsers(dest="command", required=True)
    run = argparse.ArgumentParser(add_help=False)
    run.add_argument("--config", type=Path, help="JSON configuration file")
    for name in ("target", "images", "mask", "output"):
        run.add_argument(f"--{name}", help=f"{name} path")
    run.add_argument("--methods", nargs="+", help="Backend names (default: lightglue flexglue)")
    run.add_argument("--device", help="cuda (default), cuda:N, or cpu")
    run.add_argument("--model", choices=("homography", "affine", "similarity"))
    run.add_argument(
        "--accuracy-mode",
        choices=("standard", "accurate"),
        help="Matching preset; explicit JSON/CLI settings override preset defaults",
    )
    for name in (
        "max_image_size",
        "max_keypoints",
        "min_matches",
        "min_inliers",
        "seed",
        "ransac_iterations",
        "flex_descriptor_size",
        "flex_refine_size",
        "target_keypoint_multiplier",
        "target_grid_size",
        "validation_max_image_size",
        "validation_max_keypoints",
        "validation_max_points",
        "validation_min_matches",
    ):
        run.add_argument("--" + name.replace("_", "-"), type=int)
    for name in (
        "ransac_threshold",
        "ransac_confidence",
        "min_inlier_ratio",
        "max_median_error",
        "min_overlap",
        "min_coverage",
        "match_threshold",
        "lightglue_depth_confidence",
        "lightglue_width_confidence",
        "validation_exclusion_radius",
        "validation_ratio",
        "validation_min_coverage",
        "validation_max_median_error",
        "validation_max_p95_error",
    ):
        run.add_argument("--" + name.replace("_", "-"), type=float)
    for name in (
        "recursive",
        "warmup",
        "save_aligned",
        "save_diagnostics",
        "flex_sparse",
        "flex_refine",
        "validation",
    ):
        run.add_argument(
            "--" + name.replace("_", "-"), action=argparse.BooleanOptionalAction, default=None
        )
    run.add_argument("--verbose", action="store_true")
    sub.add_parser("run", parents=[run], help="Align each image directly to one target")
    graph = sub.add_parser(
        "graph", parents=[run], help="Co-align using a masked homography graph and joint refinement"
    )
    for name in (
        "graph_neighbors",
        "graph_keyframes",
        "graph_rounds",
        "graph_max_points",
        "graph_max_nfev",
        "graph_mask_erosion",
        "graph_cache_images",
    ):
        graph.add_argument("--" + name.replace("_", "-"), type=int)
    for name in ("graph_cycle_threshold", "graph_loss_scale"):
        graph.add_argument("--" + name.replace("_", "-"), type=float)
    groupwise = sub.add_parser(
        "groupwise",
        parents=[run],
        help="Jointly register an ensemble using one annotation mask and a virtual consensus frame",
    )
    groupwise.add_argument(
        "--mask-reference",
        help="Photograph on which the one manual mask was drawn; its pose remains free",
    )
    for name in (
        "group_neighbors",
        "group_keyframes",
        "group_rounds",
        "group_max_points",
        "group_max_tracks",
        "group_max_nfev",
        "group_mask_erosion",
        "group_cache_images",
        "group_min_track_views",
        "group_max_canvas_pixels",
    ):
        groupwise.add_argument("--" + name.replace("_", "-"), type=int)
    for name in ("group_track_radius", "group_cycle_threshold", "group_loss_scale"):
        groupwise.add_argument("--" + name.replace("_", "-"), type=float)
    mask = sub.add_parser("mask", help="Draw a target mask interactively or load polygon JSON")
    mask.add_argument("--target", type=Path, required=True)
    mask_source = mask.add_mutually_exclusive_group(required=True)
    mask_source.add_argument("--polygons", type=Path, help="Rasterize polygons from JSON")
    mask_source.add_argument(
        "--interactive", action="store_true", help="Open the desktop polygon editor"
    )
    mask.add_argument("--output", type=Path, required=True)
    view = sub.add_parser("view", help="Step through a photo folder with background preloading")
    view.add_argument(
        "--images", type=Path, required=True, help="Folder of collected aligned photos"
    )
    view.add_argument(
        "--preload", type=int, default=3, help="Nearby photos to preload in each direction"
    )
    view.add_argument(
        "--cache-mb", type=int, default=128, help="Display-sized photo cache budget in MiB"
    )
    compare = sub.add_parser(
        "compare", help="Step through aligned photos and toggle the target with Space"
    )
    compare.add_argument(
        "--images", type=Path, required=True, help="Folder of collected aligned photos"
    )
    compare.add_argument(
        "--target", type=Path, required=True, help="Original registration target image"
    )
    compare.add_argument("--preload", type=int, default=3)
    compare.add_argument("--cache-mb", type=int, default=128)
    sub.add_parser("methods", help="List built-in and installed plugin backends")
    sub.add_parser(
        "doctor", help="Report package versions and CUDA availability without loading weights"
    )
    return result


def config_from_args(args, config_class=RunConfig):
    data = {}
    if args.config:
        path = args.config.resolve()
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Configuration must be a JSON object")
        data = resolve_config_paths(data, path.parent)
    for key, value in vars(args).items():
        if key not in {"command", "config", "verbose"} and value is not None:
            data[key] = value
    return config_class.from_dict(data)


def main(argv=None):
    command_parser = parser()
    args = command_parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if getattr(args, "verbose", False) else logging.INFO,
        format="%(levelname)s %(message)s",
    )
    try:
        if args.command == "methods":
            print("\n".join(backend_names()))
        elif args.command == "doctor":
            from .pipeline import environment

            print(json.dumps(environment(), indent=2))
        elif args.command == "mask":
            from .images import mask_output_paths, polygon_mask

            if args.output.suffix.lower() != ".png":
                raise ValueError("Use a .png output for a lossless binary mask")
            inputs = {args.target.resolve()}
            if args.polygons:
                inputs.add(args.polygons.resolve())
            if inputs & {path.resolve() for path in mask_output_paths(args.output)}:
                raise ValueError("Mask output must not overwrite an input")
            if args.interactive:
                from .mask_editor import launch_mask_editor

                launch_mask_editor(args.target, args.output)
            else:
                polygon_mask(args.target, args.polygons, args.output)
                print(f"Saved mask and preview to {args.output.parent.resolve()}")
        elif args.command == "view":
            from .viewer import launch_viewer

            launch_viewer(args.images, preload=args.preload, cache_mb=args.cache_mb)
        elif args.command == "compare":
            from .comparison_viewer import launch_comparison

            launch_comparison(
                args.images, args.target, preload=args.preload, cache_mb=args.cache_mb
            )
        elif args.command == "groupwise":
            from .groupwise_pipeline import run_groupwise

            summary = run_groupwise(config_from_args(args, GroupwiseConfig))
            print(json.dumps(summary, indent=2))
            return 0 if all(value["accepted"] > 0 for value in summary.values()) else 1
        elif args.command == "graph":
            from .graph_pipeline import run_graph

            summary = run_graph(config_from_args(args, GraphConfig))
            print(json.dumps(summary, indent=2))
            return 0 if all(value["accepted"] > 0 for value in summary.values()) else 1
        else:
            from .pipeline import run

            summary = run(config_from_args(args))
            print(json.dumps(summary, indent=2))
            # A method with no accepted pairs needs attention, even if another method worked.
            return 0 if all(value["accepted"] > 0 for value in summary.values()) else 1
    except (ValueError, OSError, ImportError) as exc:
        logging.error("%s", exc)
        return 2
    return 0
