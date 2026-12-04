"""Opt-in real-model integration check. Needs .[matchers], weights, and optionally CUDA."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from coastsnap_align.config import GraphConfig, GroupwiseConfig, RunConfig
from coastsnap_align.geometry import project
from coastsnap_align.pipeline import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--workflow", choices=("single-target", "graph", "groupwise"), default="single-target"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--accuracy-mode", choices=("standard", "accurate"), default="standard")
    parser.add_argument("--flex-descriptor-size", type=int)
    parser.add_argument("--flex-refine-size", type=int)
    parser.add_argument("--flex-refine", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--max-image-size", type=int, default=640)
    parser.add_argument("--max-keypoints", type=int, default=1024)
    parser.add_argument("--validation", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    root = args.output.resolve()
    if root.exists():
        parser.error("Choose an output path that does not already exist")
    inputs = root / "inputs"
    sources = inputs / "sources"
    sources.mkdir(parents=True)
    rng = np.random.default_rng(19)
    target = rng.integers(40, 210, (480, 640, 3), dtype=np.uint8)
    target = cv2.GaussianBlur(target, (3, 3), 0)
    for index in range(180):
        center = tuple(rng.integers([25, 25], [615, 455]).tolist())
        color = tuple(rng.integers(0, 255, 3).tolist())
        cv2.circle(target, center, int(rng.integers(3, 15)), color, -1)
        if index % 6 == 0:
            cv2.putText(target, str(index), center, cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    # The source is displaced right/down, so source→target translates left/up.
    source = cv2.warpAffine(target, np.float32([[1, 0, 17], [0, 1, 11]]), (640, 480))
    Image.fromarray(target).save(inputs / "target.png")
    Image.fromarray(source).save(sources / "source.png")
    truth = {"source.png": np.array([[1, 0, -17], [0, 1, -11], [0, 0, 1.0]])}
    if args.workflow in ("graph", "groupwise"):
        matrix = np.array([[1.005, 0.012, -25], [-0.008, 0.995, 16], [0.00002, -0.00003, 1]])
        second = cv2.warpPerspective(target, np.linalg.inv(matrix), (640, 480))
        Image.fromarray(second).save(sources / "source2.png")
        truth["source2.png"] = matrix
    mask = np.zeros((480, 640), np.uint8)
    mask[25:-25, 25:-25] = 255
    Image.fromarray(mask).save(inputs / "mask.png")
    config_class = {"single-target": RunConfig, "graph": GraphConfig, "groupwise": GroupwiseConfig}[
        args.workflow
    ]
    config = config_class(
        target=str(inputs / "target.png"),
        images=str(sources),
        mask=str(inputs / "mask.png"),
        output=str(root / "comparison"),
        device=args.device,
        max_image_size=args.max_image_size,
        max_keypoints=args.max_keypoints,
        accuracy_mode=args.accuracy_mode,
        flex_descriptor_size=args.flex_descriptor_size,
        flex_refine_size=args.flex_refine_size,
        flex_refine=args.flex_refine,
        validation=args.validation,
    )
    if args.workflow == "groupwise":
        from coastsnap_align.groupwise_pipeline import run_groupwise

        summary = run_groupwise(config)
    elif args.workflow == "graph":
        from coastsnap_align.graph_pipeline import run_graph

        summary = run_graph(config)
    else:
        summary = run(config)
    rows = [
        json.loads(line)
        for line in (root / "comparison" / "results.jsonl").read_text().splitlines()
    ]
    evaluation = {}
    checks = np.array([[x, y] for y in range(60, 420, 60) for x in range(60, 580, 60)])
    for row in rows:
        key = (
            f"{row['method']}/{row['image']}"
            if args.workflow in ("graph", "groupwise")
            else row["method"]
        )
        if row["status"] != "accepted":
            evaluation[key] = {"passed": False, "reason": row["reason"]}
            continue
        if args.workflow == "groupwise":
            own_reference = next(
                (
                    np.array(r["source_to_consensus"])
                    for r in rows
                    if r["method"] == row["method"]
                    and r.get("is_mask_reference")
                    and r["status"] == "accepted"
                ),
                None,
            )
            if own_reference is None:
                evaluation[key] = {"passed": False, "reason": "Annotation image not registered"}
                continue
            expected = own_reference @ (
                np.eye(3) if row.get("is_mask_reference") else truth[row["image"]]
            )
            matrix = np.array(row["source_to_consensus"])
        else:
            expected, matrix = truth[row["image"]], np.array(row["source_to_target"])
        errors = np.linalg.norm(project(checks, matrix) - project(checks, expected), axis=1)
        evaluation[key] = {
            "passed": bool(
                np.max(errors) < 3
                and not row.get("review_required", False)
                and row.get("consensus_refinement_used", True)
            ),
            "grid_median_error_px": float(np.median(errors)),
            "grid_max_error_px": float(np.max(errors)),
            "validation_status": row["validation_status"],
            "validation_matches": row["validation_matches"],
            "validation_error_median_px": row["validation_error_median_px"],
            "validation_error_p95_px": row["validation_error_p95_px"],
        }
    (root / "grid_evaluation.json").write_text(json.dumps(evaluation, indent=2), encoding="utf-8")
    print(json.dumps({"summary": summary, "known_transform_check": evaluation}, indent=2))
    return 0 if all(item["passed"] for item in evaluation.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
