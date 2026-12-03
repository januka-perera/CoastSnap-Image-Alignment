import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from coastsnap_align.backends.base import Matches
from coastsnap_align.cli import config_from_args, main, parser
from coastsnap_align.config import GraphConfig
from coastsnap_align.geometry import project
from coastsnap_align.graph_pipeline import run_graph
from coastsnap_align.images import points_in_mask, read_mask


def known_transform(node):
    scale = 0.5 if node == 2 else 1
    return np.array([[scale, 0, 5 * node], [0, scale, 2 * node], [0, 0, 1.0]])


class GraphBackend:
    """Image 2 cannot match the anchor; it must connect through image 1."""

    def __init__(self, method, config):
        self.config = config

    def prepare_target(self, image, mask):
        assert mask.any()
        self.target = int(image[0, 0, 0])

    def synchronize(self):
        pass

    def match(self, image):
        source, target = int(image[0, 0, 0]), self.target
        if 3 in (source, target) or {source, target} == {0, 2}:
            return Matches(np.empty((0, 2)), np.empty((0, 2)), np.empty(0), 0, 0)
        common = np.array(
            [[x, y] for y in (50, 70, 100, 130) for x in (30, 60, 90, 120, 150, 170)], float
        )
        # These predictions deliberately fall outside the stable mask.
        common = np.vstack([common, [[2, 2], [90, 65]]])

        def working(node):
            original = project(common, np.linalg.inv(known_transform(node)))
            return (original + 0.5) / (2 if node == 2 else 1) - 0.5

        src, dst = working(source), working(target)
        return Matches(src, dst, np.ones(len(src)), len(src), len(dst))


@pytest.fixture
def graph_dataset(tmp_path):
    root = tmp_path / "images"
    root.mkdir()
    for node in range(4):
        h, w = (320, 400) if node == 2 else (160, 200)
        image = np.random.default_rng(node).integers(0, 255, (h, w, 3), dtype=np.uint8)
        image[:, :, 0] = node
        Image.fromarray(image).save(tmp_path / "anchor.png" if node == 0 else root / f"{node}.png")
    (root / "broken.jpg").write_text("not a photograph", encoding="utf-8")
    mask = np.zeros((160, 200), np.uint8)
    mask[40:150, 20:190] = 255
    mask[60:80, 80:100] = 0
    Image.fromarray(mask).save(tmp_path / "mask.png")
    return GraphConfig(
        target=str(tmp_path / "anchor.png"),
        images=str(root),
        mask=str(tmp_path / "mask.png"),
        output=str(tmp_path / "output"),
        methods=("lightglue", "flexglue"),
        device="cpu",
        validation=False,
        max_image_size=200,
        warmup=False,
        save_diagnostics=False,
        graph_cache_images=1,
    )


def test_both_methods_recover_via_neighbor_and_retain_every_failure(graph_dataset):
    summary = run_graph(graph_dataset, GraphBackend)
    output = Path(graph_dataset.output)
    records = [json.loads(line) for line in (output / "results.jsonl").read_text().splitlines()]
    assert len(records) == 8
    mask = read_mask(Path(graph_dataset.mask), (160, 200))
    for method in graph_dataset.methods:
        assert summary[method]["accepted"] == 2
        assert summary[method]["rejected"] == summary[method]["error"] == 1
        assert summary[method]["attempted"] == 4
        assert summary[method]["acceptance_rate"] == 0.5
        assert summary[method]["unregistered"] == 1
        assert summary[method]["accepted_without_direct_anchor_link"] == 1
        for image in ("1.png", "2.png"):
            row = next(r for r in records if r["method"] == method and r["image"] == image)
            node = int(Path(image).stem)
            assert row["status"] == "accepted"
            assert row["direct_anchor_edge"] == (node == 1)
            np.testing.assert_allclose(row["source_to_target"], known_transform(node), atol=1e-5)
            folder = output / row["artifacts"]
            assert (output / row["aligned_image"]).read_bytes() == (
                folder / "aligned.png"
            ).read_bytes()
            with Image.open(folder / "aligned.png") as aligned:
                assert aligned.size == (200, 160)
            assert (folder / "valid_pixels.png").exists()
            assert (folder / "propagated_mask.png").exists()
            with np.load(folder / "matches.npz") as data:
                assert points_in_mask(data["target"], mask).all()
                assert points_in_mask(
                    project(data["source"], np.array(row["source_to_target"])), mask
                ).all()
        graph = json.loads((output / method / "graph.json").read_text())
        assert len(graph["rounds"]) == graph["final_round"] == 2
        assert all(e["round"] == 2 for e in graph["edges"] if e["used_in_final_graph"])
        assert len(graph["components"]) == 3  # Registered group + disconnected + corrupt.
        assert any(e["status"] == "rejected" for e in graph["edges"])
        assert all(e["correspondences"] for e in graph["edges"] if e["used_in_final_graph"])
        assert len(list((output / f"aligned_{method}").glob("*.png"))) == 2
    assert (output / "plots" / "graph_comparison.png").exists()
    assert (output / "results.csv").exists()
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["workflow"] == "masked_homography_graph" and manifest["completed_utc"]
    with pytest.raises(ValueError, match="new or empty"):
        run_graph(graph_dataset, GraphBackend)


def test_graph_setup_failure_counts_all_sources(graph_dataset):
    def unavailable(name, config):
        raise RuntimeError("weights unavailable")

    summary = run_graph(graph_dataset, unavailable)
    assert all(s["error"] == s["attempted"] == 4 for s in summary.values())
    assert all(s["acceptance_rate"] == 0 for s in summary.values())
    for method in graph_dataset.methods:
        assert list((Path(graph_dataset.output) / f"aligned_{method}").iterdir()) == []


def test_graph_no_save_aligned_omits_collections(graph_dataset):
    graph_dataset.methods = ("lightglue",)
    graph_dataset.save_aligned = False
    summary = run_graph(graph_dataset, GraphBackend)
    assert summary["lightglue"]["accepted"] == 2
    root = Path(graph_dataset.output)
    assert not (root / "aligned_lightglue").exists()
    rows = [json.loads(line) for line in (root / "results.jsonl").read_text().splitlines()]
    assert all("aligned_image" not in row for row in rows)


def test_graph_warmup_and_diagnostic_exports(graph_dataset):
    graph_dataset.methods = ("lightglue",)
    graph_dataset.warmup = graph_dataset.save_diagnostics = True
    graph_dataset.graph_rounds = 1
    summary = run_graph(graph_dataset, GraphBackend)
    assert summary["lightglue"]["accepted"] == 2
    root = Path(graph_dataset.output)
    assert len(list(root.glob("lightglue/*/matches.png"))) == 2
    assert len(list(root.glob("lightglue/*/overlay.png"))) == 2


def test_graph_quality_rejection_does_not_bootstrap_neighbors(graph_dataset):
    graph_dataset.methods = ("lightglue",)
    graph_dataset.min_inliers = 100
    summary = run_graph(graph_dataset, GraphBackend)
    assert summary["lightglue"]["accepted"] == 0
    assert summary["lightglue"]["unregistered"] == 3
    assert not list(Path(graph_dataset.output).glob("**/aligned.png"))


def test_graph_cli_separate_from_single_target_and_config_overrides(tmp_path, monkeypatch):
    path = tmp_path / "graph.json"
    path.write_text(
        json.dumps(
            {
                "target": "t",
                "images": "i",
                "mask": "m",
                "output": "o",
                "graph_rounds": 1,
                "accuracy_mode": "accurate",
            }
        )
    )
    args = parser().parse_args(
        ["graph", "--config", str(path), "--graph-rounds", "3", "--no-flex-refine"]
    )
    config = config_from_args(args, GraphConfig)
    assert config.graph_rounds == 3 and config.max_image_size == 2400
    assert config.flex_refine is False and config.target == str((tmp_path / "t").resolve())
    with pytest.raises(SystemExit):
        parser().parse_args(["run", "--graph-rounds", "2"])
    from coastsnap_align import graph_pipeline

    seen = []
    monkeypatch.setattr(
        graph_pipeline, "run_graph", lambda cfg: seen.append(cfg) or {"lightglue": {"accepted": 1}}
    )
    assert main(["graph", "--config", str(path)]) == 0
    assert isinstance(seen[0], GraphConfig)
    assert main(["graph", "--config", str(path), "--model", "affine"]) == 2


def test_graph_rejects_nested_output(graph_dataset):
    graph_dataset.output = str(Path(graph_dataset.images) / "output")
    with pytest.raises(ValueError, match="non-nested"):
        run_graph(graph_dataset, GraphBackend)
