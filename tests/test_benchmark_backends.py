"""Tests for upgraded segmentation benchmark, fixed splits, dual classical and external COCO adapter."""

import csv
import json
import math

import benchmark_segmentation_backends as bench
import cv2
import numpy as np
import pytest
import train_maskrcnn_baseline as mrcnn


def _circle_polygon(cx, cy, radius, n=48):
    coords = []
    for k in range(n):
        theta = 2.0 * math.pi * k / n
        coords.extend([round(cx + radius * math.cos(theta), 2), round(cy + radius * math.sin(theta), 2)])
    return coords


def _synthetic_core_shell_image(path, cx=120, cy=120, r_core=22, r_outer=48):
    img = np.full((240, 240, 3), 235, dtype=np.uint8)
    cv2.circle(img, (cx, cy), r_outer, (155, 155, 155), thickness=-1)
    cv2.circle(img, (cx, cy), r_core, (35, 35, 35), thickness=-1)
    cv2.imwrite(str(path), img)


def test_benchmark_supports_splits_dual_classical_external_predictions_and_markdown(tmp_path):
    img1 = tmp_path / "img1.png"
    img2 = tmp_path / "img2.png"
    img_train = tmp_path / "img_train.png"
    _synthetic_core_shell_image(img1, cx=120, cy=120, r_core=22, r_outer=48)
    _synthetic_core_shell_image(img2, cx=110, cy=130, r_core=18, r_outer=42)
    _synthetic_core_shell_image(img_train, cx=100, cy=100, r_core=20, r_outer=44)

    coco = {
        "categories": [{"id": 0, "name": "Au_core"}, {"id": 1, "name": "SiO2_outer"}],
        "images": [
            {"id": 1, "file_name": str(img1), "width": 240, "height": 240, "source_id": "doi/test1", "metadata": {"dataset_layer": "real_exact"}},
            {"id": 2, "file_name": str(img2), "width": 240, "height": 240, "source_id": "doi/test2", "metadata": {"dataset_layer": "real_near_rods"}},
            {"id": 3, "file_name": str(img_train), "width": 240, "height": 240, "source_id": "doi/train1", "metadata": {"dataset_layer": "real_exact"}},
            {"id": 4, "file_name": str(img1), "width": 240, "height": 240, "source_id": "doi/test1", "metadata": {"dataset_layer": "real_exact"}},
        ],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 0, "segmentation": [_circle_polygon(120, 120, 22)]},
            {"id": 2, "image_id": 1, "category_id": 1, "segmentation": [_circle_polygon(120, 120, 48)]},
            {"id": 3, "image_id": 2, "category_id": 0, "segmentation": [_circle_polygon(110, 130, 18)]},
            {"id": 4, "image_id": 2, "category_id": 1, "segmentation": [_circle_polygon(110, 130, 42)]},
            {"id": 5, "image_id": 3, "category_id": 0, "segmentation": [_circle_polygon(100, 100, 20)]},
            {"id": 6, "image_id": 3, "category_id": 1, "segmentation": [_circle_polygon(100, 100, 44)]},
        ],
    }
    coco_path = tmp_path / "coco.json"
    coco_path.write_text(json.dumps(coco), encoding="utf-8")

    splits_csv = tmp_path / "splits.csv"
    with splits_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["source_id", "split"])
        writer.writerow(["doi/test1", "test"])
        writer.writerow(["doi/test2", "test"])
        writer.writerow(["doi/train1", "train"])

    ext_preds = {
        "categories": [{"id": 0, "name": "Au_core"}, {"id": 1, "name": "SiO2_outer"}],
        "images": [
            {"id": 1, "file_name": "img1.png", "width": 240, "height": 240},
            {"id": 2, "file_name": "img2.png", "width": 240, "height": 240},
        ],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 0, "segmentation": [_circle_polygon(120, 120, 22)], "score": 0.95},
            {"id": 2, "image_id": 1, "category_id": 1, "segmentation": [_circle_polygon(120, 120, 49)], "score": 0.92},
            {"id": 3, "image_id": 2, "category_id": 0, "segmentation": [_circle_polygon(110, 130, 18)], "score": 0.91},
            {"id": 4, "image_id": 2, "category_id": 1, "segmentation": [_circle_polygon(110, 130, 43)], "score": 0.90},
        ],
    }
    ext_path = tmp_path / "maskrcnn_preds.json"
    ext_path.write_text(json.dumps(ext_preds), encoding="utf-8")

    out_dir = tmp_path / "bench_out"
    res = bench.benchmark(
        coco_path,
        out_dir=out_dir,
        backend_names=("classical",),
        splits_csv=splits_csv,
        split="test",
        predictions_coco=(f"maskrcnn={ext_path}",),
    )

    assert res["ok"] is True
    # Only the 2 annotated test images (id=1, id=2); id=3 is train, id=4 is unannotated.
    assert res["images"] == 2
    assert (out_dir / "benchmark.md").exists()

    summary = json.loads((out_dir / "benchmark.json").read_text(encoding="utf-8"))
    assert "classical" in summary["backends"]
    assert "maskrcnn" in summary["backends"]

    # Classical dual backend produces both classes and evaluates t_shell.
    cl = summary["backends"]["classical"]
    assert cl["per_class"]["Au_core"]["predicted"] >= 1
    assert cl["per_class"]["SiO2_outer"]["predicted"] >= 1

    # External Mask R-CNN predictions get full metrics including F1, by_layer and t_shell.
    mr = summary["backends"]["maskrcnn"]
    assert mr["overall_detection"]["f1"] == pytest.approx(1.0)
    assert mr["t_shell_error_pct"]["count"] == 2
    assert set(mr["by_layer"]) == {"real_exact", "real_near_rods"}


def test_maskrcnn_split_collection_and_polygon_export(tmp_path):
    img = tmp_path / "sample.png"
    _synthetic_core_shell_image(img)
    coco = {
        "categories": [{"id": 0, "name": "Au_core"}, {"id": 1, "name": "SiO2_outer"}],
        "images": [{"id": 10, "file_name": str(img), "width": 240, "height": 240, "source_id": "doi/a"}],
        "annotations": [
            {"id": 1, "image_id": 10, "category_id": 0, "segmentation": [_circle_polygon(120, 120, 22)]},
        ],
    }
    coco_path = tmp_path / "coco.json"
    coco_path.write_text(json.dumps(coco), encoding="utf-8")
    splits_csv = tmp_path / "splits.csv"
    splits_csv.write_text("source_id,split\ndoi/a,val\n", encoding="utf-8")

    records = mrcnn.collect_split_records(coco_path, splits_csv, "val")
    assert len(records) == 1
    assert records[0]["image_id"] == 10

    mask = np.zeros((100, 100), dtype=bool)
    cv2.circle(mask.view(np.uint8), (50, 50), 20, 1, thickness=-1)
    polys = mrcnn.mask_to_coco_polygons(mask)
    assert len(polys) == 1
    assert len(polys[0]) >= 6
