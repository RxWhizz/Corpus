"""End-to-end tests for nm_per_px import and calibrated metrology validation bridge."""

import csv
import json
import math

import cv2
import evaluate_metrology_validation
import import_label_studio
import numpy as np
import pytest

from corpus.segmentation import SegmentationResult


def _circle_polygon(cx, cy, radius, n=48):
    coords = []
    for k in range(n):
        theta = 2.0 * math.pi * k / n
        coords.extend([round(cx + radius * math.cos(theta), 2), round(cy + radius * math.sin(theta), 2)])
    return coords


def _circle_contour(cx, cy, radius, n=48):
    pts = [
        [int(round(cx + radius * math.cos(2.0 * math.pi * k / n))), int(round(cy + radius * math.sin(2.0 * math.pi * k / n)))]
        for k in range(n)
    ]
    return np.asarray(pts, dtype=np.int32).reshape(-1, 1, 2)


def test_import_label_studio_preserves_nm_per_px_and_annotation_origin(tmp_path):
    export = tmp_path / "result.json"
    scales = tmp_path / "scales.csv"
    with scales.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image_id", "scale_nm", "scale_px", "nm_per_px", "x1", "y1", "x2", "y2"])
        writer.writerow(["img_a", "50", "100", "0.5", "10", "10", "110", "10"])

    tasks = [
        {
            "id": 1,
            "data": {"image": "/data/local-files/?d=img_a.png", "image_id": "img_a", "source_pdf": "paper1.pdf"},
            "meta": {"image_id": "img_a", "annotation_origin": "manual_from_scratch"},
            "annotations": [
                {
                    "result": [
                        {"type": "choices", "value": {"choices": ["core_shell_candidate"]}},
                        {
                            "type": "polygonlabels",
                            "original_width": 200,
                            "original_height": 200,
                            "value": {"points": [[40, 40], [60, 40], [60, 60], [40, 60]], "polygonlabels": ["Au_core"]},
                        },
                        {
                            "type": "polygonlabels",
                            "original_width": 200,
                            "original_height": 200,
                            "value": {"points": [[25, 25], [75, 25], [75, 75], [25, 75]], "polygonlabels": ["SiO2_outer"]},
                        },
                    ]
                }
            ],
        }
    ]
    export.write_text(json.dumps(tasks), encoding="utf-8")
    out_coco = tmp_path / "coco.json"
    payload = import_label_studio.import_label_studio(export, out_coco)

    img = payload["images"][0]
    assert img["nm_per_px"] == pytest.approx(0.5)
    assert img["metadata"]["nm_per_px"] == pytest.approx(0.5)
    assert img["metadata"]["annotation_origin"] == "manual_from_scratch"


def test_evaluate_metrology_bridge_produces_real_nm_bland_altman_report(tmp_path):
    img_path = tmp_path / "sample_01.png"
    cv2.imwrite(str(img_path), np.full((300, 300, 3), 220, dtype=np.uint8))

    # Ground truth: 3 Au@SiO2 particles at nm_per_px = 0.5
    # Particle 1: r_core=20px (D_core=20nm), r_outer=40px (D_outer=40nm, t_shell=10nm)
    # Particle 2: r_core=16px (D_core=16nm), r_outer=32px (D_outer=32nm, t_shell=8nm)
    # Particle 3: r_core=18px (D_core=18nm), r_outer=36px (D_outer=36nm, t_shell=9nm) - missed by model
    coco = {
        "categories": [{"id": 0, "name": "Au_core"}, {"id": 1, "name": "SiO2_outer"}],
        "images": [
            {
                "id": 1,
                "file_name": str(img_path),
                "width": 300,
                "height": 300,
                "source_id": "paper_gold_01",
                "nm_per_px": 0.5,
                "metadata": {"image_id": "sample_01", "dataset_layer": "real_exact"},
            }
        ],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 0, "segmentation": [_circle_polygon(70, 70, 20)]},
            {"id": 2, "image_id": 1, "category_id": 1, "segmentation": [_circle_polygon(70, 70, 40)]},
            {"id": 3, "image_id": 1, "category_id": 0, "segmentation": [_circle_polygon(210, 70, 16)]},
            {"id": 4, "image_id": 1, "category_id": 1, "segmentation": [_circle_polygon(210, 70, 32)]},
            {"id": 5, "image_id": 1, "category_id": 0, "segmentation": [_circle_polygon(140, 210, 18)]},
            {"id": 6, "image_id": 1, "category_id": 1, "segmentation": [_circle_polygon(140, 210, 36)]},
        ],
    }
    coco_path = tmp_path / "ref_coco.json"
    coco_path.write_text(json.dumps(coco), encoding="utf-8")

    # Fake AI predicts particles 1 & 2 with +1px outer offset (still well within pilot targets), misses particle 3.
    class FakeBackend:
        def predict(self, _frame):
            return SegmentationResult(
                contours=[
                    _circle_contour(70, 70, 20),
                    _circle_contour(70, 70, 41),
                    _circle_contour(210, 70, 16),
                    _circle_contour(210, 70, 33),
                ],
                classes=["Au_core", "SiO2_outer", "Au_core", "SiO2_outer"],
                scores=[0.95, 0.94, 0.92, 0.91],
                backend="ai",
                method="yolo_seg+cleanup",
                review_required=True,
                model_version="v10_test",
            )

    out_dir = tmp_path / "val_out"
    result = evaluate_metrology_validation.evaluate_metrology(
        coco_path,
        out_dir,
        backend_name="ai",
        backend=FakeBackend(),
        no_figures=True,
    )

    assert result["ok"] is True
    assert result["images"] == 1
    assert result["rows"] == 3  # 2 matched + 1 missed
    assert (out_dir / "validation_table.csv").exists()
    assert (out_dir / "per_image_bias.csv").exists()
    assert (out_dir / "report.json").exists()
    assert (out_dir / "report.md").exists()

    report = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    assert report["quantities"]["core_nm"]["counts"]["matched_particles"] == 2
    assert report["quantities"]["core_nm"]["counts"]["missed_by_corpus"] == 1
    assert report["quantities"]["outer_nm"]["metrics"]["mae"] == pytest.approx(1.0, abs=0.4)
    assert report["quantities"]["shell_nm"]["metrics"]["mae"] == pytest.approx(0.5, abs=0.3)
    assert report["targets_summary"]["all_pass"] is True
