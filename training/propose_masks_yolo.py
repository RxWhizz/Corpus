"""Propose Au_core / SiO2_outer polygons with a trained YOLO-seg model for review.

Proposals are written as Label Studio *predictions*, never as annotations: nothing
here becomes training truth until a person approves or edits it in
`training/review_proposals.py`.
"""

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from common_training import portable_path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from corpus.segmentation import DEFAULT_OPENING_FRACTION, YOLOSegBackend  # noqa: E402

DEFAULT_OUT = ROOT / "data" / "annotations" / "label_studio_yolo_proposals"

LABEL_CONFIG = """<View>
  <Header value="Corpus Au@SiO2: corrige o aprueba las propuestas de YOLO-seg"/>
  <Image name="image" value="$image" zoom="true" zoomControl="true"/>
  <Choices name="image_review" toName="image" choice="single-radio" showInline="true">
    <Choice value="core_shell_candidate"/>
    <Choice value="decorated_or_other"/>
    <Choice value="not_core_shell"/>
    <Choice value="needs_review"/>
  </Choices>
  <PolygonLabels name="particle_masks" toName="image" strokeWidth="2" pointSize="small" opacity="0.25">
    <Label value="Au_core" background="#e53935"/>
    <Label value="SiO2_outer" background="#00acc1"/>
  </PolygonLabels>
</View>
"""


def contour_to_percent_polygon(contour, width, height, epsilon_ratio=0.004):
    """Simplify an OpenCV contour and convert it to Label Studio [0..100] coordinates."""
    perimeter = cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, epsilon_ratio * perimeter, True).reshape(-1, 2)
    if len(approx) < 3:
        approx = contour.reshape(-1, 2)
    if len(approx) < 3:
        return None
    return [
        [round(100.0 * float(x) / width, 4), round(100.0 * float(y) / height, 4)]
        for x, y in approx
    ]


def propose_image_yolo(image_bgr, backend, epsilon_ratio=0.004):
    """Run ``backend`` on a BGR image and return Label Studio-ready polygons and choice."""
    height, width = image_bgr.shape[:2]
    result = backend.predict(image_bgr)
    polygons = []
    cores = 0
    outers = 0
    scores = []
    classes = result.classes or ["particle"] * len(result.contours)
    result_scores = result.scores or [1.0] * len(result.contours)
    for contour, label, score in zip(result.contours, classes, result_scores, strict=True):
        if label not in {"Au_core", "SiO2_outer"}:
            continue
        points = contour_to_percent_polygon(contour, width, height, epsilon_ratio=epsilon_ratio)
        if points is None:
            continue
        polygons.append({"label": label, "points": points, "score": round(float(score), 4)})
        scores.append(float(score))
        if label == "Au_core":
            cores += 1
        elif label == "SiO2_outer":
            outers += 1

    if cores > 0 and outers > 0:
        choice = "core_shell_candidate"
    elif cores > 0 or outers > 0:
        choice = "needs_review"
    else:
        choice = "not_core_shell"

    return {
        "width": width,
        "height": height,
        "choice": choice,
        "cores": cores,
        "outers": outers,
        "mean_score": round(float(np.mean(scores)), 3) if scores else 0.0,
        "model_version": result.model_version or "yolo_seg",
        "polygons": polygons,
    }


def task_with_yolo_proposal(task, proposal):
    width, height = proposal["width"], proposal["height"]
    choice = proposal["choice"]
    results = [
        {"from_name": "image_review", "to_name": "image", "type": "choices", "value": {"choices": [choice]}}
    ]
    for polygon in proposal["polygons"]:
        results.append(
            {
                "from_name": "particle_masks",
                "to_name": "image",
                "type": "polygonlabels",
                "original_width": width,
                "original_height": height,
                "score": polygon["score"],
                "value": {"points": polygon["points"], "polygonlabels": [polygon["label"]]},
            }
        )
    updated = json.loads(json.dumps(task))
    updated.pop("annotations", None)
    updated.setdefault("data", {})["review_label"] = choice
    updated["predictions"] = [
        {
            "model_version": proposal["model_version"],
            "score": proposal["mean_score"],
            "result": results,
        }
    ]
    return updated


def draw_proposal_overlay(image_bgr, proposal):
    canvas = image_bgr.copy()
    height, width = canvas.shape[:2]
    for polygon in proposal["polygons"]:
        pts = np.asarray(
            [[x * width / 100.0, y * height / 100.0] for x, y in polygon["points"]],
            dtype=np.int32,
        )
        color = (53, 57, 229) if polygon["label"] == "Au_core" else (193, 172, 0)
        cv2.polylines(canvas, [pts], True, color, 2)
    return canvas


def build_yolo_proposal_package(
    package_dir,
    out_dir,
    model_path="",
    confidence=0.25,
    apply_cleanup=True,
    opening_fraction=DEFAULT_OPENING_FRACTION,
    backend=None,
):
    """Generate a reviewable Label Studio package with YOLO-seg predictions."""
    package = Path(package_dir)
    out = Path(out_dir)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "overlays").mkdir(parents=True, exist_ok=True)

    if backend is None:
        backend = YOLOSegBackend(
            model_path=model_path,
            confidence_threshold=confidence,
            apply_cleanup=apply_cleanup,
            opening_fraction=opening_fraction,
        )

    tasks_path = package / "tasks.json"
    if tasks_path.exists():
        raw_tasks = json.loads(tasks_path.read_text(encoding="utf-8"))
        tasks_by_id = {
            str((t.get("meta") or {}).get("image_id") or (t.get("data") or {}).get("image_id")): t
            for t in raw_tasks
        }
    else:
        tasks_by_id = {}

    manifest_path = package / "manifest.csv"
    if manifest_path.exists():
        with manifest_path.open(newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
    else:
        image_dir = package / "images" if (package / "images").exists() else package
        rows = [
            {
                "image_id": img.stem,
                "file_name": img.name,
                "source_pdf": img.name,
            }
            for img in sorted(image_dir.glob("*"))
            if img.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
        ]

    entries = []
    for row in rows:
        image_id = row["image_id"]
        src_img = (package / "images" / row["file_name"]) if (package / "images" / row["file_name"]).exists() else (package / row["file_name"])
        frame = cv2.imread(str(src_img), cv2.IMREAD_COLOR)
        if frame is None:
            continue
        proposal = propose_image_yolo(frame, backend)
        target_name = f"{image_id}.png"
        if src_img.suffix.lower() == ".png":
            shutil.copy2(src_img, out / "images" / target_name)
        else:
            cv2.imwrite(str(out / "images" / target_name), frame)
        cv2.imwrite(str(out / "overlays" / target_name), draw_proposal_overlay(frame, proposal))

        base_task = tasks_by_id.get(image_id) or {
            "data": {
                "image": f"/data/local-files/?d={target_name}",
                "image_id": image_id,
                "source_pdf": row.get("source_pdf", ""),
            },
            "meta": {
                "image_id": image_id,
                "source_pdf": row.get("source_pdf", ""),
                "width": proposal["width"],
                "height": proposal["height"],
            },
        }
        updated_task = task_with_yolo_proposal(base_task, proposal)
        entries.append((proposal["choice"], min(proposal["cores"], proposal["outers"]), row, updated_task, proposal))

    order = {"core_shell_candidate": 0, "needs_review": 1, "not_core_shell": 2}
    entries.sort(key=lambda item: (order[item[0]], -item[1], item[2]["image_id"]))

    (out / "tasks.json").write_text(json.dumps([e[3] for e in entries], indent=1), encoding="utf-8")
    (out / "label_config.xml").write_text(LABEL_CONFIG, encoding="utf-8")
    with (out / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["review_order", "image_id", "file_name", "source_pdf", "proposed_choice", "cores", "outers", "mean_score"])
        for position, (choice, _, row, _, proposal) in enumerate(entries, start=1):
            source = portable_path(row.get("source_pdf", "")).name if row.get("source_pdf") else ""
            writer.writerow(
                [position, row["image_id"], f"{row['image_id']}.png", source, choice, proposal["cores"], proposal["outers"], proposal["mean_score"]]
            )

    summary = {
        "images": len(entries),
        "cores": sum(e[4]["cores"] for e in entries),
        "outers": sum(e[4]["outers"] for e in entries),
        "out": str(out),
    }
    for choice in order:
        summary[choice] = sum(1 for e in entries if e[0] == choice)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--package", required=True, help="Existing Label Studio package or folder of TEM images.")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--model", required=True, help="Trained YOLO-seg weights (.pt).")
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--no-cleanup", action="store_true")
    parser.add_argument("--opening-fraction", type=float, default=DEFAULT_OPENING_FRACTION)
    args = parser.parse_args()
    summary = build_yolo_proposal_package(
        args.package,
        args.out,
        model_path=args.model,
        confidence=args.confidence,
        apply_cleanup=not args.no_cleanup,
        opening_fraction=args.opening_fraction,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
