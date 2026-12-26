import csv
import json
from argparse import Namespace
from pathlib import Path

from audit_labeling_readiness import readiness_audit
from build_review_batch import build_review_batch
from export_label_studio_package import export_package
from import_label_studio import import_label_studio
from ingest_sources import ingest_sources
from PIL import Image
from prepare_yolo_seg import prepare_yolo


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def png(path, shade=180):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (120, 100), (shade, shade, shade)).save(path)
    return path


def test_ingest_blocks_unofficial_mirrors_even_in_dry_run(tmp_path):
    sources = tmp_path / "sources.csv"
    write_csv(
        sources,
        [
            {
                "source_id": "bad",
                "url": "https://annas-archive.org/example.pdf",
                "license": "CC BY 4.0",
                "license_url": "https://creativecommons.org/licenses/by/4.0/",
            },
            {
                "source_id": "ok",
                "url": "https://www.mdpi.com/example.pdf",
                "license": "CC BY 4.0",
                "license_url": "https://creativecommons.org/licenses/by/4.0/",
            },
        ],
    )
    result = ingest_sources(sources, tmp_path / "out", dry_run=True)
    statuses = {row["source_id"]: row["status"] for row in result["rows"]}
    assert statuses["bad"] == "blocked"
    assert statuses["ok"] == "would_download"


def test_build_review_batch_deduplicates_exact_images(tmp_path):
    source = png(tmp_path / "figures" / "source_a" / "001_01.png")
    duplicate = tmp_path / "figures" / "source_a" / "001_02.png"
    duplicate.write_bytes(source.read_bytes())
    triage = tmp_path / "triaged"
    write_csv(
        triage / "figure_triage_manifest.csv",
        [
            {
                "source_pdf": "Au@SiO2 paper",
                "page": "1",
                "image_path": str(source),
                "crop_path": str(source),
                "tile_path": "",
                "classification": "tem",
                "confidence": "0.80",
                "panel_label": "",
                "scale_bar_detected": "true",
                "is_multipanel": "false",
                "is_crowded": "false",
                "review_status": "auto_candidate",
                "reason": "TEM",
            },
            {
                "source_pdf": "Au@SiO2 paper",
                "page": "1",
                "image_path": str(duplicate),
                "crop_path": str(duplicate),
                "tile_path": "",
                "classification": "tem",
                "confidence": "0.80",
                "panel_label": "",
                "scale_bar_detected": "true",
                "is_multipanel": "false",
                "is_crowded": "false",
                "review_status": "auto_candidate",
                "reason": "TEM",
            },
        ],
    )
    result = build_review_batch(triage, tmp_path / "review")
    assert result["images"] == 1
    assert result["duplicates"] == 1
    rows = list(csv.DictReader((tmp_path / "review" / "core_shell_review_manifest.csv").open(encoding="utf-8")))
    assert rows[0]["review_label"] == "core_shell_candidate"


def test_export_label_studio_package_excludes_not_core_shell(tmp_path):
    review = tmp_path / "review"
    png(review / "images" / "good.png")
    png(review / "images" / "bad.png")
    write_csv(
        review / "core_shell_review_manifest.csv",
        [
            {
                "image_id": "good",
                "file_name": "good.png",
                "file_path": str(review / "images" / "good.png"),
                "review_label": "core_shell_candidate",
                "send_to_label_studio": "yes",
                "codex_prelabel_confidence": "0.8",
            },
            {
                "image_id": "bad",
                "file_name": "bad.png",
                "file_path": str(review / "images" / "bad.png"),
                "review_label": "not_core_shell",
                "send_to_label_studio": "no",
                "codex_prelabel_confidence": "0.9",
            },
        ],
    )
    result = export_package(review, tmp_path / "label_studio")
    tasks = json.loads((tmp_path / "label_studio" / "tasks.json").read_text(encoding="utf-8"))
    assert result["tasks"] == 1
    assert tasks[0]["data"]["image"].startswith("/data/local-files/?d=")
    assert (tmp_path / "label_studio" / "label_config.xml").exists()


def test_import_label_studio_polygon_export_to_coco(tmp_path):
    image_root = tmp_path / "images"
    png(image_root / "image_001.png")
    export = tmp_path / "label_studio_export.json"
    export.write_text(
        json.dumps(
            [
                {
                    "id": 1,
                    "data": {"image": "/data/local-files/?d=image_001.png", "image_id": "image_001"},
                    "meta": {"image_id": "image_001", "license": "CC0-1.0", "license_status": "accepted"},
                    "annotations": [
                        {
                            "result": [
                                {
                                    "from_name": "image_review",
                                    "to_name": "image",
                                    "type": "choices",
                                    "value": {"choices": ["core_shell_candidate"]},
                                },
                                {
                                    "from_name": "particle_masks",
                                    "to_name": "image",
                                    "type": "polygonlabels",
                                    "original_width": 120,
                                    "original_height": 100,
                                    "value": {
                                        "polygonlabels": ["Au_core"],
                                        "points": [[25, 25], [75, 25], [75, 75], [25, 75]],
                                    },
                                },
                                {
                                    "from_name": "particle_masks",
                                    "to_name": "image",
                                    "type": "polygonlabels",
                                    "original_width": 120,
                                    "original_height": 100,
                                    "value": {
                                        "polygonlabels": ["SiO2_outer"],
                                        "points": [[10, 10], [90, 10], [90, 90], [10, 90]],
                                    },
                                },
                            ]
                        }
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )
    payload = import_label_studio(export, tmp_path / "coco.json", image_root=image_root)
    assert len(payload["images"]) == 1
    assert len(payload["annotations"]) == 2
    assert {annotation["category_id"] for annotation in payload["annotations"]} == {0, 1}
    assert payload["annotations"][0]["segmentation"][0][0:2] == [30.0, 25.0]


def test_import_prefers_the_article_over_the_file_it_came_from(tmp_path):
    metas = [
        {"image_id": "a", "source_pdf": "bundle", "source_id": "10.1000/first"},
        {"image_id": "b", "source_pdf": "bundle", "source_id": "10.1000/second"},
        {"image_id": "c", "source_pdf": "bundle"},
    ]
    export = tmp_path / "export.json"
    export.write_text(json.dumps([{"meta": meta} for meta in metas]), encoding="utf-8")

    payload = import_label_studio(export, tmp_path / "coco.json")

    assert [image["source_id"] for image in payload["images"]] == ["10.1000/first", "10.1000/second", "bundle"]


def test_readiness_audit_reports_label_studio_ready(tmp_path):
    triage = tmp_path / "triaged"
    review = tmp_path / "review"
    label_studio = tmp_path / "label_studio"
    image = png(triage / "tem_candidates" / "paper_001.png")
    write_csv(
        triage / "figure_triage_manifest.csv",
        [
            {
                "source_pdf": "Au@SiO2 paper",
                "page": "1",
                "image_path": str(image),
                "crop_path": str(image),
                "tile_path": "",
                "classification": "tem",
                "confidence": "0.80",
                "panel_label": "",
                "scale_bar_detected": "true",
                "is_multipanel": "false",
                "is_crowded": "false",
                "review_status": "auto_candidate",
                "reason": "TEM Au@SiO2",
            }
        ],
    )
    build_review_batch(triage, review)
    export_package(review, label_studio)

    result = readiness_audit(
        Namespace(
            triage=str(triage),
            review_batch=str(review),
            label_studio=str(label_studio),
            label_studio_export=str(label_studio / "result.json"),
            coco=str(tmp_path / "coco.json"),
            yolo=str(tmp_path / "yolo"),
            bundle=str(tmp_path / "bundle.zip"),
            report=str(tmp_path / "readiness.md"),
        )
    )

    assert result["ok"]
    assert result["deliverable"]["state"] == "ready_for_labeling"
    assert result["label_studio_package"]["tasks"] == 1
    assert (tmp_path / "readiness.md").exists()


def test_prepare_yolo_requires_both_core_shell_classes(tmp_path):
    image_root = tmp_path / "images"
    both = png(image_root / "both.png")
    core_only = png(image_root / "core_only.png")
    coco = tmp_path / "coco.json"
    square = [10, 10, 80, 10, 80, 80, 10, 80]
    coco.write_text(
        json.dumps(
            {
                "images": [
                    {"id": 1, "file_name": str(both), "width": 120, "height": 100, "source_id": "source_a"},
                    {"id": 2, "file_name": str(core_only), "width": 120, "height": 100, "source_id": "source_b"},
                ],
                "annotations": [
                    {"id": 1, "image_id": 1, "category_id": 0, "segmentation": [square], "attributes": {}},
                    {"id": 2, "image_id": 1, "category_id": 1, "segmentation": [square], "attributes": {}},
                    {"id": 3, "image_id": 2, "category_id": 0, "segmentation": [square], "attributes": {}},
                ],
                "categories": [
                    {"id": 0, "name": "Au_core"},
                    {"id": 1, "name": "SiO2_outer"},
                ],
            }
        ),
        encoding="utf-8",
    )

    result = prepare_yolo(coco, tmp_path / "yolo")

    assert result["images"] == 1
    assert result["class_counts"] == {"Au_core": 1, "SiO2_outer": 1}
    assert "requires both Au_core and SiO2_outer" in (tmp_path / "yolo" / "prepare_warnings.txt").read_text(
        encoding="utf-8"
    )


def test_prepare_yolo_splits_only_sources_with_ready_labels(tmp_path):
    square = [10, 10, 80, 10, 80, 80, 10, 80]
    ready, pending = {}, {"review_status": "needs_review"}
    both = [(0, ready), (1, ready)]
    labelled = {f"labelled_{n}": both for n in range(4)}
    without_ready_labels = {
        # With four, ranking every source left val empty for these names.
        **{f"empty_{n}": [] for n in range(4)},
        "pending": [(0, pending), (1, pending)],
        "core_only": [(0, ready)],
    }

    def exported_splits(name, sources):
        images, annotations = [], []
        for image_id, (source, labels) in enumerate(sources.items(), start=1):
            path = png(tmp_path / "images" / f"{source}.png")
            images.append(
                {"id": image_id, "file_name": str(path), "width": 120, "height": 100, "source_id": source}
            )
            for category_id, attributes in labels:
                annotations.append(
                    {
                        "id": len(annotations) + 1,
                        "image_id": image_id,
                        "category_id": category_id,
                        "segmentation": [square],
                        "attributes": attributes,
                    }
                )
        categories = [{"id": 0, "name": "Au_core"}, {"id": 1, "name": "SiO2_outer"}]
        coco = tmp_path / f"{name}.json"
        coco.write_text(
            json.dumps({"images": images, "annotations": annotations, "categories": categories}), encoding="utf-8"
        )
        prepare_yolo(coco, tmp_path / name)
        with (tmp_path / name / "manifest.csv").open(encoding="utf-8", newline="") as handle:
            return {row["source_id"]: row["split"] for row in csv.DictReader(handle)}

    expected = exported_splits("labelled_only", labelled)
    assert sorted(expected.values()) == ["train", "train", "train", "val"]
    assert exported_splits("mixed", {**without_ready_labels, **labelled}) == expected


def test_review_batch_reads_manifests_written_on_windows(tmp_path):
    triage = tmp_path / "triaged"
    (triage / "tem").mkdir(parents=True)
    png(triage / "tem" / "a.png")
    windows_path = str(triage / "tem" / "a.png").replace("/", "\\")
    write_csv(
        triage / "figure_triage_manifest.csv",
        [{"crop_path": windows_path, "classification": "tem", "confidence": "0.9", "source_pdf": "paper"}],
    )

    result = build_review_batch(triage, tmp_path / "batch")

    assert result["images"] == 1
