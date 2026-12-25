import json
from argparse import Namespace

import cv2
import numpy as np
import pytest
from agent_labels import apply_decisions, check_decisions, make_sheets, pick_sample, quality_report
from import_label_studio import import_label_studio
from review_proposals import ReviewStore

OUTER = [[10, 10], [90, 10], [90, 90], [10, 90]]
INNER = [[30, 30], [60, 30], [60, 60], [30, 60]]


@pytest.fixture
def package(tmp_path):
    root = tmp_path / "package"
    (root / "images").mkdir(parents=True)
    (root / "proposals").mkdir()
    (root / "agent_decisions").mkdir()
    tasks, decisions = [], []
    for number in range(8):
        name, paired = f"img_{number:04d}", number < 4
        cv2.imwrite(str(root / "images" / f"{name}.png"), np.full((100, 100, 3), 200, np.uint8))
        particles = [{"outer": OUTER, "core": INNER if paired else None, "score": 0.9}]
        proposal = {"width": 100, "height": 100, "particles": particles}
        (root / "proposals" / f"{name}.json").write_text(json.dumps(proposal))
        tasks.append({"data": {"image": f"{name}.png", "image_id": name}, "meta": {"image_id": name}, "predictions": []})
        choice = "core_shell_candidate" if paired else "not_core_shell"
        decisions.append({"image_id": name, "choice": choice, "keep": [0] if paired else []})
    (root / "tasks.json").write_text(json.dumps(tasks))
    (root / "agent_decisions" / "a.json").write_text(json.dumps(decisions))
    return root


def options(package):
    return Namespace(
        package=package,
        qc=package.parent / "qc",
        decisions=package / "agent_decisions",
        accepted=2,
        rejected=1,
        seed=1,
        force=False,
        weights="",
        threads=1,
    )


def test_human_sample_is_held_out_and_labelled_as_human(package):
    summary = apply_decisions(options(package))

    automatic = json.loads((package / "result_agent.json").read_text())
    held_out = json.loads((package.parent / "qc" / "tasks.json").read_text())
    ids = [{t["data"]["image_id"] for t in group} for group in (automatic, held_out)]
    assert summary["human_sample"] == 3
    assert not ids[0] & ids[1] and len(ids[0] | ids[1]) == 8
    assert {t["meta"]["reviewed_by"] for t in automatic} == {"agent"}
    assert {t["meta"]["reviewed_by"] for t in held_out} == {"human"}
    coco = import_label_studio(package / "result_agent.json", package / "coco.json")
    assert len(coco["annotations"]) == 4


def test_report_measures_agreement_and_reviews_are_not_overwritten(package):
    args = options(package)
    apply_decisions(args)
    store = ReviewStore(args.qc)
    paired = [item for item in store.listing() if item["polygons"]]
    base = {"width": 100, "height": 100}
    store.save({"id": paired[0]["id"], "choice": "core_shell_candidate", "polygons": paired[0]["polygons"], **base})
    store.save({"id": paired[1]["id"], "choice": "not_core_shell", "polygons": [], **base})

    report = quality_report(args.qc)

    assert report["same_image_decision"] == 0.5
    assert report["mask_precision"] == 0.5 and report["mask_recall"] == 1.0
    assert report["mean_iou"] == 1.0
    with pytest.raises(SystemExit, match="human reviews"):
        apply_decisions(args)


def test_incomplete_or_inconsistent_decisions_are_refused():
    proposals = {"a": {"particles": [{"outer": OUTER, "core": INNER}]}, "b": {"particles": []}}
    tasks = {"a": {}, "b": {}}
    with pytest.raises(SystemExit) as error:
        check_decisions({"a": {"choice": "not_core_shell", "keep": [3]}}, tasks, proposals)
    assert "without a decision" in str(error.value)
    assert "out of range" in str(error.value)
    assert "only core_shell_candidate" in str(error.value)


def test_sample_is_reproducible_and_sheets_cover_every_image(package, tmp_path):
    decisions = {str(n): {"choice": "core_shell_candidate" if n % 2 else "not_core_shell"} for n in range(40)}
    assert pick_sample(decisions, 5, 5, 7) == pick_sample(decisions, 5, 5, 7)

    make_sheets(package, tmp_path / "sheets")
    index = json.loads((tmp_path / "sheets" / "index.json").read_text())
    covered = [d["image_id"] for d in index["detailed"]] + [i for g in index["grids"] for i in g["image_ids"]]
    assert len(covered) == len(set(covered)) == 8
