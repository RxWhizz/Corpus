import json

import cv2
import numpy as np
from import_label_studio import import_label_studio
from propose_masks_sam import background_level, dark_core_seed, image_choice, task_with_proposal
from review_proposals import ReviewStore

SHAPE = (200, 200)


def disk(radius):
    yy, xx = np.mgrid[: SHAPE[0], : SHAPE[1]]
    return np.hypot(xx - 100, yy - 100), np.hypot(xx - 100, yy - 100) <= radius


def evidence(gray, outer):
    noise = np.random.default_rng(0).normal(0, 3, SHAPE)
    gray = cv2.medianBlur(np.clip(gray + noise, 0, 255).astype(np.uint8), 5)
    _, metrics = dark_core_seed(gray, outer, background_level(gray, outer))
    return metrics["ok"], metrics


def test_core_shell_particle_gets_a_core():
    distance, outer = disk(60)
    gray = np.full(SHAPE, 200.0)
    gray[outer] = 150
    gray[distance <= 30] = 50

    ok, metrics = evidence(gray, outer)

    assert ok, metrics
    assert abs(metrics["ratio"] - 0.25) < 0.05


def test_core_inside_thick_dark_silica_is_found():
    distance, outer = disk(80)
    thickness = np.sqrt(np.clip(1 - (distance / 80) ** 2, 0, 1))
    gray = 215 - 120 * thickness
    gray[distance <= 40] -= 40

    ok, metrics = evidence(gray, outer)

    assert ok, metrics


def test_solid_sphere_does_not_get_a_core():
    distance, outer = disk(60)
    thickness = np.sqrt(np.clip(1 - (distance / 60) ** 2, 0, 1))

    ok, metrics = evidence(200 - 150 * thickness, outer)

    assert not ok, metrics


def test_uniform_and_hollow_particles_do_not_get_a_core():
    distance, outer = disk(60)
    uniform = np.where(outer, 60.0, 200.0)
    hollow = np.where(outer, 90.0, 200.0)
    hollow[distance <= 40] = 150

    assert not evidence(uniform, outer)[0]
    assert not evidence(hollow, outer)[0]


def test_dark_corner_touching_the_outline_is_not_a_core():
    _, outer = disk(60)
    gray = np.where(outer, 150.0, 200.0)
    gray[outer & (np.mgrid[: SHAPE[0], : SHAPE[1]][1] < 75)] = 50

    assert not evidence(gray, outer)[0]


def test_proposals_are_predictions_and_neutral_label_is_not_imported(tmp_path):
    square = [[10, 10], [90, 10], [90, 90], [10, 90]]
    inner = [[30, 30], [60, 30], [60, 60], [30, 60]]
    proposal = {
        "width": 100,
        "height": 100,
        "particles": [
            {"outer": square, "core": inner, "score": 0.9},
            {"outer": inner, "core": None, "score": 1.0},
        ],
    }
    task = task_with_proposal({"data": {"image": "a.png"}, "meta": {"image_id": "a"}}, proposal)

    assert image_choice(proposal) == "core_shell_candidate"
    assert "annotations" not in task

    export = tmp_path / "result.json"
    export.write_text(json.dumps([task]), encoding="utf-8")
    assert import_label_studio(export, tmp_path / "unreviewed.json")["annotations"] == []

    task["annotations"] = [{"result": task["predictions"][0]["result"]}]
    export.write_text(json.dumps([task]), encoding="utf-8")
    imported = import_label_studio(export, tmp_path / "reviewed.json")["annotations"]
    assert sorted(item["category_id"] for item in imported) == [0, 1]


def test_reviewer_exports_only_decided_tasks(tmp_path):
    square = [[10, 10], [90, 10], [90, 90], [10, 90]]
    inner = [[30, 30], [60, 30], [60, 60], [30, 60]]
    proposal = {"width": 100, "height": 100, "particles": [{"outer": square, "core": inner, "score": 0.9}]}
    tasks = [
        task_with_proposal({"data": {"image": f"{name}.png", "image_id": name}, "meta": {"image_id": name}}, proposal)
        for name in ("a", "b")
    ]
    (tmp_path / "tasks.json").write_text(json.dumps(tasks), encoding="utf-8")
    store = ReviewStore(tmp_path)
    polygons = store.listing()[0]["polygons"]

    store.save({"id": "a", "choice": "core_shell_candidate", "width": 100, "height": 100, "polygons": polygons})

    coco = import_label_studio(tmp_path / "result.json", tmp_path / "coco.json")
    assert len(coco["images"]) == 1
    assert sorted(item["category_id"] for item in coco["annotations"]) == [0, 1]
    assert [item["reviewed"] for item in ReviewStore(tmp_path).listing()] == [True, False]
