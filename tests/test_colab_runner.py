"""The Colab runner must keep cores inside shells and score the held-out test sources."""

import json
import sys
import types
from argparse import Namespace

import colab_run_training
import pytest


@pytest.fixture
def calls(monkeypatch):
    seen = {"train": [], "val": []}

    class FakeYOLO:
        def __init__(self, weights):
            self.weights = weights

        def train(self, **options):
            seen["train"].append(options)
            folder = colab_run_training.Path(options["project"]) / options["name"] / "weights"
            folder.mkdir(parents=True)
            (folder / "best.pt").write_text("weights", encoding="utf-8")

        def val(self, **options):
            seen["val"].append({**options, "weights": self.weights})
            return types.SimpleNamespace(results_dict={"metrics/mAP50(M)": 0.5})

    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=FakeYOLO))
    return seen


def options(tmp_path, **changes):
    values = {
        "full": True, "smoke_only": False, "full_model": "full.pt", "smoke_model": "smoke.pt",
        "fallback_model": "smoke.pt", "project": str(tmp_path / "runs"), "epochs": 2, "batch": 4,
        "smoke_batch": 2, "name": "run", "imgsz": 64, "patience": 1, "device": "cpu",
    }
    return Namespace(**{**values, **changes})


def test_masks_are_not_merged_so_the_shell_keeps_its_core(tmp_path, calls):
    colab_run_training.train(tmp_path, options(tmp_path))
    assert calls["train"][0]["overlap_mask"] is False
    assert calls["train"][0]["flipud"] == 0.0
    assert calls["train"][0]["degrees"] == 0.0


def test_full_training_scores_the_best_weights_on_the_test_split(tmp_path, calls):
    (tmp_path / "images" / "test").mkdir(parents=True)
    (tmp_path / "images" / "test" / "a.png").touch()
    colab_run_training.train(tmp_path, options(tmp_path))
    assert calls["val"][0]["split"] == "test"
    assert calls["val"][0]["overlap_mask"] is False
    assert calls["val"][0]["weights"].endswith("best.pt")
    report = tmp_path / "runs" / "run" / "test_metrics.json"
    assert json.loads(report.read_text(encoding="utf-8")) == {"metrics/mAP50(M)": 0.5}


def test_the_smoke_run_leaves_the_test_split_alone(tmp_path, calls):
    (tmp_path / "images" / "test").mkdir(parents=True)
    (tmp_path / "images" / "test" / "a.png").touch()
    colab_run_training.train(tmp_path, options(tmp_path, smoke_only=True))
    assert calls["val"] == []


def test_tem_augmentations_seed_save_period_and_weights_are_forwarded(tmp_path, calls):
    colab_run_training.train(
        tmp_path,
        options(
            tmp_path,
            weights="emps_particle_best.pt",
            seed=7,
            flipud=0.5,
            degrees=180.0,
            save_period=15,
            time=2.5,
        ),
    )
    train_call = calls["train"][0]
    assert train_call["seed"] == 7
    assert train_call["flipud"] == 0.5
    assert train_call["degrees"] == 180.0
    assert train_call["save_period"] == 15
    assert train_call["time"] == 2.5
    assert train_call["overlap_mask"] is False
