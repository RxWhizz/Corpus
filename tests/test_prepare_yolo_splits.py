"""Tests for article-level K-fold and instance-balanced splits in prepare_yolo_seg."""

from pathlib import Path

import pytest
from prepare_yolo_seg import apply_fixed_splits, load_fixed_splits, prepare_yolo, split_by_layer


def test_kfold_covers_every_source_exactly_once_as_test_with_zero_leakage():
    group_layers = {f"article_{i:02d}": "real_exact" for i in range(10)}
    group_layers.update({f"rod_{i:02d}": "real_near_rods" for i in range(6)})
    group_layers["other_01"] = "real_near"

    seen_test = set()
    for fold in range(5):
        splits = split_by_layer(group_layers, train_only=("real_near",), folds=5, fold=fold)
        assert splits["other_01"] == "train"
        exact_test = {g for g, s in splits.items() if g.startswith("article_") and s == "test"}
        exact_val = {g for g, s in splits.items() if g.startswith("article_") and s == "val"}
        exact_train = {g for g, s in splits.items() if g.startswith("article_") and s == "train"}
        assert exact_test and exact_val and exact_train
        assert exact_test.isdisjoint(exact_val)
        assert exact_test.isdisjoint(exact_train)
        assert exact_val.isdisjoint(exact_train)
        assert exact_test.isdisjoint(seen_test)
        seen_test.update(exact_test)

    assert seen_test == {f"article_{i:02d}" for i in range(10)}


def test_balanced_split_gives_val_and_test_representative_instance_counts():
    # 10 articles with highly skewed core counts: 2 large, 8 tiny.
    group_layers = {f"art_{i}": "real_exact" for i in range(10)}
    weights = {f"art_{i}": 100 if i < 2 else 5 for i in range(10)}
    splits = split_by_layer(group_layers, held_out=0.2, group_weights=weights)

    test_weight = sum(weights[g] for g, s in splits.items() if s == "test")
    val_weight = sum(weights[g] for g, s in splits.items() if s == "val")
    assert test_weight >= 100
    assert val_weight >= 100


def test_invalid_kfold_arguments_are_rejected():
    with pytest.raises(ValueError, match="folds"):
        split_by_layer({"a": "real_exact", "b": "real_exact", "c": "real_exact"}, folds=2, fold=0)
    with pytest.raises(ValueError, match="folds"):
        split_by_layer({"a": "real_exact", "b": "real_exact", "c": "real_exact"}, folds=3, fold=3)


def test_fixed_splits_keep_known_sources_and_send_new_ones_to_train(tmp_path):
    path = tmp_path / "splits.csv"
    path.write_text("source_id,split\na,train\nb,val\nc,test\n", encoding="utf-8")
    splits = apply_fixed_splits({"a", "b", "c", "new"}, load_fixed_splits(path))
    assert splits == {"a": "train", "b": "val", "c": "test", "new": "train"}


def test_fixed_splits_fail_when_a_held_out_source_is_missing():
    with pytest.raises(SystemExit, match="missing"):
        apply_fixed_splits({"a", "b"}, {"a": "train", "b": "val", "c": "test"})


@pytest.mark.parametrize("rows", ["a,train\na,val\nb,test\n", "a,other\n", "a,train\nb,val\n"])
def test_fixed_splits_reject_inconsistent_files(tmp_path, rows):
    path = tmp_path / "splits.csv"
    path.write_text("source_id,split\n" + rows, encoding="utf-8")
    with pytest.raises(SystemExit):
        load_fixed_splits(path)


def test_fixed_splits_cannot_be_mixed_with_other_split_modes():
    with pytest.raises(SystemExit, match="fixed-splits"):
        prepare_yolo("unused.json", "unused", by_layer=True, fixed_splits="splits.csv")


def test_v10_splits_file_is_valid():
    fixed = load_fixed_splits(Path(__file__).resolve().parents[1] / "configs" / "splits_v10.csv")
    assert [list(fixed.values()).count(name) for name in ("train", "val", "test")] == [45, 9, 9]
