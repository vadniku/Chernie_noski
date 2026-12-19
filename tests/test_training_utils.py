"""Проверки подготовки train/validation-срезов и нормализации входов."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pipeline import training_utils


def _write_train(path) -> None:
    frame = pd.DataFrame(
        [
            ("sA", "a1", 5, 0, 1.0, 1.0, 10, 1),
            ("sA", "a2", 5, 0, 0.0, 3.0, 20, 2),
            ("sB", "b1", 2, 1, 0.0, 5.0, 10, 1),
            ("sB", "b2", 2, 1, 0.0, 7.0, 20, 2),
            ("sC", "c1", 7, 2, 2.0, 9.0, 30, 1),
            ("sC", "c2", 7, 2, 0.0, 11.0, 30, 2),
            ("sD", "d1", 3, 0, 0.0, 13.0, 10, 2),
            ("sD", "d2", 3, 1, 3.0, 15.0, 20, 1),
        ],
        columns=[
            "search_id",
            "item_id",
            "group",
            "day",
            "target",
            "x",
            "category",
            "location_id",
        ],
    )
    frame.to_parquet(path, index=False)


def test_fit_input_normalizer_handles_nan_constant_and_mappings() -> None:
    frame = pd.DataFrame(
        {
            "x": [1.0, 2.0, np.nan],
            "const": [5.0, 5.0, 5.0],
            "category": [3, 1, 2],
        }
    )
    center, scale, mappings = training_utils.fit_input_normalizer(
        frame, ["x", "const"], ["category"]
    )
    assert center.tolist() == pytest.approx([1.5, 5.0])
    assert scale.tolist() == pytest.approx([0.5, 1.0])
    assert mappings == {"category": {1: 1, 2: 2, 3: 3}}


def test_prepare_training_split_selects_positive_searches_and_sorts(tmp_path) -> None:
    path = tmp_path / "train.parquet"
    _write_train(path)
    prepared = training_utils.prepare_training_split(
        path, ["x"], ["category", "location_id"], max_day=1
    )
    assert prepared.row_count == 4
    assert prepared.search_count == 2
    assert prepared.groups.tolist() == [3, 3, 5, 5]
    assert prepared.starts.tolist() == [0, 2]
    assert prepared.sizes.tolist() == [2, 2]
    assert prepared.targets.tolist() == pytest.approx([0.0, 3.0, 1.0, 0.0])
    assert prepared.positive_searches.tolist() == [0, 1]
    assert prepared.center.tolist() == pytest.approx([8.0])
    assert prepared.scale.tolist() == pytest.approx([np.sqrt(37.0)])
    assert prepared.numeric.dtype == np.float32
    assert prepared.numeric.shape == (4, 2)
    expected_x = (np.array([13.0, 15.0, 1.0, 3.0]) - 8.0) / np.sqrt(37.0)
    assert prepared.numeric[:, 0] == pytest.approx(expected_x, abs=1e-6)
    assert prepared.numeric[:, 1].tolist() == [0.0, 0.0, 0.0, 0.0]
    assert prepared.categorical.tolist() == [[1, 2], [2, 1], [1, 1], [2, 2]]
    assert prepared.mappings == {
        "category": {10: 1, 20: 2},
        "location_id": {1: 1, 2: 2},
    }


def test_prepare_training_split_rejects_missing_days(tmp_path) -> None:
    path = tmp_path / "train.parquet"
    _write_train(path)
    with pytest.raises(ValueError, match="train-дни"):
        training_utils.prepare_training_split(
            path, ["x"], ["category", "location_id"], max_day=4
        )


def test_prepare_inference_split_keeps_features_aligned_after_group_sort(
    tmp_path,
) -> None:
    path = tmp_path / "validation.parquet"
    pd.DataFrame(
        [
            ("s0", "i0", 30, 4, 0.0, 4.0, 3, 30),
            ("s1", "i1", 10, 4, 1.0, 1.0, 1, 10),
            ("s2", "i2", 20, 4, 0.0, 2.0, 2, 20),
            ("s3", "i3", 10, 3, 0.0, 9.0, 1, 10),
            ("s4", "i4", 10, 4, 0.0, 3.0, 1, 11),
        ],
        columns=[
            "search_id",
            "item_id",
            "group",
            "day",
            "target",
            "x",
            "category",
            "location_id",
        ],
    ).to_parquet(path, index=False)

    mappings = {
        "category": {1: 1, 2: 2, 3: 3},
        "location_id": {10: 1, 11: 2, 20: 3, 30: 4},
    }
    prepared = training_utils.prepare_inference_split(
        path,
        ["x"],
        ["category", "location_id"],
        center=np.array([0.0], dtype=np.float32),
        scale=np.array([1.0], dtype=np.float32),
        mappings=mappings,
        has_target=True,
        day=4,
        label="Validation",
    )
    assert prepared.metadata["item_id"].tolist() == ["i1", "i4", "i2", "i0"]
    assert prepared.groups.tolist() == [10, 10, 20, 30]
    assert prepared.starts.tolist() == [0, 2, 3]
    assert prepared.sizes.tolist() == [2, 1, 1]
    assert prepared.numeric.shape == (4, 2)
    assert prepared.numeric[:, 0].tolist() == pytest.approx([1.0, 3.0, 2.0, 4.0])
    assert prepared.numeric[:, 1].tolist() == [0.0, 0.0, 0.0, 0.0]
    assert prepared.categorical.tolist() == [[1, 1], [1, 2], [2, 3], [3, 4]]


def test_prepare_inference_split_without_target_handles_full_unsorted_table(
    tmp_path,
) -> None:
    path = tmp_path / "test.parquet"
    pd.DataFrame(
        [
            ("s2", "i2", 20, 8, 2.0, 2, 20),
            ("s1", "i1", 10, 8, 1.0, 1, 10),
        ],
        columns=[
            "search_id",
            "item_id",
            "group",
            "day",
            "x",
            "category",
            "location_id",
        ],
    ).to_parquet(path, index=False)
    prepared = training_utils.prepare_inference_split(
        path,
        ["x"],
        ["category", "location_id"],
        center=np.array([0.0], dtype=np.float32),
        scale=np.array([1.0], dtype=np.float32),
        mappings={"category": {1: 1, 2: 2}, "location_id": {10: 1, 20: 2}},
        has_target=False,
        label="Test",
    )
    assert prepared.metadata["item_id"].tolist() == ["i1", "i2"]
    assert prepared.groups.tolist() == [10, 20]
    assert prepared.numeric[:, 0].tolist() == pytest.approx([1.0, 2.0])
    assert prepared.categorical.tolist() == [[1, 1], [2, 2]]
