"""Проверки метрики NDCG, нормировки скоров, батчей и подготовки входов."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from avito_ranker.listwise_transformer import (
    SEARCH_BATCH_SIZE,
    iter_search_batches,
    prepare_model_inputs,
    prepare_numeric,
    search_bounds,
)
from pipeline.audit import max_abs_difference
from pipeline.training_utils import NDCGEvaluator, zscore_within_search


def test_ndcg_matches_exact_stepik_formula_and_skips_zero_gain_searches() -> None:
    groups = np.array([0, 0, 0, 1, 1, 1, 2, 2])
    items = np.array(["a", "b", "c", "d", "e", "f", "x", "y"])
    gain = np.array([3.0, 2.0, 1.0, 0.0, 2.0, 0.0, 0.0, 0.0])
    evaluator = NDCGEvaluator(groups, items, gain)
    assert int(evaluator.valid.sum()) == 2

    perfect = evaluator(gain)
    assert perfect[0] == pytest.approx(1.0)
    assert perfect[1] == 2

    bad_scores = np.array([1.0, 2.0, 3.0, 2.0, 0.0, 1.0, 10.0, -10.0])
    actual_first = 1.0 + 2.0 / math.log2(3.0) + 3.0 / 2.0
    ideal_first = 3.0 + 2.0 / math.log2(3.0) + 1.0 / 2.0
    # Во втором поиске положительный item «e» оказывается на третьей позиции.
    actual_second = 2.0 / math.log2(4.0)
    ideal_second = 2.0
    expected = 0.5 * (
        actual_first / ideal_first + actual_second / ideal_second
    )
    ndcg, valid = evaluator(bad_scores)
    assert ndcg == pytest.approx(expected)
    assert valid == 2


def test_ndcg_tie_breaking_uses_item_id_order() -> None:
    groups = np.array([0, 0])
    evaluator = NDCGEvaluator(
        groups, np.array(["b", "a"]), np.array([0.0, 2.0])
    )
    score, _ = evaluator(np.array([1.0, 1.0]))
    assert score == pytest.approx(1.0)

    evaluator_other = NDCGEvaluator(
        np.array([0, 0]), np.array(["a", "b"]), np.array([0.0, 2.0])
    )
    score_other, _ = evaluator_other(np.array([1.0, 1.0]))
    assert score_other == pytest.approx((2.0 / math.log2(3.0)) / 2.0)


def test_ndcg_rejects_empty_valid_set_and_invalid_scores() -> None:
    with pytest.raises(ValueError):
        NDCGEvaluator(np.array([0, 0]), np.array(["a", "b"]), np.zeros(2))
    evaluator = NDCGEvaluator(
        np.array([0, 1]), np.array(["a", "b"]), np.array([1.0, 1.0])
    )
    with pytest.raises(ValueError):
        evaluator(np.array([1.0, np.nan]))
    with pytest.raises(ValueError):
        evaluator(np.array([1.0, 2.0, 3.0]))


def test_search_bounds_and_zscore_within_search() -> None:
    groups = np.array([5, 5, 5, 7, 9, 9])
    starts, sizes = search_bounds(groups)
    assert starts.tolist() == [0, 3, 4]
    assert sizes.tolist() == [3, 1, 2]

    scores = np.array([1.0, 2.0, 3.0, 5.0, 2.0, 4.0])
    normalized = zscore_within_search(scores, groups)
    first = (scores[:3] - 2.0) / np.sqrt(2.0 / 3.0)
    assert normalized[:3] == pytest.approx(first)
    assert normalized[3] == pytest.approx(0.0)
    assert normalized[4:5].tolist() == pytest.approx([-1.0])
    assert normalized[5:6].tolist() == pytest.approx([1.0])
    for group in (5, 7, 9):
        values = normalized[groups == group]
        assert float(values.mean()) == pytest.approx(0.0, abs=1e-12)
        if group != 7:
            assert float(values.std()) == pytest.approx(1.0)


def test_search_bounds_rejects_empty_and_unsorted_groups() -> None:
    with pytest.raises(ValueError, match="Пустой"):
        search_bounds(np.array([], dtype=np.int64))
    with pytest.raises(ValueError, match="отсортированы"):
        search_bounds(np.array([0, 2, 1]))
    with pytest.raises(ValueError):
        zscore_within_search(np.array([1.0, 2.0]), np.array([1, 0]))


def test_prepare_numeric_applies_log_scaling_and_nan_handling() -> None:
    frame = pd.DataFrame(
        {
            "item_age_days": [3.0, np.inf, -1.0],
            "user_views_7d": [4.0, -3.0, np.nan],
            "price_vs_user_logcat_median_7d": [-5.0, 2.0, np.inf],
            "pctr": [0.5, np.nan, 0.1],
        }
    )
    values = prepare_numeric(
        frame,
        [
            "item_age_days",
            "user_views_7d",
            "price_vs_user_logcat_median_7d",
            "pctr",
        ],
    )
    assert values.dtype == np.float32
    assert values[0, 0] == pytest.approx(np.log1p(3.0))
    assert np.isnan(values[1, 0])
    assert values[2, 0] == pytest.approx(-np.log1p(1.0))
    assert values[0, 1] == pytest.approx(np.log1p(4.0))
    assert values[1, 1] == pytest.approx(-np.log1p(3.0))
    assert np.isnan(values[2, 1])
    assert values[0, 2] == pytest.approx(-5.0)
    assert values[1, 2] == pytest.approx(2.0)
    assert np.isnan(values[2, 2])
    assert values[0, 3] == pytest.approx(0.5)
    assert np.isnan(values[1, 3])


def test_prepare_model_inputs_adds_missing_indicators_and_clips_outliers() -> None:
    frame = pd.DataFrame(
        {
            "x": [0.0, 5.0, 1e9, np.nan],
            "category": [1, 2, 999, 1],
            "location_id": [10, 10, 20, 10],
        }
    )
    numeric, categorical = prepare_model_inputs(
        frame,
        ["x"],
        center=np.array([5.0], dtype=np.float32),
        scale=np.array([5.0], dtype=np.float32),
        mappings={
            "category": {1: 1, 2: 2},
            "location_id": {10: 1, 20: 2},
        },
    )
    assert numeric.shape == (4, 2)
    assert numeric[:3, 0].tolist() == pytest.approx([-1.0, 0.0, 10.0])
    assert numeric[3, 0] == 0.0
    assert numeric[:, 1].tolist() == pytest.approx([0.0, 0.0, 0.0, 1.0])
    assert categorical.tolist() == [[1, 1], [2, 1], [0, 2], [1, 1]]


def test_iter_search_batches_covers_every_row_once_and_respects_buckets() -> None:
    sizes = np.array([1 + (index % 17) for index in range(300)], dtype=np.int64)
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    starts = starts.astype(np.int64)
    seen: list[np.ndarray] = []
    batch_count = 0
    for rows, padding in iter_search_batches(
        starts, sizes, np.arange(len(sizes))
    ):
        batch_count += 1
        unpadded = rows[~padding]
        seen.append(unpadded)
        search_ids = np.searchsorted(starts, unpadded, side="right") - 1
        bucket = (sizes[search_ids] - 1) // 8
        assert int(bucket.min()) == int(bucket.max())
        assert rows.shape[1] == int(sizes[np.unique(search_ids)].max())
        assert rows.shape[0] <= SEARCH_BATCH_SIZE
    covered = np.concatenate(seen)
    assert np.array_equal(np.sort(covered), np.arange(int(sizes.sum())))
    assert batch_count >= math.ceil(len(sizes) / SEARCH_BATCH_SIZE)

    rng_first = np.random.default_rng(123)
    rng_second = np.random.default_rng(123)
    first = [
        (rows.copy(), padding.copy())
        for rows, padding in iter_search_batches(
            starts, sizes, np.arange(len(sizes)), rng_first
        )
    ]
    second = [
        (rows.copy(), padding.copy())
        for rows, padding in iter_search_batches(
            starts, sizes, np.arange(len(sizes)), rng_second
        )
    ]
    assert len(first) == len(second)
    for (left_rows, left_padding), (right_rows, right_padding) in zip(
        first, second, strict=True
    ):
        assert np.array_equal(left_rows, right_rows)
        assert np.array_equal(left_padding, right_padding)


def test_audit_max_abs_difference_rejects_nonfinite_and_shape_mismatch() -> None:
    expected = np.array([1.0, 2.0], dtype=np.float64)
    assert max_abs_difference(expected, expected) == 0.0
    assert max_abs_difference(expected, expected + 0.5) == pytest.approx(0.5)
    assert max_abs_difference(expected, np.array([1.0])) == float("inf")
    with_nan = np.array([1.0, np.nan])
    assert max_abs_difference(with_nan, with_nan) == float("inf")
    assert max_abs_difference(with_nan, expected) == float("inf")
    with_inf = np.array([1.0, np.inf])
    assert max_abs_difference(with_inf, with_inf) == float("inf")
