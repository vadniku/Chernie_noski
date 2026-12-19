"""Проверки причинной сборки агрегатов и target encoding по прошлым дням."""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from pipeline import build_features
from pipeline import causal_features

N_CODES = {
    "query_code": 4,
    "title_code": 4,
    "item_code": 4,
    "category_code": 2,
    "location_code": 2,
    "cat_loc_code": 4,
}


def _make_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.DataFrame(
        [
            # day 0
            (0, 3.0, 0, 0, 0, 0, 0, 0, 0, 10.0, 0.10, 1.0),
            (0, 0.0, 0, 0, 1, 1, 1, 1, 1, 20.0, 0.20, 2.0),
            # day 1
            (1, 1.0, 1, 0, 0, 0, 0, 0, 0, 12.0, 0.15, 1.5),
            (1, 0.0, 1, 1, 0, 2, 2, 2, 2, 30.0, 0.30, 3.0),
            # day 2
            (2, 2.0, 2, 0, 0, 0, 0, 0, 0, 14.0, 0.20, 2.0),
            (2, 0.0, 2, 1, 1, 3, 1, 1, 2, 22.0, 0.05, 2.5),
        ],
        columns=[
            "day",
            "target",
            "group",
            "category_code",
            "location_code",
            "cat_loc_code",
            "query_code",
            "title_code",
            "item_code",
            "log_price",
            "pctr",
            "log_age",
        ],
    )
    test = pd.DataFrame(
        [
            (1.0, 3, 0, 0, 0, 0, 0, 0, 11.0, 0.12, 1.2),
            (1.0, 4, 1, 1, 3, 3, 3, 3, 25.0, 0.25, 2.8),
        ],
        columns=[
            "day",
            "group",
            "category_code",
            "location_code",
            "cat_loc_code",
            "query_code",
            "title_code",
            "item_code",
            "log_price",
            "pctr",
            "log_age",
        ],
    )
    return train, test


def _metadata_path(tmp_path) -> object:
    path = tmp_path / "feature_metadata.json"
    path.write_text(json.dumps({"n_codes": N_CODES}), encoding="utf-8")
    return path


def _expected_smoothed(
    count: float,
    gain_sum: float,
    click_sum: float,
    contact_sum: float,
    prior: dict[str, float],
    alpha_gain: float,
    alpha_contact: float,
) -> tuple[float, float, float, float, float]:
    gain = (gain_sum + alpha_gain * prior["gain"]) / (count + alpha_gain)
    click = (click_sum + alpha_gain * prior["click"]) / (count + alpha_gain)
    contact = (
        contact_sum + alpha_contact * prior["contact"]
    ) / (count + alpha_contact)
    return gain, click, contact, math.log1p(count), float(count > 0)


def test_aggregates_day0_are_zero_and_future_days_see_only_prior_rows(
    tmp_path,
) -> None:
    train, test = _make_frames()
    output_train, output_test = causal_features.add_expanding_aggregates(
        train, test, _metadata_path(tmp_path)
    )
    assert list(output_train) == causal_features.AGGREGATE_COLUMNS
    assert list(output_test) == causal_features.AGGREGATE_COLUMNS
    for column in causal_features.AGGREGATE_COLUMNS:
        assert output_train[column].dtype == np.float32
        assert output_train[column][:2].tolist() == [0.0, 0.0]
        assert output_test[column].dtype == np.float32

    # День 1 видит только строки дня 0.
    assert output_train["category_freq"][2] == pytest.approx(
        math.log1p(2), abs=1e-6
    )
    assert output_train["category_freq"][3] == pytest.approx(0.0, abs=1e-6)
    assert output_train["location_freq"][2] == pytest.approx(math.log1p(1))
    assert output_train["query_freq_rows"][2] == pytest.approx(math.log1p(1))
    assert output_train["query_freq_searches"][2] == pytest.approx(math.log1p(1))
    assert output_train["query_freq_days"][2] == pytest.approx(math.log1p(1))
    assert output_train["item_freq_rows"][2] == pytest.approx(math.log1p(1))
    assert output_train["item_freq_searches"][2] == pytest.approx(math.log1p(1))
    assert output_train["query_freq_rows"][3] == pytest.approx(0.0, abs=1e-6)
    assert output_train["price_vs_category_median_log"][2] == pytest.approx(
        12.0 - 15.0
    )
    assert output_train["pctr_vs_category_median"][2] == pytest.approx(0.0, abs=1e-6)
    assert output_train["age_vs_category_median_log"][2] == pytest.approx(
        1.5 - 1.5, abs=1e-6
    )
    assert output_train["price_vs_category_median_log"][3] == pytest.approx(
        30.0 - 15.0
    )
    assert output_train["price_vs_location_median_log"][2] == pytest.approx(
        12.0 - 10.0
    )
    assert output_train["pctr_vs_location_median"][3] == pytest.approx(0.20)

    # День 2 видит дни 0 и 1, но не свои строки.
    assert output_train["category_freq"][4] == pytest.approx(math.log1p(3))
    assert output_train["category_freq"][5] == pytest.approx(math.log1p(1))
    assert output_train["query_freq_rows"][4] == pytest.approx(math.log1p(2))
    assert output_train["query_freq_searches"][4] == pytest.approx(math.log1p(2))
    assert output_train["query_freq_days"][4] == pytest.approx(math.log1p(2))
    assert output_train["query_freq_rows"][5] == pytest.approx(math.log1p(1))

    # Test видит все train-дни.
    assert output_test["category_freq"][0] == pytest.approx(math.log1p(4))
    assert output_test["category_freq"][1] == pytest.approx(math.log1p(2))
    assert output_test["location_freq"][0] == pytest.approx(math.log1p(4))
    assert output_test["location_freq"][1] == pytest.approx(math.log1p(2))
    assert output_test["query_freq_rows"][0] == pytest.approx(math.log1p(3))
    assert output_test["query_freq_searches"][0] == pytest.approx(math.log1p(3))
    assert output_test["query_freq_days"][0] == pytest.approx(math.log1p(3))
    assert output_test["query_freq_rows"][1] == pytest.approx(0.0, abs=1e-6)
    assert output_test["title_freq_rows"][1] == pytest.approx(0.0, abs=1e-6)
    assert output_test["item_freq_rows"][1] == pytest.approx(0.0, abs=1e-6)
    assert output_test["item_freq_searches"][1] == pytest.approx(0.0, abs=1e-6)

    expected_price_cat = {0: 11.0 - 13.0, 1: 25.0 - 26.0}
    expected_pctr_cat = {0: 0.12 - 0.175, 1: 0.25 - 0.175}
    expected_age_cat = {0: 1.2 - 1.75, 1: 2.8 - 2.75}
    expected_price_loc = {0: 11.0 - 13.0, 1: 25.0 - 21.0}
    expected_pctr_loc = {0: 0.12 - 0.175, 1: 0.25 - 0.125}
    expected_age_loc = {0: 1.2 - 1.75, 1: 2.8 - 2.25}
    for row in (0, 1):
        assert output_test["price_vs_category_median_log"][row] == pytest.approx(
            expected_price_cat[row]
        )
        assert output_test["pctr_vs_category_median"][row] == pytest.approx(
            expected_pctr_cat[row]
        )
        assert output_test["age_vs_category_median_log"][row] == pytest.approx(
            expected_age_cat[row]
        )
        assert output_test["price_vs_location_median_log"][row] == pytest.approx(
            expected_price_loc[row]
        )
        assert output_test["pctr_vs_location_median"][row] == pytest.approx(
            expected_pctr_loc[row]
        )
        assert output_test["age_vs_location_median_log"][row] == pytest.approx(
            expected_age_loc[row]
        )


def test_target_encodings_use_only_prior_days_and_smoothing(tmp_path) -> None:
    train, test = _make_frames()
    metadata_path = _metadata_path(tmp_path)
    output_train, output_test = causal_features.add_expanding_target_encodings(
        train, test, metadata_path
    )
    assert list(output_train) == causal_features.TARGET_ENCODING_BASE_COLUMNS
    assert list(output_test) == causal_features.TARGET_ENCODING_BASE_COLUMNS
    for column in causal_features.TARGET_ENCODING_BASE_COLUMNS:
        assert output_train[column].dtype == np.float32
        assert output_train[column][:2].tolist() == [0.0, 0.0]

    prior_day0 = {"gain": 1.5, "click": 0.5, "contact": 0.5}
    # День 1: query_code=0 встречался один раз в дне 0 с target=3.
    expected = _expected_smoothed(1, 3, 1, 1, prior_day0, 30, 100)
    assert output_train["te_query_gain"][2] == pytest.approx(expected[0], abs=1e-5)
    assert output_train["te_query_click"][2] == pytest.approx(expected[1], abs=1e-5)
    assert output_train["te_query_contact"][2] == pytest.approx(expected[2], abs=1e-5)
    assert output_train["te_query_count"][2] == pytest.approx(expected[3], abs=1e-6)
    assert output_train["te_query_seen"][2] == pytest.approx(expected[4], abs=1e-6)

    # День 1: query_code=2 не встречался в дне 0 — остаётся сглаженный prior.
    unseen = _expected_smoothed(0, 0, 0, 0, prior_day0, 30, 100)
    assert output_train["te_query_gain"][3] == pytest.approx(unseen[0], abs=1e-6)
    assert output_train["te_query_click"][3] == pytest.approx(unseen[1], abs=1e-6)
    assert output_train["te_query_contact"][3] == pytest.approx(unseen[2], abs=1e-6)
    assert output_train["te_query_count"][3] == pytest.approx(0.0)
    assert output_train["te_query_seen"][3] == pytest.approx(0.0)

    # Категориальный код с count=2 и разными alpha для gain/contact.
    expected_cat = _expected_smoothed(2, 3, 1, 1, prior_day0, 200, 1000)
    assert output_train["te_cat_gain"][2] == pytest.approx(expected_cat[0], abs=1e-5)
    assert output_train["te_cat_click"][2] == pytest.approx(expected_cat[1], abs=1e-5)
    assert output_train["te_cat_contact"][2] == pytest.approx(expected_cat[2], abs=1e-5)
    assert output_train["te_cat_count"][2] == pytest.approx(math.log1p(2))

    # Строки дня 1 не должны попадать в собственную статистику дня 1:
    # при добавлении будущего дня 2 его TE для query_code=0 считается по дням 0–1.
    prior_day01_targets = np.array([3.0, 0.0, 1.0, 0.0])
    prior_day01 = {
        "gain": float(prior_day01_targets.mean()),
        "click": float((prior_day01_targets > 0).mean()),
        "contact": float((prior_day01_targets == 3).mean()),
    }
    expected_day2 = _expected_smoothed(2, 4, 2, 1, prior_day01, 30, 100)
    assert output_train["te_query_gain"][4] == pytest.approx(
        expected_day2[0], abs=1e-5
    )
    assert output_train["te_query_click"][4] == pytest.approx(expected_day2[1], abs=1e-5)
    assert output_train["te_query_contact"][4] == pytest.approx(
        expected_day2[2], abs=1e-5
    )
    assert output_train["te_query_count"][4] == pytest.approx(math.log1p(2))

    all_train = np.array([3.0, 0.0, 1.0, 0.0, 2.0, 0.0])
    prior_all = {
        "gain": float(all_train.mean()),
        "click": float((all_train > 0).mean()),
        "contact": float((all_train == 3).mean()),
    }
    expected_test_seen = _expected_smoothed(3, 6, 3, 1, prior_all, 30, 100)
    assert output_test["te_query_gain"][0] == pytest.approx(
        expected_test_seen[0], abs=1e-5
    )
    assert output_test["te_query_click"][0] == pytest.approx(
        expected_test_seen[1], abs=1e-5
    )
    assert output_test["te_query_contact"][0] == pytest.approx(
        expected_test_seen[2], abs=1e-5
    )
    assert output_test["te_query_count"][0] == pytest.approx(math.log1p(3))

    expected_test_unseen = _expected_smoothed(0, 0, 0, 0, prior_all, 30, 100)
    assert output_test["te_query_gain"][1] == pytest.approx(
        expected_test_unseen[0], abs=1e-6
    )
    assert output_test["te_query_count"][1] == pytest.approx(0.0)
    assert output_test["te_query_seen"][1] == pytest.approx(0.0)
    # Дополнительные TE-коды (title/item и т.д.) заполнены конечными числами.
    for column in causal_features.TARGET_ENCODING_BASE_COLUMNS:
        assert np.isfinite(output_test[column]).all()


def test_target_encoding_specs_match_build_features() -> None:
    assert len(build_features.TARGET_ENCODING_SPECS) == 6
    prefixes = [spec[1] for spec in build_features.TARGET_ENCODING_SPECS]
    assert prefixes == ["query", "item", "title", "cat", "loc", "catloc"]


def test_search_relative_encodings_compute_differences_ranks_and_z() -> None:
    features = {
        "te_item_gain": np.array([2.0, 4.0, 6.0], dtype=np.float32),
        "te_title_gain": np.array([3.0, 5.0, 7.0], dtype=np.float32),
        "te_query_gain": np.array([1.0, 3.0, 5.0], dtype=np.float32),
        "te_item_click": np.array([0.1, 0.2, 0.3], dtype=np.float32),
        "te_item_contact": np.array([0.0, 0.0, 0.0], dtype=np.float32),
        "te_query_click": np.array([0.2, 0.2, 0.2], dtype=np.float32),
        "te_cat_click": np.array([0.1, 0.1, 0.1], dtype=np.float32),
        "te_query_contact": np.array([0.5, 0.5, 0.5], dtype=np.float32),
        "te_cat_contact": np.array([0.25, 0.25, 0.25], dtype=np.float32),
        "te_cat_gain": np.array([0.0, 0.0, 0.0], dtype=np.float32),
    }
    result = causal_features.add_search_relative_encodings(
        features, np.array([0, 0, 1], dtype=np.int64)
    )
    assert result is features
    assert result["te_query_gain_minus_cat"].tolist() == pytest.approx([1, 3, 5])
    assert result["te_item_gain_minus_cat"].tolist() == pytest.approx([2, 4, 6])
    assert result["te_title_gain_minus_query"].tolist() == pytest.approx([2, 2, 2])
    assert result["te_query_click_minus_cat"].tolist() == pytest.approx([0.1, 0.1, 0.1])
    assert result["te_query_contact_minus_cat"].tolist() == pytest.approx(
        [0.25, 0.25, 0.25]
    )
    assert result["te_item_gain_grp_diff"].tolist()[:2] == pytest.approx([-1, 1])
    assert result["te_item_gain_grp_diff"][2] == pytest.approx(0.0)
    assert result["te_item_gain_grp_rank"].tolist() == pytest.approx([0.5, 1.0, 1.0])
    expected_z = 1.0 / (math.sqrt(2.0) + 1e-6)
    assert result["te_item_gain_grp_z"].tolist()[:2] == pytest.approx(
        [-expected_z, expected_z], abs=1e-5
    )
    assert np.isnan(result["te_item_gain_grp_z"][2])
