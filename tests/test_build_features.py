"""Проверки сборки базовых признаков: текст, производные и внутрипоисковые."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pipeline import build_features


def test_encode_text_columns_codes_texts_and_features() -> None:
    queries = np.array(["iPhone 13", "iphone 13", "ноутбук", ""])
    titles = np.array(
        ["iPhone 13 128GB", "iPhone 13 128GB", "Ноутбук Lenovo", ""]
    )
    (
        query_codes,
        title_codes,
        query_count,
        title_count,
        names,
        values,
    ) = build_features.encode_text_columns(queries, titles)
    assert names == build_features.TEXT_VALUE_FEATURE_NAMES
    assert query_count == 3
    assert title_count == 3
    assert query_codes.tolist() == [0, 0, 1, 2]
    assert title_codes.tolist() == [0, 0, 1, 2]
    assert values.shape == (4, len(names))
    row = dict(zip(names, values[0].tolist(), strict=True))
    assert row["txt_q_len"] == pytest.approx(9.0)
    assert row["txt_t_len"] == pytest.approx(15.0)
    assert row["txt_q_nwords"] == pytest.approx(2.0)
    assert row["txt_t_nwords"] == pytest.approx(3.0)
    assert row["txt_len_diff"] == pytest.approx(6.0)
    assert row["txt_title_coverage"] == pytest.approx(2.0 / 3.0)
    assert row["txt_dice"] == pytest.approx(0.8)
    assert row["txt_starts_with_query"] == pytest.approx(1.0)
    assert row["txt_first_word_match"] == pytest.approx(1.0)
    assert row["txt_exact_set"] == pytest.approx(0.0)
    assert row["txt_q_nums"] == pytest.approx(1.0)
    assert row["txt_t_nums"] == pytest.approx(2.0)
    assert row["txt_redacted_title"] == pytest.approx(0.0)
    assert row["txt_redacted_query"] == pytest.approx(0.0)
    empty = dict(zip(names, values[3].tolist(), strict=True))
    assert empty["txt_q_len"] == 0.0
    assert empty["txt_t_len"] == 0.0
    assert empty["txt_title_coverage"] == 0.0

    _, _, _, _, _, redacted_values = build_features.encode_text_columns(
        np.array(["диван [скрыто]"]),
        np.array(["диван [СКРЫТО] угловой"]),
    )
    redacted = dict(
        zip(names, redacted_values[0].tolist(), strict=True)
    )
    assert redacted["txt_redacted_query"] == pytest.approx(1.0)
    assert redacted["txt_redacted_title"] == pytest.approx(1.0)

    # Флаги исторически ищут подстроку «скрыто» (в том числе словоформы),
    # а не только маркер [скрыто].
    _, _, _, _, _, broad_values = build_features.encode_text_columns(
        np.array(["бронежилет скрытого ношения"]),
        np.array(["Душевой комплект скрытого монтажа"]),
    )
    broad = dict(zip(names, broad_values[0].tolist(), strict=True))
    assert broad["txt_redacted_query"] == pytest.approx(1.0)
    assert broad["txt_redacted_title"] == pytest.approx(1.0)


def test_load_base_frame_rejects_duplicate_pairs_and_keeps_unique_rows(
    monkeypatch,
) -> None:
    def loader_for(train: pd.DataFrame, test: pd.DataFrame):
        def load(path: Path, has_target: bool) -> pd.DataFrame:
            del path
            return (train if has_target else test).copy()

        return load

    duplicate_train = pd.DataFrame(
        {
            "search_id": ["s1", "s1", "s1"],
            "item_id": ["i1", "i1", "i2"],
            "target": [1.0, 0.0, 0.0],
        }
    )
    test = pd.DataFrame({"search_id": ["s3"], "item_id": ["i3"]})
    monkeypatch.setattr(
        build_features,
        "load_source_csv",
        loader_for(duplicate_train, test),
    )
    with pytest.raises(RuntimeError, match="повторяются пары"):
        build_features.load_base_frame(Path("train.csv.gz"), Path("test.csv.gz"))

    unique_train = pd.DataFrame(
        {
            "search_id": ["s2", "s1", "s1"],
            "item_id": ["i1", "i1", "i2"],
            "target": [1.0, 0.0, 0.0],
        }
    )
    monkeypatch.setattr(
        build_features,
        "load_source_csv",
        loader_for(unique_train, test),
    )
    frame = build_features.load_base_frame(
        Path("train.csv.gz"), Path("test.csv.gz")
    )
    assert frame["search_id"].tolist() == ["s1", "s1", "s2", "s3"]
    assert frame["item_id"].tolist() == ["i1", "i2", "i1", "i3"]
    assert frame["group"].tolist() == [0, 0, 1, 2]
    assert frame["is_test"].tolist() == [0, 0, 0, 1]
    assert np.isnan(frame.loc[3, "target"])


def test_add_derived_numeric_features_formulas() -> None:
    frame = pd.DataFrame(
        {
            "pctr": [0.2, 0.05],
            "price": [100.0, 0.0],
            "item_age_days": [3.0, np.nan],
            "user_known": [1.0, 0.0],
            "user_history_present": [1.0, 0.0],
            "user_views_7d": [10.0, 0.0],
            "user_item_views_7d": [2.0, 0.0],
            "user_logcat_views_7d": [4.0, 0.0],
            "user_item_hours_since_view": [5.0, np.nan],
            "user_logcat_view_share_7d": [0.4, 0.0],
            "user_logcat_hours_since_view": [12.0, np.nan],
            "user_logcat_median_view_price_7d": [90.0, np.nan],
            "price_vs_user_logcat_median_7d": [-5.0, np.nan],
        }
    )
    build_features.add_derived_numeric_features(frame)
    assert frame.loc[0, "log_price"] == pytest.approx(math.log1p(100.0))
    assert frame.loc[1, "log_price"] == pytest.approx(0.0)
    assert frame.loc[0, "log_age"] == pytest.approx(math.log1p(3.0))
    assert np.isnan(frame.loc[1, "log_age"])
    assert frame.loc[0, "log_user_views"] == pytest.approx(math.log1p(10.0))
    assert frame.loc[0, "log_user_logcat_views"] == pytest.approx(math.log1p(4.0))
    assert frame.loc[0, "log_user_item_views"] == pytest.approx(math.log1p(2.0))
    assert frame.loc[0, "user_item_view_flag"] == pytest.approx(1.0)
    assert frame.loc[1, "user_item_view_flag"] == pytest.approx(0.0)
    assert frame.loc[0, "user_item_view_ratio"] == pytest.approx(0.4)
    assert frame.loc[1, "user_item_view_ratio"] == pytest.approx(0.0)
    assert frame.loc[0, "user_other_views"] == pytest.approx(6.0)
    assert frame.loc[0, "item_recency_missing"] == pytest.approx(0.0)
    assert frame.loc[1, "item_recency_missing"] == pytest.approx(1.0)
    assert frame.loc[0, "logcat_recency_missing"] == pytest.approx(0.0)
    assert frame.loc[1, "logcat_recency_missing"] == pytest.approx(1.0)
    assert frame.loc[0, "item_hours_decay_24"] == pytest.approx(
        math.exp(-5.0 / 24.0)
    )
    assert frame.loc[1, "item_hours_decay_24"] == pytest.approx(0.0)
    assert frame.loc[0, "item_hours_decay_168"] == pytest.approx(
        math.exp(-5.0 / 168.0)
    )
    assert frame.loc[0, "logcat_hours_decay_24"] == pytest.approx(
        math.exp(-12.0 / 24.0)
    )
    assert frame.loc[0, "item_viewed_6h"] == pytest.approx(1.0)
    assert frame.loc[0, "item_viewed_24h"] == pytest.approx(1.0)
    assert frame.loc[0, "item_viewed_72h"] == pytest.approx(1.0)
    assert frame.loc[1, "item_viewed_6h"] == pytest.approx(0.0)
    assert frame.loc[1, "item_viewed_24h"] == pytest.approx(0.0)
    assert frame.loc[1, "item_viewed_72h"] == pytest.approx(0.0)
    assert frame.loc[0, "log_item_hours"] == pytest.approx(math.log1p(5.0))
    assert frame.loc[0, "log_logcat_hours"] == pytest.approx(math.log1p(12.0))
    assert np.isneginf(frame.loc[1, "log_item_hours"])
    assert frame.loc[0, "pctr_logit"] == pytest.approx(
        math.log(0.2 / 0.8)
    )
    assert frame.loc[1, "pctr_logit"] == pytest.approx(
        math.log(0.05 / 0.95)
    )
    assert frame.loc[0, "price_below_user_median"] == pytest.approx(1.0)
    assert frame.loc[1, "price_below_user_median"] == pytest.approx(0.0)
    assert frame.loc[0, "price_vs_user_median_abs"] == pytest.approx(5.0)
    assert frame.loc[1, "price_vs_user_median_abs"] == pytest.approx(0.0)
    assert frame.loc[0, "log_user_median_price"] == pytest.approx(
        math.log1p(90.0)
    )
    assert np.isnan(frame.loc[1, "log_user_median_price"])


def test_add_within_search_features_computes_group_statistics() -> None:
    frame = pd.DataFrame(
        {
            "group": [0, 0, 0, 1, 1],
            "pctr": [0.1, 0.2, 0.3, 0.4, 0.5],
            "log_price": [1.0, 2.0, 3.0, 4.0, 6.0],
            "log_age": [4.0, 5.0, 6.0, 2.0, 2.0],
            "bm25_words": [1.0, 2.0, 5.0, 10.0, 20.0],
            "char_3_5_cosine": [0.1, 0.2, 0.3, 0.4, 0.5],
            "text_word_coverage": [0.2, 0.4, 0.6, 0.1, 0.3],
            "txt_title_coverage": [0.3, 0.3, 0.6, 0.2, 0.2],
            "text_number_coverage": [1.0, 0.5, 0.0, 0.0, 1.0],
            "txt_starts_with_query": [0.0, 1.0, 0.0, 1.0, 0.0],
            "user_item_view_flag": [0.0, 1.0, 0.0, 0.0, 0.0],
        }
    )
    build_features.add_within_search_features(frame)
    assert frame["search_size"].tolist() == [3.0, 3.0, 3.0, 2.0, 2.0]
    assert frame["search_size_log"].tolist() == pytest.approx(
        [math.log1p(3.0)] * 3 + [math.log1p(2.0)] * 2
    )
    assert frame["pctr_grp_rank"].tolist()[:3] == pytest.approx(
        [1.0 / 3.0, 2.0 / 3.0, 1.0]
    )
    assert frame["pctr_gap_max"].tolist()[:3] == pytest.approx([0.2, 0.1, 0.0])
    assert frame["pctr_diff_median"].tolist()[:3] == pytest.approx(
        [-0.1, 0.0, 0.1]
    )
    assert frame["pctr_grp_z"].tolist()[:3] == pytest.approx(
        [-1.0, 0.0, 1.0], abs=1e-4
    )
    assert frame["pctr_to_grp_max"].tolist()[:3] == pytest.approx(
        [1.0 / 3.0, 2.0 / 3.0, 1.0], rel=1e-4
    )
    assert frame["bm25_minus_median"].tolist() == pytest.approx(
        [-1.0, 0.0, 3.0, -5.0, 5.0]
    )
    assert frame["text_word_coverage_grp_rank"].tolist()[:3] == pytest.approx(
        [1.0, 2.0 / 3.0, 1.0 / 3.0]
    )
    assert frame["grp_any_item_view"].tolist() == [1.0, 1.0, 1.0, 0.0, 0.0]
    assert frame["grp_sum_item_view"].tolist() == [1.0, 1.0, 1.0, 0.0, 0.0]
    for column in build_features.WITHIN_SEARCH_SIGNALS:
        for suffix in ("_grp_rank", "_gap_max", "_diff_median", "_grp_z"):
            name = f"{column}{suffix}"
            assert name in frame.columns
            assert np.isfinite(frame[name].to_numpy(dtype=np.float64)).all()
