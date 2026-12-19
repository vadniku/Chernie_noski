"""Проверки фиксированной схемы признаков итогового трансформера."""

from __future__ import annotations

from avito_ranker import feature_schema
from avito_ranker.retrieval_signals import RETRIEVAL_FEATURES
from avito_ranker.text_signals import TEXT_FEATURES
from pipeline import training_utils


def _candidate_columns() -> list[str]:
    columns = [
        *feature_schema.BASE_CONTINUOUS_FEATURES,
        *TEXT_FEATURES,
        *RETRIEVAL_FEATURES,
        *feature_schema.EXTRA_TEXT_FEATURES,
    ]
    for column in feature_schema.SEARCH_SIGNAL_COLUMNS:
        columns.extend(
            [
                f"{column}_grp_rank",
                f"{column}_gap_max",
                f"{column}_diff_median",
                f"{column}_grp_z",
            ]
        )
    columns.extend(
        [
            "bm25_minus_median",
            "grp_any_item_view",
            "grp_sum_item_view",
            "category_freq",
            "location_freq",
            "price_vs_category_median_log",
            "pctr_vs_category_median",
            "age_vs_category_median_log",
            "price_vs_location_median_log",
            "pctr_vs_location_median",
            "age_vs_location_median_log",
            "query_freq_rows",
            "query_freq_searches",
            "query_freq_days",
            "title_freq_rows",
            "item_freq_rows",
            "item_freq_searches",
            *feature_schema.TARGET_ENCODING_FEATURES,
        ]
    )
    return columns


def test_schema_has_138_continuous_and_2_categorical_features() -> None:
    candidates = _candidate_columns()
    assert len(candidates) == 138
    assert len(set(candidates)) == 138
    continuous, categorical = training_utils.select_transformer_features(
        list(reversed(candidates)), list(feature_schema.CATEGORICAL_FEATURES)
    )
    assert len(continuous) == 138
    assert set(continuous) == set(candidates)
    assert categorical == ["category", "location_id"]


def test_schema_columns_have_no_external_semantic_markers() -> None:
    forbidden = ("e5", "semantic")
    for column in _candidate_columns():
        lowered = column.lower()
        assert not any(marker in lowered for marker in forbidden), column


def test_select_transformer_features_deduplicates_and_keeps_stable_order() -> None:
    numeric = [
        "pctr",
        "bm25_words",
        "pctr",
        "extra_unknown",
        "item_age_days",
        "te_item_gain",
    ]
    selected, categorical = training_utils.select_transformer_features(
        numeric, ["category", "location_id"]
    )
    assert selected == ["pctr", "item_age_days", "bm25_words", "te_item_gain"]
    assert categorical == ["category", "location_id"]
