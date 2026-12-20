"""Проверки текстовых и retrieval-признаков без внешних моделей."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from avito_ranker.retrieval_signals import (
    BM25_K1,
    RETRIEVAL_FEATURES,
    build_retrieval_cache,
    compute_retrieval_scores,
    retrieval_cache_path,
)
from avito_ranker.text_signals import (
    TEXT_FEATURES,
    _coverage_and_conflict,
    lexical_signals,
    normalize_text,
)


def test_normalize_text_handles_unicode_redaction_numbers_and_model_tokens() -> None:
    normalized = normalize_text("  Ёлка   Искусственная [скрыто] 150см  ")
    assert normalized.text == "елка искусственная 150см"
    assert normalized.words == frozenset({"елка", "искусственная", "150см"})
    assert normalized.numbers == frozenset({"150"})
    assert normalized.model_tokens == frozenset({"150см"})

    hidden = normalize_text("iPhone 13 [ СКРЫТО ]")
    assert hidden.text == "iphone 13"
    assert hidden.numbers == frozenset({"13"})
    assert hidden.model_tokens == frozenset()

    # Без квадратных скобок словоформа «скрытого» не удаляется из текста.
    wordform = normalize_text("бронежилет скрытого ношения")
    assert wordform.text == "бронежилет скрытого ношения"
    assert "скрытого" in wordform.words


def test_lexical_signals_flags_and_fractions() -> None:
    exact = lexical_signals("iPhone 13", "  iphone   13 ")
    assert len(exact) == 10
    assert exact[0] is False and exact[1] is False
    assert exact[2] is True and exact[3] is True
    assert exact[4] == pytest.approx(1.0)
    assert exact[5] == pytest.approx(1.0)
    assert exact[6] == pytest.approx(1.0)
    assert exact[7] is False
    assert exact[8] == pytest.approx(0.0)
    assert exact[9] is False

    missing = lexical_signals("", "iPhone 13")
    assert missing[0] is True
    assert missing[1] is False
    assert missing[2] is False
    assert missing[4] == pytest.approx(0.0)

    phrase = lexical_signals("стол", "письменный стол дуб")
    assert phrase[3] is True
    numbers = lexical_signals("iphone 13 128", "samsung s21")
    assert numbers[6] == pytest.approx(0.0)
    assert numbers[7] is True
    models = lexical_signals("iphone13", "galaxy s21")
    assert models[8] == pytest.approx(0.0)
    assert models[9] is True


def test_coverage_and_conflict_edge_cases() -> None:
    assert _coverage_and_conflict(frozenset(), frozenset({"a"})) == (0.0, False)
    assert _coverage_and_conflict(frozenset({"a"}), frozenset()) == (0.0, False)
    assert _coverage_and_conflict(frozenset({"a"}), frozenset({"b"})) == (0.0, True)
    assert _coverage_and_conflict(frozenset({"a", "b"}), frozenset({"a"})) == (
        0.5,
        False,
    )


def test_compute_retrieval_scores_rewards_matching_titles() -> None:
    idf = {"iphone": math.log(3.0), "128gb": math.log(3.0), "чехол": math.log(3.0)}
    matching = compute_retrieval_scores(
        "iphone 128gb", "iphone 128gb", idf, average_title_length=2.0
    )
    unrelated = compute_retrieval_scores(
        "iphone 128gb", "чехол", idf, average_title_length=2.0
    )
    assert len(matching) == len(TEXT_FEATURES) + len(RETRIEVAL_FEATURES)
    bm25_match, cosine_match, coverage_match = matching[-3:]
    bm25_other, cosine_other, coverage_other = unrelated[-3:]
    expected_bm25 = sum(
        idf[word] * (BM25_K1 + 1.0) / (1.0 + BM25_K1)
        for word in ("iphone", "128gb")
    )
    assert bm25_match == pytest.approx(expected_bm25)
    assert bm25_match > bm25_other
    assert cosine_match > cosine_other
    assert coverage_match == pytest.approx(1.0)
    assert coverage_other == pytest.approx(0.0)

    empty = compute_retrieval_scores("", "iphone", idf, 1.0)
    assert empty[-3:] == (0.0, 0.0, 0.0)


def test_build_retrieval_cache_writes_expected_columns_and_rejects_duplicates(
    tmp_path,
) -> None:
    train_path = tmp_path / "train.csv"
    pd.DataFrame(
        {
            "day": [0, 1, 2],
            "search_id": ["s1", "s2", "s3"],
            "item_id": ["i1", "i2", "i3"],
            "query": ["iphone 13 128gb", "ноутбук", "стол"],
            "title": ["iphone 13 128gb", "ноутбук lenovo", "письменный стол"],
        }
    ).to_csv(train_path, index=False)

    expected_path = retrieval_cache_path(train_path, 1)
    assert expected_path.name == "train.csv.retrieval_train0_1.parquet"
    build_retrieval_cache(train_path, 1)
    assert expected_path.is_file()
    cache = pd.read_parquet(expected_path)
    assert list(cache.columns) == [
        "search_id",
        "item_id",
        *TEXT_FEATURES,
        *RETRIEVAL_FEATURES,
    ]
    assert len(cache) == 3
    assert cache[["search_id", "item_id"]].values.tolist() == [
        ["s1", "i1"],
        ["s2", "i2"],
        ["s3", "i3"],
    ]
    assert cache.loc[0, "text_exact"] == 1.0
    assert cache.loc[0, "bm25_words"] > cache.loc[1, "bm25_words"]

    test_path = tmp_path / "test.csv"
    pd.DataFrame(
        {
            "search_id": ["t1"],
            "item_id": ["j1"],
            "query": ["ноутбук lenovo"],
            "title": ["ноутбук lenovo"],
        }
    ).to_csv(test_path, index=False)
    build_retrieval_cache(test_path, 1, fit_csv_path=train_path)
    test_cache = pd.read_parquet(retrieval_cache_path(test_path, 1))
    assert len(test_cache) == 1
    assert test_cache.loc[0, "text_exact"] == 1.0

    duplicate_path = tmp_path / "duplicate.csv"
    pd.DataFrame(
        {
            "day": [0, 0],
            "search_id": ["s1", "s1"],
            "item_id": ["i1", "i1"],
            "query": ["q", "q"],
            "title": ["t", "t"],
        }
    ).to_csv(duplicate_path, index=False)
    with pytest.raises(ValueError, match="повторяются пары"):
        build_retrieval_cache(duplicate_path, 0)

    empty_corpus = tmp_path / "empty.csv"
    pd.DataFrame(
        {
            "day": [1],
            "search_id": ["s1"],
            "item_id": ["i1"],
            "query": ["q"],
            "title": ["t"],
        }
    ).to_csv(empty_corpus, index=False)
    with pytest.raises(ValueError, match="BM25 пуст"):
        build_retrieval_cache(empty_corpus, 0)
    assert np.isfinite(cache[list(RETRIEVAL_FEATURES)].to_numpy()).all()
