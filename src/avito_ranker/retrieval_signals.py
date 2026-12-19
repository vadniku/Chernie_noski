"""Лексические retrieval-признаки: BM25 и n-граммы символов.

Признаки считаются только по `query` и `title`. IDF и средняя длина заголовка
оцениваются по train-дням 0..`--train-end`; метки и внешние модели не используются.
"""

import argparse
import math
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from text_signals import (  # type: ignore[no-redef]
        KEY_COLUMNS,
        TEXT_FEATURES,
        lexical_signals,
        normalize_text,
    )
else:
    from .text_signals import (
        KEY_COLUMNS,
        TEXT_FEATURES,
        lexical_signals,
        normalize_text,
    )

RETRIEVAL_FEATURES = ["bm25_words", "char_3_5_cosine", "char_3_5_query_coverage"]
CSV_CHUNK_SIZE = 120_000
BM25_K1 = 1.2
BM25_B = 0.75


def retrieval_cache_path(csv_path: Path, train_end: int) -> Path:
    """Имя кэша рядом с CSV: зависит от последнего train-дня."""
    return csv_path.with_name(f"{csv_path.name}.retrieval_train0_{train_end}.parquet")


def _fit_bm25(csv_path: Path, train_end: int) -> tuple[dict[str, float], float, int]:
    """Оценивает IDF и среднюю длину заголовка по train-дням."""
    seen_titles: set[str] = set()
    document_frequency: Counter[str] = Counter()
    total_words = 0
    for chunk in pd.read_csv(
        csv_path,
        usecols=["day", "title"],
        dtype={"day": np.int8, "title": str},
        keep_default_na=False,
        chunksize=CSV_CHUNK_SIZE,
    ):
        for raw_title in chunk.loc[chunk.day.le(train_end), "title"].unique():
            title = normalize_text(raw_title).text
            if not title or title in seen_titles:
                continue
            seen_titles.add(title)
            words = title.split()
            document_frequency.update(set(words))
            total_words += len(words)
    document_count = len(seen_titles)
    if not document_count:
        raise ValueError("Обучающий корпус BM25 пуст")
    idf = {
        term: math.log1p((document_count - count + 0.5) / (count + 0.5))
        for term, count in document_frequency.items()
    }
    return idf, total_words / document_count, document_count


@lru_cache(maxsize=32_768)
def _word_ngrams(word: str) -> frozenset[str]:
    padded = f" {word} "
    return frozenset(
        padded[start : start + size]
        for size in (3, 4, 5)
        for start in range(len(padded) - size + 1)
    )


@lru_cache(maxsize=16_384)
def _char_ngrams(normalized: str) -> frozenset[str]:
    grams: set[str] = set()
    for word in normalized.split():
        grams.update(_word_ngrams(word))
    return frozenset(grams)


def compute_retrieval_scores(
    raw_query: str,
    raw_title: str,
    idf: dict[str, float],
    average_title_length: float,
) -> tuple[float | bool, ...]:
    """Считает базовые лексические признаки и три retrieval-признака."""
    basic = lexical_signals(raw_query, raw_title)
    query_info = normalize_text(raw_query)
    title_info = normalize_text(raw_title)
    if not query_info.text or not title_info.text:
        return (*basic, 0.0, 0.0, 0.0)

    title_words = title_info.text.split()
    word_counts = Counter(title_words)
    length_factor = BM25_K1 * (
        1 - BM25_B + BM25_B * len(title_words) / average_title_length
    )
    bm25 = sum(
        idf.get(word, 0.0)
        * frequency
        * (BM25_K1 + 1)
        / (frequency + length_factor)
        for word, frequency in word_counts.items()
        if word in query_info.words
    )

    query_ngrams = _char_ngrams(query_info.text)
    title_ngrams = _char_ngrams(title_info.text)
    common = len(query_ngrams & title_ngrams)
    cosine = common / math.sqrt(len(query_ngrams) * len(title_ngrams))
    coverage = common / len(query_ngrams)
    return (*basic, bm25, cosine, coverage)


def build_retrieval_cache(
    csv_path: Path,
    train_end: int,
    *,
    fit_csv_path: Path | None = None,
) -> None:
    """Строит кэш лексических признаков для всех строк CSV."""
    corpus_path = fit_csv_path if fit_csv_path is not None else csv_path
    idf, average_title_length, document_count = _fit_bm25(corpus_path, train_end)
    print(
        f"BM25 по дням 0–{train_end}: заголовков {document_count:,}, "
        f"слов {len(idf):,}, средняя длина {average_title_length:.3f}",
        flush=True,
    )
    feature_columns = TEXT_FEATURES + RETRIEVAL_FEATURES
    chunks = []
    written_rows = 0
    for chunk in pd.read_csv(
        csv_path,
        usecols=KEY_COLUMNS + ["query", "title"],
        dtype=str,
        keep_default_na=False,
        chunksize=CSV_CHUNK_SIZE,
    ):
        scores = np.asarray(
            [
                compute_retrieval_scores(query, title, idf, average_title_length)
                for query, title in zip(chunk.pop("query"), chunk.pop("title"))
            ],
            dtype=np.float32,
        )
        chunks.append(
            pd.concat(
                [
                    chunk.reset_index(drop=True),
                    pd.DataFrame(scores, columns=feature_columns),
                ],
                axis=1,
            )
        )
        written_rows += len(chunk)
        if len(chunks) == 1 or len(chunks) % 4 == 0:
            print(f"Retrieval-признаки: {written_rows:,} пар", flush=True)

    features = pd.concat(chunks, ignore_index=True)
    if features.duplicated(KEY_COLUMNS).any():
        raise ValueError("В кэше повторяются пары search_id,item_id")
    destination = retrieval_cache_path(csv_path, train_end)
    temporary = destination.with_suffix(".tmp.parquet")
    features.to_parquet(temporary, index=False)
    temporary.replace(destination)
    print(f"Сохранено {written_rows:,} пар в {destination.name}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path, help="CSV с колонками query и title")
    parser.add_argument(
        "--train-end", type=int, required=True, help="Последний train-день для IDF"
    )
    parser.add_argument(
        "--fit-csv",
        type=Path,
        help="Отдельный CSV для оценки IDF (например, train для test)",
    )
    args = parser.parse_args()
    build_retrieval_cache(
        args.csv_path, args.train_end, fit_csv_path=args.fit_csv
    )
