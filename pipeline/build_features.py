"""Базовые признаки для задачи ранжирования Avito Classic.

Скрипт собирает train и test в одну таблицу: исходные колонки, лексические
признаки запроса и заголовка, retrieval-признаки BM25/n-граммы и
внутрипоисковые агрегаты. Целевые кодировки здесь не считаются — это делает
`pipeline/causal_features.py`. Внешние модели и данные не используются.
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from avito_ranker import retrieval_signals  # noqa: E402
from avito_ranker.feature_schema import CATEGORICAL_FEATURES  # noqa: E402
from avito_ranker.text_signals import (  # noqa: E402
    TEXT_FEATURES,
    normalize_text,
)

DATA_DIR = ROOT / "data"
CACHE_DIR = ROOT / "pipeline" / "cache"
RETRIEVAL_TRAIN_END = 3
KEY_COLUMNS = ["search_id", "item_id"]
SOURCE_NUMERIC_COLUMNS = [
    "pctr",
    "price",
    "item_age_days",
    "user_known",
    "user_history_present",
    "user_views_7d",
    "user_item_views_7d",
    "user_logcat_views_7d",
    "user_item_hours_since_view",
    "user_logcat_view_share_7d",
    "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
]
SOURCE_DTYPES = {
    "search_id": str,
    "item_id": str,
    "day": np.int8,
    "pctr": np.float32,
    "price": np.float32,
    "item_age_days": np.float32,
    "category": np.int32,
    "location_id": np.int32,
    "query": str,
    "title": str,
    "user_known": np.float32,
    "user_history_present": np.float32,
    "user_views_7d": np.float32,
    "user_item_views_7d": np.float32,
    "user_logcat_views_7d": np.float32,
    "user_item_hours_since_view": np.float32,
    "user_logcat_view_share_7d": np.float32,
    "user_logcat_hours_since_view": np.float32,
    "user_logcat_median_view_price_7d": np.float32,
    "price_vs_user_logcat_median_7d": np.float32,
    "target": np.int8,
}

# Код, префикс признаков и сглаживание для gain/click и contact.
TARGET_ENCODING_SPECS = [
    ("query_code", "query", 30.0, 100.0),
    ("item_code", "item", 20.0, 100.0),
    ("title_code", "title", 30.0, 100.0),
    ("category_code", "cat", 200.0, 1000.0),
    ("location_code", "loc", 100.0, 500.0),
    ("cat_loc_code", "catloc", 100.0, 500.0),
]
TEXT_VALUE_FEATURE_NAMES = [
    "txt_q_len",
    "txt_t_len",
    "txt_q_nwords",
    "txt_t_nwords",
    "txt_len_diff",
    "txt_title_coverage",
    "txt_dice",
    "txt_starts_with_query",
    "txt_first_word_match",
    "txt_exact_set",
    "txt_q_nums",
    "txt_t_nums",
    "txt_redacted_title",
    "txt_redacted_query",
]
WITHIN_SEARCH_SIGNALS = [
    "bm25_words",
    "char_3_5_cosine",
    "text_word_coverage",
    "txt_title_coverage",
    "text_number_coverage",
    "txt_starts_with_query",
]


def log_progress(message: str) -> None:
    """Печатает сообщение о ходе сборки с отметкой времени."""
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def load_source_csv(path: Path, has_target: bool) -> pd.DataFrame:
    """Читает только нужные колонки CSV с заранее заданными типами."""
    columns = list(SOURCE_DTYPES)
    if not has_target:
        columns.remove("target")
    started = time.time()
    frame = pd.read_csv(
        path,
        usecols=columns,
        dtype={name: SOURCE_DTYPES[name] for name in columns},
    )
    log_progress(
        f"прочитан {path.name}: {len(frame):,} строк за {time.time() - started:.1f} с"
    )
    return frame


def load_cached_features(
    frame: pd.DataFrame, cache_path: Path, columns: list[str]
) -> pd.DataFrame:
    """Приклеивает колонки из кэша по парам search_id,item_id."""
    cache = pd.read_parquet(cache_path, columns=KEY_COLUMNS + columns)
    cache_index = pd.MultiIndex.from_frame(cache[KEY_COLUMNS])
    positions = cache_index.get_indexer(pd.MultiIndex.from_frame(frame[KEY_COLUMNS]))
    if (positions < 0).any():
        raise RuntimeError(f"В кэше {cache_path} не хватает пар")
    values = cache[columns].to_numpy(dtype=np.float32)[positions]
    return pd.DataFrame(values, columns=columns, index=frame.index)


def encode_text_columns(
    queries: np.ndarray, titles: np.ndarray
) -> tuple[np.ndarray, np.ndarray, int, int, list[str], np.ndarray]:
    """Кодирует тексты и считает компактные лексические признаки за один проход.

    Возвращает коды запросов и заголовков, размеры словарей и матрицу
    признаков. Запросы часто повторяются, поэтому их разбор кэшируется.
    """
    row_count = len(queries)
    query_codes = np.empty(row_count, dtype=np.int32)
    title_codes = np.empty(row_count, dtype=np.int32)
    query_to_code: dict[str, int] = {}
    title_to_code: dict[str, int] = {}
    feature_names = list(TEXT_VALUE_FEATURE_NAMES)
    features = np.empty((row_count, len(feature_names)), dtype=np.float32)
    query_cache: dict[str, tuple[str, frozenset[str], frozenset[str], str, int, int]] = {}

    def query_info(
        raw: str,
    ) -> tuple[str, frozenset[str], frozenset[str], str, int, int]:
        info = query_cache.get(raw)
        if info is None:
            text, words, numbers, _ = normalize_text(raw)
            first_word = text.split(" ", 1)[0] if text else ""
            info = (
                text,
                words,
                numbers,
                first_word,
                len(text),
                # Историческое правило финальных признаков: подстрока «скрыто»
                # после casefold, а не только маркер [скрыто].
                int("скрыто" in raw.casefold()),
            )
            query_cache[raw] = info
        return info

    for index, (raw_query, raw_title) in enumerate(zip(queries, titles)):
        (
            query_text,
            query_words,
            query_numbers,
            first_query_word,
            query_length,
            query_redacted,
        ) = query_info(raw_query)
        title_text, title_words, title_numbers, _ = normalize_text(raw_title)
        query_code = query_to_code.get(query_text)
        if query_code is None:
            query_code = len(query_to_code)
            query_to_code[query_text] = query_code
        title_code = title_to_code.get(title_text)
        if title_code is None:
            title_code = len(title_to_code)
            title_to_code[title_text] = title_code
        query_codes[index] = query_code
        title_codes[index] = title_code
        query_word_count = len(query_words)
        title_word_count = len(title_words)
        overlap = len(query_words & title_words)
        features[index, 0] = query_length
        features[index, 1] = len(title_text)
        features[index, 2] = query_word_count
        features[index, 3] = title_word_count
        features[index, 4] = len(title_text) - query_length
        features[index, 5] = overlap / max(1, title_word_count)
        features[index, 6] = 2.0 * overlap / max(1, query_word_count + title_word_count)
        features[index, 7] = float(bool(query_text) and title_text.startswith(query_text))
        features[index, 8] = float(
            bool(first_query_word) and first_query_word in title_words
        )
        features[index, 9] = float(bool(query_words) and query_words == title_words)
        features[index, 10] = len(query_numbers)
        features[index, 11] = len(title_numbers)
        # То же правило, что и для query: подстрока «скрыто» в исходном тексте.
        features[index, 12] = int("скрыто" in raw_title.casefold())
        features[index, 13] = query_redacted
        if index and index % 1_000_000 == 0:
            log_progress(f"текстовые признаки: {index:,}/{row_count:,}")
    log_progress(
        f"текстовые признаки готовы: {row_count:,}; "
        f"уникальных запросов {len(query_to_code):,}, заголовков {len(title_to_code):,}"
    )
    return (
        query_codes,
        title_codes,
        len(query_to_code),
        len(title_to_code),
        feature_names,
        features,
    )


def load_base_frame(train_csv: Path, test_csv: Path) -> pd.DataFrame:
    """Читает train/test, проверяет пересечение поисков и сортирует по group."""
    train = load_source_csv(train_csv, has_target=True)
    test = load_source_csv(test_csv, has_target=False)
    train["target"] = train["target"].astype(np.float32)
    test["target"] = np.full(len(test), np.nan, dtype=np.float32)
    train["is_test"] = np.int8(0)
    test["is_test"] = np.int8(1)
    if len(set(train.search_id.unique()) & set(test.search_id.unique())):
        raise RuntimeError("search_id встречается и в train, и в test")
    frame = pd.concat([train, test], axis=0, ignore_index=True)
    del train, test
    gc.collect()
    if not frame.search_id.is_monotonic_increasing:
        frame = frame.sort_values("search_id", kind="stable").reset_index(drop=True)
    if frame.duplicated(KEY_COLUMNS).any():
        raise RuntimeError("В данных повторяются пары search_id, item_id")
    group_codes, unique_groups = pd.factorize(frame["search_id"], sort=False)
    frame["group"] = group_codes.astype(np.int32)
    log_progress(f"всего строк {len(frame):,}, поисков {len(unique_groups):,}")
    return frame


def attach_retrieval_features(frame: pd.DataFrame) -> None:
    """Приклеивает лексические и retrieval-признаки из кэшей к base-таблице."""
    train_retrieval = retrieval_signals.retrieval_cache_path(
        DATA_DIR / "train.csv.gz", RETRIEVAL_TRAIN_END
    )
    test_retrieval = retrieval_signals.retrieval_cache_path(
        DATA_DIR / "test.csv.gz", RETRIEVAL_TRAIN_END
    )
    for path in (train_retrieval, test_retrieval):
        if not path.is_file():
            raise FileNotFoundError(
                f"Нет кэша {path}; сначала запустите retrieval_signals.py"
            )

    retrieval_columns = list(TEXT_FEATURES) + list(
        retrieval_signals.RETRIEVAL_FEATURES
    )
    for column in retrieval_columns:
        frame[column] = np.nan

    train_mask = frame.is_test.to_numpy() == 0
    for part_mask, cache_path, label in [
        (train_mask, train_retrieval, "train"),
        (~train_mask, test_retrieval, "test"),
    ]:
        indices = frame.index[part_mask]
        keys = frame.loc[indices, KEY_COLUMNS]
        cached = load_cached_features(keys, cache_path, retrieval_columns)
        frame.loc[indices, retrieval_columns] = cached.to_numpy(dtype=np.float32)
        del cached, keys, indices
        log_progress(f"приклеены кэши для {label}")
    gc.collect()


def attach_text_features(frame: pd.DataFrame) -> tuple[int, int]:
    """Добавляет коды query/title и лексические признаки по сырым текстам."""
    queries = frame["query"].fillna("").astype(str).to_numpy()
    titles = frame["title"].fillna("").astype(str).to_numpy()
    (
        query_codes,
        title_codes,
        query_count,
        title_count,
        text_feature_names,
        text_features,
    ) = encode_text_columns(queries, titles)
    frame["query_code"] = query_codes
    frame["title_code"] = title_codes
    for column_index, name in enumerate(text_feature_names):
        frame[name] = text_features[:, column_index]
    del queries, titles, text_features
    frame.drop(columns=["query", "title"], inplace=True)
    gc.collect()
    return query_count, title_count


def add_derived_numeric_features(frame: pd.DataFrame) -> None:
    """Добавляет логарифмы, признаки недавности и простые производные."""
    numeric = frame[SOURCE_NUMERIC_COLUMNS].astype(np.float32, copy=True)

    def add_column(name: str, values: np.ndarray | float) -> None:
        frame[name] = np.asarray(values, dtype=np.float32)

    pctr = numeric["pctr"].to_numpy(dtype=np.float32)
    price = numeric["price"].to_numpy(dtype=np.float32)
    age = numeric["item_age_days"].to_numpy(dtype=np.float32)
    price_positive = np.clip(price, 0, None)
    age_positive = np.clip(age, 0, None)
    add_column("log_price", np.log1p(price_positive))
    add_column("log_age", np.log1p(age_positive))
    add_column(
        "log_user_views",
        np.log1p(np.clip(numeric["user_views_7d"].to_numpy(), 0, None)),
    )
    add_column(
        "log_user_logcat_views",
        np.log1p(np.clip(numeric["user_logcat_views_7d"].to_numpy(), 0, None)),
    )
    add_column(
        "log_user_item_views",
        np.log1p(np.clip(numeric["user_item_views_7d"].to_numpy(), 0, None)),
    )
    view_flag = (numeric["user_item_views_7d"].to_numpy() > 0).astype(np.float32)
    add_column("user_item_view_flag", view_flag)
    add_column(
        "user_item_view_ratio",
        numeric["user_item_views_7d"].to_numpy()
        / (numeric["user_logcat_views_7d"].to_numpy() + 1.0),
    )
    add_column(
        "user_other_views",
        numeric["user_views_7d"].to_numpy()
        - numeric["user_logcat_views_7d"].to_numpy(),
    )
    item_hours = numeric["user_item_hours_since_view"].to_numpy()
    logcat_hours = numeric["user_logcat_hours_since_view"].to_numpy()
    add_column("item_recency_missing", np.isnan(item_hours).astype(np.float32))
    add_column("logcat_recency_missing", np.isnan(logcat_hours).astype(np.float32))
    add_column(
        "item_hours_decay_24",
        np.where(np.isnan(item_hours), 0.0, np.exp(-item_hours / 24.0)),
    )
    add_column(
        "item_hours_decay_168",
        np.where(np.isnan(item_hours), 0.0, np.exp(-item_hours / 168.0)),
    )
    add_column(
        "logcat_hours_decay_24",
        np.where(np.isnan(logcat_hours), 0.0, np.exp(-logcat_hours / 24.0)),
    )
    add_column(
        "item_viewed_6h",
        np.where(np.isnan(item_hours), 0.0, (item_hours <= 6).astype(np.float32)),
    )
    add_column(
        "item_viewed_24h",
        np.where(np.isnan(item_hours), 0.0, (item_hours <= 24).astype(np.float32)),
    )
    add_column(
        "item_viewed_72h",
        np.where(np.isnan(item_hours), 0.0, (item_hours <= 72).astype(np.float32)),
    )
    with np.errstate(divide="ignore"):
        add_column(
            "log_item_hours",
            np.log1p(
                np.where(np.isnan(item_hours), -1.0, np.clip(item_hours, 0, None))
            ),
        )
        add_column(
            "log_logcat_hours",
            np.log1p(
                np.where(
                    np.isnan(logcat_hours), -1.0, np.clip(logcat_hours, 0, None)
                )
            ),
        )
    pctr_clipped = np.clip(pctr, 1e-4, 1.0 - 1e-4)
    add_column("pctr_logit", np.log(pctr_clipped / (1.0 - pctr_clipped)))
    price_vs_median = numeric["price_vs_user_logcat_median_7d"].to_numpy()
    add_column("price_below_user_median", (price_vs_median < 0).astype(np.float32))
    add_column(
        "price_vs_user_median_abs",
        np.abs(np.where(np.isnan(price_vs_median), 0.0, price_vs_median)),
    )
    add_column(
        "log_user_median_price",
        np.log1p(
            np.clip(numeric["user_logcat_median_view_price_7d"].to_numpy(), 0, None)
        ),
    )


def add_within_search_features(frame: pd.DataFrame) -> None:
    """Добавляет ранги, z-score и отклонения от медианы внутри одного поиска."""
    grouped = frame.groupby("group", sort=False)
    group_size = grouped["group"].transform("size").to_numpy(dtype=np.float32)
    frame["search_size"] = group_size
    frame["search_size_log"] = np.log1p(group_size)

    def add_search_relative(
        column: str,
        rank_ascending: bool = False,
        gap: bool = True,
        zscore: bool = True,
        rank: bool = True,
    ) -> None:
        values = frame[column].to_numpy(dtype=np.float32)
        if rank:
            frame[f"{column}_grp_rank"] = (
                grouped[column]
                .rank(method="average", ascending=rank_ascending, pct=True)
                .astype(np.float32)
            )
        if gap:
            maximum = grouped[column].transform("max").to_numpy(dtype=np.float32)
            median = grouped[column].transform("median").to_numpy(dtype=np.float32)
            frame[f"{column}_gap_max"] = maximum - values
            frame[f"{column}_diff_median"] = values - median
        if zscore:
            mean = grouped[column].transform("mean").to_numpy(dtype=np.float32)
            std = grouped[column].transform("std").to_numpy(dtype=np.float32)
            frame[f"{column}_grp_z"] = ((values - mean) / (std + 1e-6)).astype(
                np.float32
            )

    add_search_relative("pctr", rank_ascending=True, gap=True, zscore=True, rank=True)
    frame["pctr_to_grp_max"] = (
        frame["pctr"].to_numpy()
        / (grouped["pctr"].transform("max").to_numpy(dtype=np.float32) + 1e-6)
    )
    add_search_relative(
        "log_price", rank_ascending=True, gap=True, zscore=True, rank=True
    )
    add_search_relative(
        "log_age", rank_ascending=True, gap=True, zscore=True, rank=True
    )
    for column in WITHIN_SEARCH_SIGNALS:
        add_search_relative(
            column, rank_ascending=False, gap=True, zscore=True, rank=True
        )
    frame["bm25_minus_median"] = frame["bm25_words"].to_numpy() - grouped[
        "bm25_words"
    ].transform("median").to_numpy(dtype=np.float32)
    frame["grp_any_item_view"] = grouped["user_item_view_flag"].transform("max").to_numpy(
        dtype=np.float32
    )
    frame["grp_sum_item_view"] = grouped["user_item_view_flag"].transform("sum").to_numpy(
        dtype=np.float32
    )


def add_unsupervised_statistics(
    frame: pd.DataFrame, query_count: int, title_count: int
) -> dict[str, int]:
    """Добавляет коды идентификаторов и unsupervised-статистики по train+test."""
    category_codes, unique_categories = pd.factorize(frame["category"])
    location_codes, unique_locations = pd.factorize(frame["location_id"])
    catloc_codes, unique_catlocs = pd.factorize(
        frame["category"].astype(np.int64) * 1_000_000_007
        + frame["location_id"].astype(np.int64)
    )
    item_codes, unique_items = pd.factorize(frame["item_id"])
    frame["category_code"] = category_codes.astype(np.int32)
    frame["location_code"] = location_codes.astype(np.int32)
    frame["cat_loc_code"] = catloc_codes.astype(np.int32)
    frame["item_code"] = item_codes.astype(np.int32)
    n_codes = {
        "query_code": int(query_count),
        "title_code": int(title_count),
        "item_code": int(len(unique_items)),
        "category_code": int(len(unique_categories)),
        "location_code": int(len(unique_locations)),
        "cat_loc_code": int(len(unique_catlocs)),
    }
    log_progress(f"размеры словарей: {n_codes}")
    frame["category_freq"] = np.log1p(
        np.bincount(category_codes, minlength=len(unique_categories))[category_codes]
    ).astype(np.float32)
    frame["location_freq"] = np.log1p(
        np.bincount(location_codes, minlength=len(unique_locations))[location_codes]
    ).astype(np.float32)

    for key, name in [
        (frame["category_code"], "category"),
        (frame["location_code"], "location"),
    ]:
        temporary = pd.DataFrame(
            {
                "k": key,
                "lp": frame["log_price"].to_numpy(),
                "p": frame["pctr"].to_numpy(),
                "la": frame["log_age"].to_numpy(),
            }
        )
        aggregated = temporary.groupby("k", sort=False).agg(
            lp_med=("lp", "median"),
            p_med=("p", "median"),
            la_med=("la", "median"),
        )
        median_log_price = (
            aggregated["lp_med"].reindex(key.to_numpy()).to_numpy(dtype=np.float32)
        )
        median_pctr = (
            aggregated["p_med"].reindex(key.to_numpy()).to_numpy(dtype=np.float32)
        )
        median_log_age = (
            aggregated["la_med"].reindex(key.to_numpy()).to_numpy(dtype=np.float32)
        )
        frame[f"price_vs_{name}_median_log"] = frame["log_price"].to_numpy() - median_log_price
        frame[f"pctr_vs_{name}_median"] = frame["pctr"].to_numpy() - median_pctr
        frame[f"age_vs_{name}_median_log"] = frame["log_age"].to_numpy() - median_log_age
        del temporary, aggregated, median_log_price, median_pctr, median_log_age

    for code_column, count, prefix in [
        ("query_code", n_codes["query_code"], "query"),
        ("title_code", n_codes["title_code"], "title"),
        ("item_code", n_codes["item_code"], "item"),
    ]:
        codes = frame[code_column].to_numpy()
        frequencies = np.bincount(codes, minlength=count).astype(np.float32)
        frame[f"{prefix}_freq_rows"] = np.log1p(frequencies[codes]).astype(np.float32)
        if prefix in ("query", "item"):
            temporary = pd.DataFrame({"c": codes, "g": frame["group"].to_numpy()})
            search_frequencies = (
                temporary.drop_duplicates()
                .groupby("c")
                .size()
                .reindex(np.arange(count), fill_value=0)
                .to_numpy(dtype=np.float32)
            )
            frame[f"{prefix}_freq_searches"] = np.log1p(
                search_frequencies[codes]
            ).astype(np.float32)
            del temporary, search_frequencies
        del codes, frequencies

    temporary = pd.DataFrame(
        {"c": frame["query_code"].to_numpy(), "d": frame["day"].to_numpy()}
    ).drop_duplicates()
    query_days = (
        temporary.groupby("c")
        .size()
        .reindex(np.arange(n_codes["query_code"]), fill_value=0)
        .to_numpy(dtype=np.float32)
    )
    frame["query_freq_days"] = np.log1p(
        query_days[frame["query_code"].to_numpy()]
    ).astype(np.float32)
    del temporary, query_days
    return n_codes


def write_base_output(frame: pd.DataFrame, n_codes: dict[str, int]) -> None:
    """Пишет feature_metadata.json и parquet-таблицы train_base/test_base."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    excluded = {
        "search_id",
        "item_id",
        "target",
        "day",
        "group",
        "is_test",
        "query",
        "title",
        "query_code",
        "title_code",
        "item_code",
        "category_code",
        "location_code",
        "cat_loc_code",
        *CATEGORICAL_FEATURES,
    }
    feature_columns = [column for column in frame.columns if column not in excluded]
    metadata = {
        "numeric_features": feature_columns,
        "categorical_features": CATEGORICAL_FEATURES,
        "n_codes": n_codes,
        "text_features": list(TEXT_FEATURES),
        "retrieval_features": list(retrieval_signals.RETRIEVAL_FEATURES),
        "semantic_features": [],
        "uses_external_semantic_model": False,
    }
    (CACHE_DIR / "feature_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    log_progress(
        f"базовых признаков: {len(feature_columns)} числовых "
        f"+ {len(CATEGORICAL_FEATURES)} категориальных"
    )
    for part, mask in [("train", frame.is_test == 0), ("test", frame.is_test == 1)]:
        output_path = CACHE_DIR / f"{part}_base.parquet"
        part_frame = frame.loc[mask].reset_index(drop=True)
        part_frame.to_parquet(output_path, index=False)
        log_progress(
            f"сохранено {output_path.name}: {len(part_frame):,} строк, "
            f"{len(part_frame.columns)} колонок"
        )
        del part_frame
    log_progress("базовые признаки готовы")


def build_base_features() -> None:
    """Собирает базовые таблицы train и test из предоставленных CSV.

    Используются только колонки из датасета и детерминированные признаки
    по тексту запроса и заголовка.
    """
    frame = load_base_frame(DATA_DIR / "train.csv.gz", DATA_DIR / "test.csv.gz")
    attach_retrieval_features(frame)
    query_count, title_count = attach_text_features(frame)
    add_derived_numeric_features(frame)
    add_within_search_features(frame)
    n_codes = add_unsupervised_statistics(frame, query_count, title_count)
    gc.collect()
    write_base_output(frame, n_codes)


def main() -> None:
    """Точка входа: собирает базовые таблицы признаков."""
    build_base_features()


if __name__ == "__main__":
    main()
