"""Причинно-корректные признаки: агрегаты и target encoding по прошлым дням.

Скрипт берёт готовые `train_base.parquet` и `test_base.parquet` и заменяет
трансдуктивные агрегаты и leave-one-day-out кодировки на expanding-window версии:

  - строка train за день d видит только дни < d;
  - строка test видит только train-дни 0–4;
  - строки дня 0 получают нейтральные нули;
  - коды идентификаторов удаляются из таблиц для модели.

Результат пишется в `train_features.parquet` и `test_features.parquet`.
Остальные признаки, включая лексику и BM25-кэш по train-дням 0–3, остаются
без изменений.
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

from pipeline import build_features as base_features  # noqa: E402

CACHE = base_features.CACHE_DIR
ID_CODE_COLUMNS = [
    "query_code",
    "title_code",
    "item_code",
    "category_code",
    "location_code",
    "cat_loc_code",
]
AGGREGATE_COLUMNS = [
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
]
TARGET_ENCODING_BASE_COLUMNS: list[str] = []
for _code_column, _prefix, _alpha_gain, _alpha_contact in base_features.TARGET_ENCODING_SPECS:
    TARGET_ENCODING_BASE_COLUMNS.extend(
        f"te_{_prefix}_{suffix}"
        for suffix in ("gain", "click", "contact", "count", "seen")
    )


def log_progress(message: str) -> None:
    """Печатает сообщение о ходе причинной сборки с отметкой времени."""
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def count_unique_pairs(
    codes: np.ndarray, other: np.ndarray, code_count: int, stride: int
) -> np.ndarray:
    """Считает, в скольких уникальных парах (code, other) встречается код."""
    keys = codes.astype(np.int64) * stride + other.astype(np.int64)
    unique_keys = np.unique(keys)
    return np.bincount(unique_keys // stride, minlength=code_count).astype(np.float64)


def aggregate_statistics(source: pd.DataFrame, n_codes: dict) -> dict:
    """Собирает статистики по прошлым строкам для всех агрегатов."""
    category = source["category_code"].to_numpy(dtype=np.int64)
    location = source["location_code"].to_numpy(dtype=np.int64)
    query = source["query_code"].to_numpy(dtype=np.int64)
    title = source["title_code"].to_numpy(dtype=np.int64)
    item = source["item_code"].to_numpy(dtype=np.int64)
    group = source["group"].to_numpy(dtype=np.int64)
    day = source["day"].to_numpy(dtype=np.int64)

    n_category = int(n_codes["category_code"])
    n_location = int(n_codes["location_code"])
    n_query = int(n_codes["query_code"])
    n_title = int(n_codes["title_code"])
    n_item = int(n_codes["item_code"])

    stats: dict[str, np.ndarray] = {}
    stats["cat_count"] = np.bincount(category, minlength=n_category).astype(np.float64)
    stats["loc_count"] = np.bincount(location, minlength=n_location).astype(np.float64)
    stats["q_count"] = np.bincount(query, minlength=n_query).astype(np.float64)
    stats["t_count"] = np.bincount(title, minlength=n_title).astype(np.float64)
    stats["i_count"] = np.bincount(item, minlength=n_item).astype(np.float64)

    values = source[["log_price", "pctr", "log_age"]]
    global_median = values.median()
    for key_column, count, prefix in [
        ("category_code", n_category, "cat"),
        ("location_code", n_location, "loc"),
    ]:
        medians = source.groupby(key_column, sort=False)[
            ["log_price", "pctr", "log_age"]
        ].median()
        for column, suffix in [
            ("log_price", "lp"),
            ("pctr", "pc"),
            ("log_age", "la"),
        ]:
            filled = np.full(count, float(global_median[column]), dtype=np.float64)
            filled[medians.index.to_numpy(dtype=np.int64)] = medians[column].to_numpy(
                dtype=np.float64
            )
            stats[f"{prefix}_{suffix}"] = filled
        del medians
    del values, global_median

    stride = int(group.max()) + 1
    stats["q_searches"] = count_unique_pairs(query, group, n_query, stride)
    stats["i_searches"] = count_unique_pairs(item, group, n_item, stride)
    stats["q_days"] = count_unique_pairs(query, day, n_query, 16)
    return stats


def assign_aggregates(
    frame: pd.DataFrame,
    indices: np.ndarray,
    stats: dict,
    output: dict[str, np.ndarray],
) -> None:
    """Записывает агрегаты прошлых дней в строки с номерами indices."""
    category = frame["category_code"].to_numpy(dtype=np.int64)[indices]
    location = frame["location_code"].to_numpy(dtype=np.int64)[indices]
    query = frame["query_code"].to_numpy(dtype=np.int64)[indices]
    title = frame["title_code"].to_numpy(dtype=np.int64)[indices]
    item = frame["item_code"].to_numpy(dtype=np.int64)[indices]
    log_price = frame["log_price"].to_numpy(dtype=np.float32)[indices]
    pctr = frame["pctr"].to_numpy(dtype=np.float32)[indices]
    log_age = frame["log_age"].to_numpy(dtype=np.float32)[indices]

    output["category_freq"][indices] = np.log1p(stats["cat_count"][category]).astype(
        np.float32
    )
    output["location_freq"][indices] = np.log1p(stats["loc_count"][location]).astype(
        np.float32
    )
    output["price_vs_category_median_log"][indices] = (
        log_price - stats["cat_lp"][category]
    ).astype(np.float32)
    output["pctr_vs_category_median"][indices] = (
        pctr - stats["cat_pc"][category]
    ).astype(np.float32)
    output["age_vs_category_median_log"][indices] = (
        log_age - stats["cat_la"][category]
    ).astype(np.float32)
    output["price_vs_location_median_log"][indices] = (
        log_price - stats["loc_lp"][location]
    ).astype(np.float32)
    output["pctr_vs_location_median"][indices] = (
        pctr - stats["loc_pc"][location]
    ).astype(np.float32)
    output["age_vs_location_median_log"][indices] = (
        log_age - stats["loc_la"][location]
    ).astype(np.float32)
    output["query_freq_rows"][indices] = np.log1p(stats["q_count"][query]).astype(
        np.float32
    )
    output["query_freq_searches"][indices] = np.log1p(
        stats["q_searches"][query]
    ).astype(np.float32)
    output["query_freq_days"][indices] = np.log1p(stats["q_days"][query]).astype(
        np.float32
    )
    output["title_freq_rows"][indices] = np.log1p(stats["t_count"][title]).astype(
        np.float32
    )
    output["item_freq_rows"][indices] = np.log1p(stats["i_count"][item]).astype(
        np.float32
    )
    output["item_freq_searches"][indices] = np.log1p(
        stats["i_searches"][item]
    ).astype(np.float32)


def add_expanding_aggregates(
    train: pd.DataFrame,
    test: pd.DataFrame,
    metadata_path: Path = CACHE / "feature_metadata.json",
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Считает агрегаты по прошлым дням отдельно для train и test."""
    n_codes = json.loads(metadata_path.read_text(encoding="utf-8"))["n_codes"]
    output_train = {
        column: np.zeros(len(train), dtype=np.float32) for column in AGGREGATE_COLUMNS
    }
    output_test = {
        column: np.zeros(len(test), dtype=np.float32) for column in AGGREGATE_COLUMNS
    }
    train_days = train["day"].to_numpy()

    for day in np.sort(np.unique(train_days)):
        prior = train.loc[train_days < day]
        if prior.empty:
            log_progress(f"агрегаты, день {day}: прошлых строк нет, остаются нули")
            continue
        started = time.time()
        stats = aggregate_statistics(prior, n_codes)
        mask = train_days == day
        assign_aggregates(train, np.flatnonzero(mask), stats, output_train)
        log_progress(
            f"агрегаты, день {day}: прошлых строк {len(prior):,}, "
            f"заполнено {int(mask.sum()):,} за {time.time() - started:.1f} с"
        )
        del prior, stats

    started = time.time()
    stats = aggregate_statistics(train, n_codes)
    assign_aggregates(test, np.arange(len(test)), stats, output_test)
    log_progress(
        f"агрегаты, test: прошлых train-строк {len(train):,}, "
        f"заполнено {len(test):,} за {time.time() - started:.1f} с"
    )
    del stats
    gc.collect()
    return output_train, output_test


def target_encoding_counts(
    source: pd.DataFrame, code_column: str, code_count: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Считает count, сумму gain, click и contact по значению кода."""
    codes = source[code_column].to_numpy(dtype=np.int64)
    target = source["target"].to_numpy(dtype=np.float64)
    count = np.bincount(codes, minlength=code_count).astype(np.float64)
    gain = np.bincount(codes, weights=target, minlength=code_count)
    click = np.bincount(
        codes, weights=(target > 0).astype(np.float64), minlength=code_count
    )
    contact = np.bincount(
        codes, weights=(target == 3).astype(np.float64), minlength=code_count
    )
    return count, gain, click, contact


def apply_target_encoding(
    source: pd.DataFrame,
    indices: np.ndarray,
    stats: tuple,
    prior: dict,
    spec: tuple,
    output: dict,
) -> None:
    """Записывает сглаженные target encoding в строки indices."""
    code_column, prefix, alpha_gain, alpha_contact = spec
    count, gain, click, contact = stats
    codes = source[code_column].to_numpy(dtype=np.int64)[indices]
    code_counts = count[codes]
    output[f"te_{prefix}_gain"][indices] = (
        (gain[codes] + alpha_gain * prior["gain"]) / (code_counts + alpha_gain)
    ).astype(np.float32)
    output[f"te_{prefix}_click"][indices] = (
        (click[codes] + alpha_gain * prior["click"]) / (code_counts + alpha_gain)
    ).astype(np.float32)
    output[f"te_{prefix}_contact"][indices] = (
        (contact[codes] + alpha_contact * prior["contact"])
        / (code_counts + alpha_contact)
    ).astype(np.float32)
    output[f"te_{prefix}_count"][indices] = np.log1p(code_counts).astype(np.float32)
    output[f"te_{prefix}_seen"][indices] = (code_counts > 0).astype(np.float32)


def add_expanding_target_encodings(
    train: pd.DataFrame,
    test: pd.DataFrame,
    metadata_path: Path = CACHE / "feature_metadata.json",
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Считает target encoding только по прошлым дням."""
    n_codes = json.loads(metadata_path.read_text(encoding="utf-8"))["n_codes"]
    output_train = {
        column: np.zeros(len(train), dtype=np.float32)
        for column in TARGET_ENCODING_BASE_COLUMNS
    }
    output_test = {
        column: np.zeros(len(test), dtype=np.float32)
        for column in TARGET_ENCODING_BASE_COLUMNS
    }
    train_days = train["day"].to_numpy()

    for day in np.sort(np.unique(train_days)):
        prior_frame = train.loc[train_days < day]
        if prior_frame.empty:
            log_progress(f"target encoding, день {day}: прошлых строк нет, остаются нули")
            continue
        started = time.time()
        target = prior_frame["target"].to_numpy(dtype=np.float64)
        prior = {
            "gain": float(target.mean()),
            "click": float((target > 0).mean()),
            "contact": float((target == 3).mean()),
        }
        indices = np.flatnonzero(train_days == day)
        for spec in base_features.TARGET_ENCODING_SPECS:
            stats = target_encoding_counts(
                prior_frame, spec[0], int(n_codes[spec[0]])
            )
            apply_target_encoding(train, indices, stats, prior, spec, output_train)
            del stats
        log_progress(
            f"target encoding, день {day}: прошлых строк {len(prior_frame):,}, "
            f"заполнено {len(indices):,} за {time.time() - started:.1f} с"
        )
        del prior_frame, target

    started = time.time()
    target = train["target"].to_numpy(dtype=np.float64)
    prior = {
        "gain": float(target.mean()),
        "click": float((target > 0).mean()),
        "contact": float((target == 3).mean()),
    }
    indices = np.arange(len(test))
    for spec in base_features.TARGET_ENCODING_SPECS:
        stats = target_encoding_counts(train, spec[0], int(n_codes[spec[0]]))
        apply_target_encoding(test, indices, stats, prior, spec, output_test)
        del stats
    log_progress(
        f"target encoding, test: прошлых train-строк {len(train):,}, "
        f"заполнено {len(test):,} за {time.time() - started:.1f} с"
    )
    del target
    gc.collect()
    return output_train, output_test


def add_search_relative_encodings(
    features: dict[str, np.ndarray], groups: np.ndarray
) -> dict[str, np.ndarray]:
    """Добавляет разности target encoding и их положение внутри поиска."""
    features["te_query_gain_minus_cat"] = (
        features["te_query_gain"] - features["te_cat_gain"]
    )
    features["te_item_gain_minus_cat"] = (
        features["te_item_gain"] - features["te_cat_gain"]
    )
    features["te_title_gain_minus_query"] = (
        features["te_title_gain"] - features["te_query_gain"]
    )
    features["te_query_click_minus_cat"] = (
        features["te_query_click"] - features["te_cat_click"]
    )
    features["te_query_contact_minus_cat"] = (
        features["te_query_contact"] - features["te_cat_contact"]
    )
    frame = pd.DataFrame({"g": groups})
    for column in [
        "te_item_gain",
        "te_title_gain",
        "te_query_gain",
        "te_item_click",
        "te_item_contact",
        "te_query_contact",
    ]:
        values = features[column]
        frame["v"] = values
        mean = frame.groupby("g", sort=False)["v"].transform("mean").to_numpy(
            dtype=np.float32
        )
        std = frame.groupby("g", sort=False)["v"].transform("std").to_numpy(
            dtype=np.float32
        )
        features[f"{column}_grp_diff"] = (values - mean).astype(np.float32)
        features[f"{column}_grp_z"] = ((values - mean) / (std + 1e-6)).astype(
            np.float32
        )
        rank = frame.groupby("g", sort=False)["v"].rank(method="average", pct=True)
        features[f"{column}_grp_rank"] = rank.to_numpy(dtype=np.float32)
    return features


def main() -> None:
    """Собирает причинные таблицы признаков train и test."""
    started = time.time()
    base_train_path = CACHE / "train_base.parquet"
    base_test_path = CACHE / "test_base.parquet"
    metadata_path = CACHE / "feature_metadata.json"
    log_progress("загрузка базовых таблиц")
    train = pd.read_parquet(base_train_path)
    test = pd.read_parquet(base_test_path)
    log_progress(f"загружено: train={len(train):,}, test={len(test):,}")

    train = train.drop(
        columns=[column for column in AGGREGATE_COLUMNS if column in train.columns]
    )
    test = test.drop(
        columns=[column for column in AGGREGATE_COLUMNS if column in test.columns]
    )
    aggregate_train, aggregate_test = add_expanding_aggregates(
        train, test, metadata_path
    )
    for column in AGGREGATE_COLUMNS:
        train[column] = aggregate_train[column]
        test[column] = aggregate_test[column]
    del aggregate_train, aggregate_test
    gc.collect()

    encoding_train, encoding_test = add_expanding_target_encodings(
        train, test, metadata_path
    )
    for column in TARGET_ENCODING_BASE_COLUMNS:
        train[column] = encoding_train[column]
        test[column] = encoding_test[column]
    del encoding_train, encoding_test
    gc.collect()

    train_relative = add_search_relative_encodings(
        {
            column: train[column].to_numpy(dtype=np.float32)
            for column in TARGET_ENCODING_BASE_COLUMNS
        },
        train["group"].to_numpy(),
    )
    for column, values in train_relative.items():
        train[column] = values
    del train_relative
    test_relative = add_search_relative_encodings(
        {
            column: test[column].to_numpy(dtype=np.float32)
            for column in TARGET_ENCODING_BASE_COLUMNS
        },
        test["group"].to_numpy(),
    )
    for column, values in test_relative.items():
        test[column] = values
    del test_relative
    gc.collect()

    # Коды идентификаторов — ключи для расчёта, а не признаки модели.
    train = train.drop(
        columns=[column for column in ID_CODE_COLUMNS if column in train.columns]
    )
    test = test.drop(
        columns=[column for column in ID_CODE_COLUMNS if column in test.columns]
    )

    output_train = CACHE / "train_features.parquet"
    output_test = CACHE / "test_features.parquet"
    train.to_parquet(output_train, index=False)
    log_progress(
        f"сохранено {output_train.name}: {len(train):,} строк, "
        f"{len(train.columns)} колонок"
    )
    test.to_parquet(output_test, index=False)
    log_progress(
        f"сохранено {output_test.name}: {len(test):,} строк, "
        f"{len(test.columns)} колонок"
    )
    log_progress(f"готово за {time.time() - started:.1f} с")


if __name__ == "__main__":
    main()
