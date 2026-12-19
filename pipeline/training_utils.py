"""Общие утилиты пайплайна: признаки, метрика и обучение одного seed.

Здесь собраны чтение parquet-таблиц, выбор фиксированной схемы признаков,
точная метрика NDCG, нормировка скоров и цикл обучения listwise-трансформера.
Скрипты `train.py` и `validate.py` используют эти функции, чтобы рецепт
обучения был ровно один.
"""
from __future__ import annotations

import gc
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

from avito_ranker.feature_schema import (
    BASE_CONTINUOUS_FEATURES,
    EXTRA_TEXT_FEATURES,
    SEARCH_SIGNAL_COLUMNS,
    TARGET_ENCODING_FEATURES,
)
from avito_ranker.listwise_transformer import (
    ListwiseRanker,
    iter_search_batches,
    predict_scores,
    prepare_model_inputs,
    prepare_numeric,
    search_bounds,
)
from avito_ranker.text_signals import TEXT_FEATURES

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CACHE_DIR = ROOT / "pipeline" / "cache"
ARTIFACTS_DIR = ROOT / "pipeline" / "artifacts"
OUTPUT_DIR = ROOT / "pipeline" / "out"
KEY_COLUMNS = ["search_id", "item_id"]

__all__ = [
    "ARTIFACTS_DIR",
    "CACHE_DIR",
    "DATA_DIR",
    "KEY_COLUMNS",
    "NDCGEvaluator",
    "OUTPUT_DIR",
    "PreparedInferenceData",
    "PreparedTrainData",
    "ROOT",
    "log_progress",
    "numeric_columns_from_parquet",
    "prepare_inference_split",
    "prepare_training_split",
    "read_feature_table",
    "read_metadata",
    "search_bounds",
    "select_transformer_features",
    "train_seed_model",
    "zscore_within_search",
]


def log_progress(message: str) -> None:
    """Печатает сообщение о ходе обучения или проверки."""
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def numeric_columns_from_parquet(
    path: Path, categorical: list[str]
) -> list[str]:
    """Возвращает числовые колонки parquet без ключей и служебных полей."""
    names = pq.ParquetFile(path).schema.names
    excluded = {*KEY_COLUMNS, "group", "day", "target", "is_test", *categorical}
    return [name for name in names if name not in excluded]


def select_transformer_features(
    numeric_names: list[str], categorical: list[str]
) -> tuple[list[str], list[str]]:
    """Выбирает признаки трансформера в фиксированном порядке.

    Список задан явно, чтобы порядок колонок не зависел от parquet и
    случайных изменений в сборщике признаков.
    """
    available = set(numeric_names)
    desired = [
        *BASE_CONTINUOUS_FEATURES,
        *TEXT_FEATURES,
        "bm25_words",
        "char_3_5_cosine",
        "char_3_5_query_coverage",
        *EXTRA_TEXT_FEATURES,
    ]
    for column in SEARCH_SIGNAL_COLUMNS:
        desired.extend(
            [
                f"{column}_grp_rank",
                f"{column}_gap_max",
                f"{column}_diff_median",
                f"{column}_grp_z",
            ]
        )
    desired.extend(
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
            *TARGET_ENCODING_FEATURES,
        ]
    )
    selected: list[str] = []
    seen: set[str] = set()
    for column in desired:
        if column in available and column not in seen:
            selected.append(column)
            seen.add(column)
    missing = [column for column in desired if column not in available]
    if missing:
        log_progress(f"ВНИМАНИЕ: в таблице признаков нет колонок {missing}")
    return selected, list(categorical)


def read_metadata(path: Path, has_target: bool) -> pd.DataFrame:
    """Читает ключи, группу, день и target (если он есть)."""
    columns = [*KEY_COLUMNS, "group", "day"] + (["target"] if has_target else [])
    return pd.read_parquet(path, columns=columns)


def read_feature_table(
    path: Path, numeric: list[str], categorical: list[str]
) -> pd.DataFrame:
    """Читает только нужные признаки и приводит типы к float32/int32."""
    features = pd.read_parquet(path, columns=[*numeric, *categorical])
    for column in numeric:
        if features[column].dtype != np.float32:
            features[column] = features[column].astype(np.float32)
    for column in categorical:
        if features[column].dtype != np.int32:
            features[column] = features[column].astype(np.int32)
    return features


class NDCGEvaluator:
    """Точная метрика Stepik: линейный gain, отсечка 10, ничьи по item_id."""

    def __init__(
        self,
        groups: np.ndarray,
        items: np.ndarray,
        gain: np.ndarray,
    ) -> None:
        self.groups = np.asarray(groups)
        self.codes = pd.factorize(
            pd.Series(np.asarray(items)), sort=True
        )[0].astype(np.int32)
        self.gain = np.asarray(gain, dtype=np.float64)
        ideal_order = np.lexsort((self.codes, -self.gain, self.groups))
        group_sizes = np.unique(self.groups, return_counts=True)[1]
        self.starts = np.r_[0, np.cumsum(group_sizes)[:-1]]
        positions = np.arange(len(self.groups)) - np.repeat(self.starts, group_sizes)
        self.discount = np.where(
            positions < 10, 1.0 / np.log2(positions + 2.0), 0.0
        )
        self.ideal = np.add.reduceat(
            self.discount * self.gain[ideal_order], self.starts
        )
        self.valid = self.ideal > 0
        if not self.valid.any():
            raise ValueError("Нет поисков с положительным gain")

    def __call__(self, scores: np.ndarray) -> tuple[float, int]:
        scores = np.asarray(scores, dtype=np.float64)
        if scores.shape != self.groups.shape or not np.isfinite(scores).all():
            raise ValueError("Скоры должны быть конечными и совпадать по длине")
        order = np.lexsort((self.codes, -scores, self.groups))
        actual = np.add.reduceat(self.discount * self.gain[order], self.starts)
        return (
            float(np.mean(actual[self.valid] / self.ideal[self.valid])),
            int(self.valid.sum()),
        )


def zscore_within_search(scores: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Нормирует скоры внутри каждого поиска: среднее 0, std 1."""
    scores = np.asarray(scores, dtype=np.float64)
    starts, sizes = search_bounds(groups)
    means = np.add.reduceat(scores, starts) / sizes
    centered = scores - np.repeat(means, sizes)
    variances = np.add.reduceat(centered**2, starts) / sizes
    scales = np.maximum(np.sqrt(variances), 1e-8)
    return centered / np.repeat(scales, sizes)


def fit_input_normalizer(
    features: pd.DataFrame,
    continuous: list[str],
    categorical: list[str],
) -> tuple[np.ndarray, np.ndarray, dict[str, dict[int, int]]]:
    """Считает среднее, масштаб и словари категорий по train-признакам."""
    raw = prepare_numeric(features, continuous)
    center = np.nan_to_num(np.nanmean(raw, axis=0), nan=0.0)
    scale = np.nan_to_num(np.nanstd(raw, axis=0), nan=1.0)
    scale = np.where(scale > 1e-6, scale, 1.0)
    del raw
    mappings = {
        name: {
            int(value): index
            for index, value in enumerate(sorted(features[name].unique()), 1)
        }
        for name in categorical
    }
    return center, scale, mappings


@dataclass
class PreparedTrainData:
    """Готовые к обучению массивы одного train-среза."""

    numeric: np.ndarray
    categorical: np.ndarray
    targets: np.ndarray
    groups: np.ndarray
    starts: np.ndarray
    sizes: np.ndarray
    positive_searches: np.ndarray
    row_count: int
    search_count: int
    center: np.ndarray
    scale: np.ndarray
    mappings: dict[str, dict[int, int]]


@dataclass
class PreparedInferenceData:
    """Готовые к предсказанию массивы и метаданные строк."""

    metadata: pd.DataFrame
    groups: np.ndarray
    numeric: np.ndarray
    categorical: np.ndarray
    starts: np.ndarray
    sizes: np.ndarray


def prepare_training_split(
    path: Path,
    continuous: list[str],
    categorical: list[str],
    *,
    max_day: int,
) -> PreparedTrainData:
    """Готовит train-строки положительных поисков за дни 0..max_day.

    В обучение попадают только поиски, где среди выбранных дней был хотя бы
    один положительный gain; строки сортируются по group устойчиво.
    """
    train_meta = pd.read_parquet(path, columns=["group", "day", "target"])
    days = np.sort(train_meta["day"].unique())
    expected_days = np.arange(0, max_day + 1)
    if not all(day in days for day in expected_days):
        raise ValueError(f"Неожиданные train-дни: {days}")
    in_range = train_meta["day"].le(max_day).to_numpy()
    target_all = train_meta["target"].to_numpy(dtype=np.float32)
    positive_groups = pd.unique(
        train_meta.loc[in_range & (target_all > 0), "group"]
    )
    selected_mask = in_range & train_meta["group"].isin(positive_groups).to_numpy()
    selected_rows = np.flatnonzero(selected_mask)
    group_all = train_meta["group"].to_numpy()
    order = selected_rows[np.argsort(group_all[selected_rows], kind="stable")]
    groups = group_all[order]
    targets = target_all[order]
    del train_meta, target_all, group_all
    gc.collect()

    log_progress(
        f"Загрузка train-признаков: строк {len(order):,}, "
        f"поисков {len(positive_groups):,}"
    )
    features = read_feature_table(path, continuous, categorical)
    train_features = features.iloc[order].reset_index(drop=True)
    del features
    gc.collect()

    center, scale, mappings = fit_input_normalizer(
        train_features, continuous, categorical
    )
    numeric, categorical_values = prepare_model_inputs(
        train_features, continuous, center, scale, mappings
    )
    del train_features
    gc.collect()
    starts, sizes = search_bounds(groups)
    positive_searches = np.flatnonzero(np.add.reduceat(targets, starts) > 0)
    log_progress(
        f"Train-массивы готовы: {numeric.shape}, "
        f"поисков с gain {len(positive_searches):,}"
    )
    return PreparedTrainData(
        numeric=numeric,
        categorical=categorical_values,
        targets=targets,
        groups=groups,
        starts=starts,
        sizes=sizes,
        positive_searches=positive_searches,
        row_count=int(len(order)),
        search_count=int(len(positive_groups)),
        center=center,
        scale=scale,
        mappings=mappings,
    )


def prepare_inference_split(
    path: Path,
    continuous: list[str],
    categorical: list[str],
    center: np.ndarray,
    scale: np.ndarray,
    mappings: dict[str, dict[int, int]],
    *,
    has_target: bool = False,
    day: int | None = None,
    label: str = "Test",
) -> PreparedInferenceData:
    """Готовит строки для предсказания в порядке group.

    Если задан day, берутся только строки этого дня; иначе — вся таблица.
    """
    metadata = read_metadata(path, has_target=has_target)
    positions = np.arange(len(metadata))
    if day is not None:
        positions = positions[metadata["day"].to_numpy() == day]
        metadata = metadata.iloc[positions].reset_index(drop=True)
    order = np.argsort(metadata["group"].to_numpy(), kind="stable")
    if not np.array_equal(order, np.arange(len(metadata))):
        positions = positions[order]
        metadata = metadata.iloc[order].reset_index(drop=True)
    groups = metadata["group"].to_numpy()
    if len(groups) == 0 or np.any(groups[1:] < groups[:-1]):
        raise ValueError(f"{label}-группы не отсортированы")

    features = read_feature_table(path, continuous, categorical)
    selected_positions = positions
    if selected_positions.shape[0] != len(features) or np.any(
        selected_positions != np.arange(len(selected_positions))
    ):
        features = features.iloc[selected_positions].reset_index(drop=True)
    numeric, categorical_values = prepare_model_inputs(
        features, continuous, center, scale, mappings
    )
    del features
    gc.collect()
    starts, sizes = search_bounds(groups)
    log_progress(
        f"{label}-массивы готовы: {numeric.shape}, "
        f"строк {len(metadata):,}, поисков {len(starts):,}"
    )
    return PreparedInferenceData(
        metadata=metadata,
        groups=groups,
        numeric=numeric,
        categorical=categorical_values,
        starts=starts,
        sizes=sizes,
    )


def train_seed_model(
    seed: int,
    train_data: PreparedTrainData,
    eval_data: PreparedInferenceData,
    *,
    epochs: int,
    snapshot_epochs: tuple[int, ...],
    device: torch.device,
    eval_label: str = "test",
    collect_snapshot_scores: bool = False,
) -> tuple[np.ndarray, float, dict[int, np.ndarray] | None]:
    """Обучает одну seed-модель и усредняет z-score снимков на eval.

    Возвращает итоговый скор seed-а (среднее z-score по эпохам-снимкам),
    время обучения и, при необходимости, z-score каждого снимка.
    """
    started = time.time()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = ListwiseRanker(
        train_data.numeric.shape[1],
        [len(values) + 1 for values in train_data.mappings.values()],
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=5e-4, weight_decay=1e-3
    )
    snapshot_sum = np.zeros(len(eval_data.numeric), dtype=np.float64)
    snapshot_scores: dict[int, np.ndarray] | None = (
        {} if collect_snapshot_scores else None
    )
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = torch.zeros((), device=device)
        for rows, padding in iter_search_batches(
            train_data.starts,
            train_data.sizes,
            train_data.positive_searches,
            rng,
        ):
            gain = torch.as_tensor(
                np.where(padding, 0.0, train_data.targets[rows]), device=device
            )
            relevance = gain / gain.sum(dim=1, keepdim=True)
            optimizer.zero_grad(set_to_none=True)
            scores = model(
                torch.as_tensor(train_data.numeric[rows], device=device),
                torch.as_tensor(train_data.categorical[rows], device=device),
                torch.as_tensor(padding, device=device),
            )
            loss = -(relevance * scores.log_softmax(dim=1)).sum(dim=1).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.detach() * len(rows)
        message = (
            f"seed {seed} эпоха {epoch}/{epochs}: "
            f"loss={total_loss.item() / len(train_data.positive_searches):.6f}"
        )
        if epoch in snapshot_epochs:
            predictions = predict_scores(
                model,
                eval_data.numeric,
                eval_data.categorical,
                eval_data.starts,
                eval_data.sizes,
                device,
            )
            if not np.isfinite(predictions).all():
                raise ValueError(
                    f"Нефинитные прогнозы: seed={seed}, эпоха={epoch}"
                )
            zscores = zscore_within_search(predictions, eval_data.groups)
            snapshot_sum += zscores
            if snapshot_scores is not None:
                snapshot_scores[epoch] = zscores
            message += f" | {eval_label}_z std={zscores.std():.4f}"
        log_progress(message)
    seed_scores = (snapshot_sum / len(snapshot_epochs)).astype(np.float64)
    elapsed = time.time() - started
    log_progress(f"seed {seed} готов за {elapsed:.1f} с")
    del model, optimizer
    gc.collect()
    return seed_scores, elapsed, snapshot_scores
