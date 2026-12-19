"""Listwise-трансформер для ранжирования кандидатов одного поиска.

Модель видит все объявления поиска сразу и может сравнивать их между собой.
Непрерывные признаки нормируются, категориальные кодируются эмбеддингами,
после чего Transformer-энкодер строит контекстные векторы и выдаёт скор
каждой позиции.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd
import torch
from torch import nn

SEARCH_BATCH_SIZE = 128
LOG_SCALED_EXACT = {"item_age_days"}
LOG_SCALED_SUFFIXES = ("_views_7d", "_hours_since_view", "_price_7d")


class ListwiseRanker(nn.Module):
    """Скорит кандидатов поиска с учётом их окружения."""

    def __init__(self, feature_count: int, cardinalities: list[int]) -> None:
        super().__init__()
        self.category_embeddings = nn.ModuleList(
            nn.Embedding(size, 8) for size in cardinalities
        )
        self.input_projection = nn.Sequential(
            nn.Linear(feature_count + 8 * len(cardinalities), 64),
            nn.GELU(),
            nn.LayerNorm(64),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=64,
            nhead=4,
            dim_feedforward=128,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            layer, num_layers=2, enable_nested_tensor=False
        )
        self.score_head = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 1))

    def forward(
        self,
        numeric: torch.Tensor,
        categorical: torch.Tensor,
        padding: torch.Tensor,
    ) -> torch.Tensor:
        categories = [
            embedding(categorical[..., index])
            for index, embedding in enumerate(self.category_embeddings)
        ]
        items = self.input_projection(torch.cat([numeric, *categories], dim=-1))
        contextual = self.transformer_encoder(
            items, src_key_padding_mask=padding
        )
        return (
            self.score_head(contextual)
            .squeeze(-1)
            .float()
            .masked_fill(padding, -1e9)
        )


def prepare_numeric(
    frame: pd.DataFrame, continuous: list[str]
) -> np.ndarray:
    """Готовит непрерывные признаки: float32, NaN вместо бесконечностей.

    Возраст и счётчики просмотров сжимаем логарифмом — так длинные хвосты
    меньше мешают модели. Остальные признаки оставляем как есть.
    """
    values = frame[continuous].to_numpy(dtype=np.float32, copy=True)
    values[~np.isfinite(values)] = np.nan
    for column, name in enumerate(continuous):
        if name == "price_vs_user_logcat_median_7d":
            continue
        if name in LOG_SCALED_EXACT or name.endswith(LOG_SCALED_SUFFIXES):
            values[:, column] = np.sign(values[:, column]) * np.log1p(
                np.abs(values[:, column])
            )
    return values


def prepare_model_inputs(
    frame: pd.DataFrame,
    continuous: list[str],
    center: np.ndarray,
    scale: np.ndarray,
    mappings: dict[str, dict[int, int]],
) -> tuple[np.ndarray, np.ndarray]:
    """Нормирует непрерывные признаки и кодирует категории.

    Пропуски заменяются нулём после нормировки, а их положение сохраняется
    отдельными индикаторами — модели важно отличать ноль от отсутствия.
    """
    values = prepare_numeric(frame, continuous)
    missing = ~np.isfinite(values)
    values = np.clip((values - center) / scale, -10, 10)
    values[missing] = 0
    encoded = np.column_stack(
        [
            frame[name].map(mapping).fillna(0).to_numpy(dtype=np.int64)
            for name, mapping in mappings.items()
        ]
    )
    return np.concatenate([values, missing.astype(np.float32)], axis=1), encoded


def search_bounds(groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Возвращает начала и размеры поисков; группы должны быть отсортированы."""
    groups = np.asarray(groups)
    if len(groups) == 0:
        raise ValueError("Пустой список групп")
    if np.any(groups[1:] < groups[:-1]):
        raise ValueError("Группы должны быть отсортированы")
    starts = np.r_[0, np.flatnonzero(groups[1:] != groups[:-1]) + 1]
    sizes = np.diff(np.r_[starts, len(groups)])
    return starts, sizes


def iter_search_batches(
    starts: np.ndarray,
    sizes: np.ndarray,
    group_indices: np.ndarray,
    rng: np.random.Generator | None = None,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Идёт по батчам поисков, группируя похожие по размеру.

    В один батч попадают поиски с близким числом кандидатов, чтобы padding
    был не слишком большим. Если передан rng, порядок поисков и батчей
    перемешивается.
    """
    batches: list[np.ndarray] = []
    buckets = (sizes[group_indices] - 1) // 8
    for bucket in np.unique(buckets):
        indices = group_indices[buckets == bucket]
        if rng is not None:
            indices = rng.permutation(indices)
        batches.extend(
            indices[offset : offset + SEARCH_BATCH_SIZE]
            for offset in range(0, len(indices), SEARCH_BATCH_SIZE)
        )
    if rng is not None:
        rng.shuffle(batches)
    for batch in batches:
        positions = np.arange(sizes[batch].max())
        padding = positions[None, :] >= sizes[batch, None]
        rows = np.where(padding, 0, starts[batch, None] + positions[None, :])
        yield rows, padding


def to_device(array: np.ndarray, device: torch.device) -> torch.Tensor:
    """Переносит numpy-массив на устройство обучения."""
    return torch.as_tensor(array, device=device)


def predict_scores(
    model: ListwiseRanker,
    numeric: np.ndarray,
    categorical: np.ndarray,
    starts: np.ndarray,
    sizes: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    """Считает скоры для всех строк и возвращает их в исходном порядке."""
    predictions = np.empty(len(numeric), dtype=np.float32)
    model.eval()
    with torch.inference_mode():
        for rows, padding in iter_search_batches(
            starts, sizes, np.arange(len(starts))
        ):
            scores = (
                model(
                    to_device(numeric[rows], device),
                    to_device(categorical[rows], device),
                    to_device(padding, device),
                )
                .cpu()
                .numpy()
            )
            predictions[rows[~padding]] = scores[~padding]
    return predictions
