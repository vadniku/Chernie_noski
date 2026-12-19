"""Проверки listwise-трансформера: маски, перестановки и предсказания."""

from __future__ import annotations

import numpy as np
import torch

from avito_ranker.listwise_transformer import (
    ListwiseRanker,
    predict_scores,
    search_bounds,
)


def _make_batch(sizes: list[int], feature_count: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    width = max(sizes)
    batch = len(sizes)
    numeric = rng.normal(size=(batch, width, feature_count)).astype(np.float32)
    categorical = rng.integers(0, 4, size=(batch, width, 2)).astype(np.int64)
    positions = np.arange(width)
    padding = positions[None, :] >= np.asarray(sizes)[:, None]
    return numeric, categorical, padding, positions


def test_transformer_masks_padding_and_ignores_extra_padding() -> None:
    torch.manual_seed(7)
    model = ListwiseRanker(feature_count=6, cardinalities=[5, 4]).eval()
    assert len(model.category_embeddings) == 2
    assert isinstance(model.transformer_encoder, torch.nn.TransformerEncoder)
    assert isinstance(model.score_head, torch.nn.Sequential)

    numeric, categorical, padding, _ = _make_batch([4, 2, 3], 6)
    with torch.no_grad():
        scores = model(
            torch.as_tensor(numeric),
            torch.as_tensor(categorical),
            torch.as_tensor(padding),
        )
        assert scores.shape == (3, 4)
        assert torch.equal(scores[padding], torch.full_like(scores[padding], -1e9))

        extra_rng = np.random.default_rng(1)
        wide_numeric = extra_rng.normal(size=(3, 6, 6)).astype(np.float32)
        wide_categorical = extra_rng.integers(0, 4, size=(3, 6, 2)).astype(np.int64)
        wide_numeric[:, :4] = numeric
        wide_categorical[:, :4] = categorical
        wide_padding = np.arange(6)[None, :] >= np.asarray([4, 2, 3])[:, None]
        wide_scores = model(
            torch.as_tensor(wide_numeric),
            torch.as_tensor(wide_categorical),
            torch.as_tensor(wide_padding),
        )
    assert torch.allclose(scores, wide_scores[:, :4], atol=1e-6)


def test_transformer_is_permutation_equivariant_within_a_search() -> None:
    torch.manual_seed(11)
    model = ListwiseRanker(feature_count=6, cardinalities=[5, 4]).eval()
    sizes = [3, 4]
    numeric, categorical, padding, _ = _make_batch(sizes, 6, seed=3)
    permutations = [[2, 0, 1], [3, 1, 0, 2]]
    permuted_numeric = numeric.copy()
    permuted_categorical = categorical.copy()
    for row, (size, order) in enumerate(zip(sizes, permutations, strict=True)):
        permuted_numeric[row, :size] = numeric[row, order]
        permuted_categorical[row, :size] = categorical[row, order]
    with torch.no_grad():
        original = model(
            torch.as_tensor(numeric),
            torch.as_tensor(categorical),
            torch.as_tensor(padding),
        )
        permuted = model(
            torch.as_tensor(permuted_numeric),
            torch.as_tensor(permuted_categorical),
            torch.as_tensor(padding),
        )
    for row, (size, order) in enumerate(zip(sizes, permutations, strict=True)):
        expected = original[row, order]
        assert torch.allclose(permuted[row, :size], expected, atol=1e-6)


def test_predict_scores_returns_unpadded_rows_in_original_order() -> None:
    torch.manual_seed(19)
    model = ListwiseRanker(feature_count=6, cardinalities=[5, 4]).eval()
    sizes = np.array([2, 5, 1, 12, 3], dtype=np.int64)
    starts = np.r_[0, np.cumsum(sizes)[:-1]].astype(np.int64)
    total = int(sizes.sum())
    rng = np.random.default_rng(21)
    numeric = rng.normal(size=(total, 6)).astype(np.float32)
    categorical = rng.integers(0, 4, size=(total, 2)).astype(np.int64)

    predicted = predict_scores(
        model, numeric, categorical, starts, sizes, torch.device("cpu")
    )
    assert predicted.shape == (total,)
    assert np.isfinite(predicted).all()

    expected = np.empty(total, dtype=np.float32)
    with torch.no_grad():
        for search_index, (start, size) in enumerate(
            zip(starts, sizes, strict=True)
        ):
            rows = slice(int(start), int(start + size))
            scores = model(
                torch.as_tensor(numeric[rows][None, :, :]),
                torch.as_tensor(categorical[rows][None, :, :]),
                torch.zeros((1, int(size)), dtype=torch.bool),
            )
            expected[rows] = scores[0].numpy()
    assert np.allclose(predicted, expected, atol=1e-4, rtol=1e-5)


def test_search_bounds_roundtrip_with_predict_scores_groups() -> None:
    groups = np.array([10, 10, 10, 12, 15, 15, 15, 15])
    starts, sizes = search_bounds(groups)
    assert starts.tolist() == [0, 3, 4]
    assert sizes.tolist() == [3, 1, 4]
    assert int(starts[-1] + sizes[-1]) == len(groups)
