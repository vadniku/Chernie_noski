"""Финальное обучение: listwise-трансформер со snapshot averaging.

Пайплайн (обучение на train-днях 0–4, прогноз для test):
  1. `python -m pipeline.build_features`
  2. `python -m pipeline.causal_features`
  3. `python -m pipeline.train`

Модель:
  - 138 непрерывных и 2 категориальных признака, без внешних моделей;
  - listwise-трансформер, фиксированные 8 эпох, AdamW, listwise cross-entropy;
  - 11 seed; для каждого seed тестовые скоры после эпох 3–8 нормируются
    внутри поиска и усредняются;
  - затем усредняются снапшот-скоры всех 11 seed;
  - результат выравнивается по sample_submission и пишется в
    `pipeline/out/submission.csv`.

Валидация на дне 4 (обучение на днях 0–3) даёт NDCG@10 = 0.30835827
для этого набора seed и эпох; воспроизводимый расчёт — в `pipeline/validate.py`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from avito_ranker.pack_submission import align_predictions  # noqa: E402
from pipeline import training_utils  # noqa: E402

TRAIN_PATH = training_utils.CACHE_DIR / "train_features.parquet"
TEST_PATH = training_utils.CACHE_DIR / "test_features.parquet"
META_PATH = training_utils.CACHE_DIR / "feature_metadata.json"
SEEDS = (42, 7, 13, 21, 33, 55, 77, 101, 202, 303, 404)
EPOCHS = 8
SNAPSHOT_EPOCHS = (3, 4, 5, 6, 7, 8)
# Day-4 метрика получена в отдельном validation-прогоне; финальный скрипт её не
# пересчитывает, а сохраняет в отчёте как ориентир.
REFERENCE_VAL_DAY4_NDCG = 0.30835827
SUBMISSION_PATH = training_utils.OUTPUT_DIR / "submission.csv"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Разбирает параметры обучения."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    return parser.parse_args(argv)


def validate_metadata() -> dict:
    """Проверяет, что метаданные описывают итоговую схему без внешних моделей."""
    metadata = json.loads(META_PATH.read_text(encoding="utf-8"))
    if metadata.get("uses_external_semantic_model") is not False:
        raise ValueError(
            "feature_metadata.json должен подтверждать отсутствие внешней модели"
        )
    if metadata.get("semantic_features"):
        raise ValueError("В feature_metadata.json не должно быть семантических признаков")
    expected_categorical = ["category", "location_id"]
    if metadata.get("categorical_features") != expected_categorical:
        raise ValueError(
            "Неожиданные категориальные признаки: "
            f"{metadata.get('categorical_features')}"
        )
    return metadata


def resolve_feature_schema() -> tuple[list[str], list[str]]:
    """Сверяет колонки train/test и выбирает 138+2 признака трансформера."""
    categorical = ["category", "location_id"]
    train_columns = training_utils.numeric_columns_from_parquet(
        TRAIN_PATH, categorical
    )
    test_columns = training_utils.numeric_columns_from_parquet(
        TEST_PATH, categorical
    )
    if set(train_columns) != set(test_columns):
        raise ValueError("Наборы числовых признаков train и test различаются")
    bad_columns = [
        column
        for column in train_columns
        if "e5" in column.lower() or "semantic" in column.lower()
    ]
    if bad_columns:
        raise ValueError(f"В таблице признаков есть E5/семантика: {bad_columns}")
    continuous, categorical = training_utils.select_transformer_features(
        train_columns, categorical
    )
    if len(continuous) != 138 or categorical != ["category", "location_id"]:
        raise ValueError(
            f"Неожиданный набор признаков: {len(continuous)} + {len(categorical)}"
        )
    training_utils.log_progress(
        f"Признаки трансформера: {len(continuous)} непрерывных "
        f"+ {len(categorical)} категориальных"
    )
    return continuous, categorical


def save_test_scores(
    final_scores: np.ndarray,
    seed_scores: dict[int, np.ndarray],
    seeds: list[int],
) -> None:
    """Сохраняет итоговые и seed-скоры test в pipeline/artifacts."""
    training_utils.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    np.save(
        training_utils.ARTIFACTS_DIR / "test_scores.npy",
        final_scores.astype(np.float32),
    )
    np.savez(
        training_utils.ARTIFACTS_DIR / "test_scores_by_seed.npz",
        **{
            f"s{seed}": seed_scores[seed].astype(np.float32)
            for seed in seeds
        },
    )


def write_submission(test_meta: pd.DataFrame, final_scores: np.ndarray) -> str:
    """Выравнивает скоры по test и sample_submission и пишет submission.csv."""
    predictions = pd.DataFrame(
        {
            "search_id": test_meta["search_id"].to_numpy(),
            "item_id": test_meta["item_id"].to_numpy(),
            "score": final_scores,
        }
    )
    official_keys = pd.read_csv(
        training_utils.DATA_DIR / "test.csv.gz",
        usecols=training_utils.KEY_COLUMNS,
        dtype=str,
        keep_default_na=False,
    )
    aligned = align_predictions(official_keys, predictions)
    sample_keys = pd.read_csv(
        training_utils.DATA_DIR / "sample_submission.csv",
        usecols=training_utils.KEY_COLUMNS,
        dtype=str,
        keep_default_na=False,
    )
    aligned = align_predictions(sample_keys, aligned)
    training_utils.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    aligned.to_csv(SUBMISSION_PATH, index=False)
    return hashlib.sha256(SUBMISSION_PATH.read_bytes()).hexdigest().upper()


def write_model_info(
    args: argparse.Namespace,
    snapshot_epochs: tuple[int, ...],
    continuous: list[str],
    categorical: list[str],
    train_data: training_utils.PreparedTrainData,
    test_data: training_utils.PreparedInferenceData,
    seed_seconds: dict[int, float],
    digest: str,
    started: float,
) -> dict:
    """Формирует и сохраняет model_info.json."""
    info = {
        "model": "snapshot-averaged listwise Transformer",
        "uses_external_semantic_model": False,
        "features": {
            "continuous": len(continuous),
            "categorical": categorical,
        },
        "seeds": list(args.seeds),
        "epochs": args.epochs,
        "snapshot_epochs": list(snapshot_epochs),
        "train_days": [0, 1, 2, 3, 4],
        "train_rows": int(train_data.row_count),
        "train_positive_searches": int(len(train_data.positive_searches)),
        "test_rows": int(len(test_data.metadata)),
        "test_searches": int(len(test_data.starts)),
        "val_day4_ndcg10": REFERENCE_VAL_DAY4_NDCG,
        "seed_seconds": {
            str(key): round(value, 1) for key, value in seed_seconds.items()
        },
        "seconds": round(time.time() - started, 1),
        "submission": "pipeline/out/submission.csv",
        "submission_sha256": digest,
    }
    (training_utils.ARTIFACTS_DIR / "model_info.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return info


def main(argv: list[str] | None = None) -> None:
    """Обучает ансамбль, пишет скоры, сабмит и model_info.json."""
    args = parse_args(argv)
    device = torch.device(args.device)
    snapshot_epochs = tuple(epoch for epoch in SNAPSHOT_EPOCHS if epoch <= args.epochs)
    if not snapshot_epochs:
        raise ValueError("Нет эпох для снапшотов в пределах --epochs")
    started = time.time()

    validate_metadata()
    continuous, categorical = resolve_feature_schema()

    train_data = training_utils.prepare_training_split(
        TRAIN_PATH, continuous, categorical, max_day=4
    )
    test_data = training_utils.prepare_inference_split(
        TEST_PATH,
        continuous,
        categorical,
        train_data.center,
        train_data.scale,
        train_data.mappings,
        has_target=False,
        label="Test",
    )

    seed_scores: dict[int, np.ndarray] = {}
    seed_seconds: dict[int, float] = {}
    for seed in args.seeds:
        scores, seconds, _ = training_utils.train_seed_model(
            seed,
            train_data,
            test_data,
            epochs=args.epochs,
            snapshot_epochs=snapshot_epochs,
            device=device,
            eval_label="test",
        )
        seed_scores[seed] = scores
        seed_seconds[seed] = seconds

    final_scores = np.mean([seed_scores[seed] for seed in args.seeds], axis=0)
    if not np.isfinite(final_scores).all():
        raise ValueError("Итоговые скоры содержат NaN или бесконечность")

    save_test_scores(final_scores, seed_scores, args.seeds)
    digest = write_submission(test_data.metadata, final_scores)
    info = write_model_info(
        args,
        snapshot_epochs,
        continuous,
        categorical,
        train_data,
        test_data,
        seed_seconds,
        digest,
        started,
    )
    training_utils.log_progress(
        f"Записан {SUBMISSION_PATH} ({len(test_data.metadata):,} строк) "
        f"за {info['seconds']} с; sha256={digest}"
    )


if __name__ == "__main__":
    main()
