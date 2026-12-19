"""Воспроизводимая валидация на дне 4 тем же рецептом, что и финальное обучение.

Протокол:
  - обучение на train-днях 0–3 (день 4 не участвует в fit нормализации и эпохах);
  - проверка на дне 4: NDCG@10 по точной метрике Stepik;
  - для каждого seed усредняются per-search z-score эпох 3–8, затем скоры
    усредняются по seed-ам; это ровно та же схема, что в `pipeline/train.py`.

Результат пишется в `pipeline/artifacts/validation_report.json`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import train as final_train  # noqa: E402
from pipeline import training_utils  # noqa: E402

TRAIN_FEATURES_PATH = training_utils.CACHE_DIR / "train_features.parquet"
REPORT_PATH = training_utils.ARTIFACTS_DIR / "validation_report.json"
VALIDATION_DAY = 4
TRAIN_DAYS = (0, 1, 2, 3)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Разбирает параметры валидации."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=final_train.EPOCHS)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(final_train.SEEDS))
    parser.add_argument("--report", type=Path, default=REPORT_PATH)
    return parser.parse_args(argv)


def evaluate_ensemble(
    scores: np.ndarray,
    evaluator: training_utils.NDCGEvaluator,
) -> tuple[float, int]:
    """Считает NDCG@10 и число валидных поисков для итогового вектора скоров."""
    ndcg, valid_searches = evaluator(scores)
    return float(ndcg), int(valid_searches)


def run_validation(args: argparse.Namespace) -> dict:
    """Обучает seed-модели на днях 0–3 и считает NDCG@10 на дне 4."""
    started = time.time()
    device = torch.device(args.device)
    snapshot_epochs = tuple(
        epoch for epoch in final_train.SNAPSHOT_EPOCHS if epoch <= args.epochs
    )
    if not snapshot_epochs:
        raise ValueError("Нет эпох для снапшотов в пределах --epochs")

    continuous, categorical = final_train.resolve_feature_schema()
    train_data = training_utils.prepare_training_split(
        TRAIN_FEATURES_PATH, continuous, categorical, max_day=max(TRAIN_DAYS)
    )
    validation_data = training_utils.prepare_inference_split(
        TRAIN_FEATURES_PATH,
        continuous,
        categorical,
        train_data.center,
        train_data.scale,
        train_data.mappings,
        has_target=True,
        day=VALIDATION_DAY,
        label="Validation",
    )
    evaluator = training_utils.NDCGEvaluator(
        validation_data.groups,
        validation_data.metadata["item_id"].to_numpy(),
        validation_data.metadata["target"].to_numpy(dtype=np.float64),
    )
    valid_searches = int(evaluator.valid.sum())
    training_utils.log_progress(
        f"day-{VALIDATION_DAY}: строк {len(validation_data.metadata):,}, "
        f"поисков {len(validation_data.starts):,}, валидных {valid_searches:,}"
    )

    seed_scores: dict[int, np.ndarray] = {}
    per_seed_ndcg: dict[str, float] = {}
    epoch_sums = {
        epoch: np.zeros(len(validation_data.numeric), dtype=np.float64)
        for epoch in snapshot_epochs
    }
    for seed in args.seeds:
        scores, _, snapshot_scores = training_utils.train_seed_model(
            seed,
            train_data,
            validation_data,
            epochs=args.epochs,
            snapshot_epochs=snapshot_epochs,
            device=device,
            eval_label="val",
            collect_snapshot_scores=True,
        )
        if snapshot_scores is None:
            raise RuntimeError("Не собраны z-score снапшотов для валидации")
        seed_scores[seed] = scores
        seed_ndcg, _ = evaluate_ensemble(scores, evaluator)
        per_seed_ndcg[str(seed)] = seed_ndcg
        training_utils.log_progress(f"seed {seed}: val NDCG@10={seed_ndcg:.8f}")
        for epoch, values in snapshot_scores.items():
            epoch_sums[epoch] += values
        del snapshot_scores

    per_epoch_ndcg = {
        str(epoch): evaluate_ensemble(total / len(args.seeds), evaluator)[0]
        for epoch, total in epoch_sums.items()
    }
    ensemble_scores = np.mean(
        [seed_scores[seed] for seed in args.seeds], axis=0
    )
    ensemble_ndcg, valid_searches = evaluate_ensemble(ensemble_scores, evaluator)
    elapsed = round(time.time() - started, 1)
    report = {
        "protocol": {
            "train_days": list(TRAIN_DAYS),
            "validation_day": VALIDATION_DAY,
            "train_rows": int(train_data.row_count),
            "train_positive_searches": int(len(train_data.positive_searches)),
            "validation_rows": int(len(validation_data.metadata)),
            "validation_searches": int(len(validation_data.starts)),
            "valid_searches": valid_searches,
            "features": {
                "continuous": len(continuous),
                "categorical": categorical,
            },
            "seeds": list(args.seeds),
            "epochs": args.epochs,
            "snapshot_epochs": list(snapshot_epochs),
            "aggregation": (
                "per-search z-score per epoch -> mean epochs per seed -> mean seeds"
            ),
            "uses_external_semantic_model": False,
        },
        "ensemble_ndcg10": ensemble_ndcg,
        "per_seed_ndcg10": per_seed_ndcg,
        "per_snapshot_epoch_ndcg10": per_epoch_ndcg,
        "seconds": elapsed,
    }
    return report


def main(argv: list[str] | None = None) -> None:
    """Запускает валидацию и сохраняет отчёт."""
    args = parse_args(argv)
    report = run_validation(args)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    training_utils.log_progress(
        f"validation NDCG@10={report['ensemble_ndcg10']:.8f} "
        f"(seeds={len(report['per_seed_ndcg10'])}); записан {args.report}"
    )


if __name__ == "__main__":
    main()
