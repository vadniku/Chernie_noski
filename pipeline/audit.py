"""Аудит итогового решения: схема, причинность, метрика и сабмит.

Скрипт проверяет только текущую реализацию и её артефакты:
  1. `feature_metadata.json` не заявляет внешних моделей и семантических колонок.
  2. В `train_features.parquet` / `test_features.parquet` нет E5/semantic-колонок,
     а Transformer получает ровно 138 непрерывных + 2 категориальных признака.
  3. Причинная сборка воспроизводится независимым пересчётом expanding-window
     target encoding и агрегатов из `train_base.parquet` / `test_base.parquet`.
  4. `model_info.json` соответствует рецепту, а `submission.csv` — формату,
     ключам, финитности скоров и сохранённым `test_scores.npy`.

Результат пишется в `pipeline/artifacts/audit_report.json`.
"""
from __future__ import annotations

import gc
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import build_features  # noqa: E402
from pipeline import causal_features  # noqa: E402
from pipeline import train as train_script  # noqa: E402
from pipeline import training_utils  # noqa: E402
from avito_ranker.feature_schema import CATEGORICAL_FEATURES  # noqa: E402

CACHE = training_utils.CACHE_DIR
ARTIFACTS = training_utils.ARTIFACTS_DIR
OUTPUT = training_utils.OUTPUT_DIR
TRAIN_FEATURES_PATH = CACHE / "train_features.parquet"
TEST_FEATURES_PATH = CACHE / "test_features.parquet"
TRAIN_BASE_PATH = CACHE / "train_base.parquet"
TEST_BASE_PATH = CACHE / "test_base.parquet"
METADATA_PATH = CACHE / "feature_metadata.json"
MODEL_INFO_PATH = ARTIFACTS / "model_info.json"
TEST_SCORES_PATH = ARTIFACTS / "test_scores.npy"
SUBMISSION_PATH = OUTPUT / "submission.csv"
PUBLISHED_SUBMISSION_SHA256 = (
    "0F76C959611DA09556206D3D5AD8240DB906ADF12DD62229C13B3809E867D776"
)
BASE_COLUMNS = [
    "day",
    "target",
    "group",
    "query_code",
    "title_code",
    "item_code",
    "category_code",
    "location_code",
    "cat_loc_code",
    "log_price",
    "pctr",
    "log_age",
]
CODE_COLUMNS = (
    "query_code",
    "title_code",
    "item_code",
    "category_code",
    "location_code",
    "cat_loc_code",
)
RELATIVE_TARGET_ENCODING_COLUMNS = (
    "te_item_gain",
    "te_title_gain",
    "te_query_gain",
    "te_item_click",
    "te_item_contact",
    "te_query_contact",
)
DAY0_ZERO_DERIVATIVE_COLUMNS = [
    "te_query_gain_minus_cat",
    "te_item_gain_minus_cat",
    "te_title_gain_minus_query",
    "te_query_click_minus_cat",
    "te_query_contact_minus_cat",
    *(f"{column}_grp_diff" for column in RELATIVE_TARGET_ENCODING_COLUMNS),
]


class AuditRecorder:
    """Накапливает результаты проверок и подробности для отчёта."""

    def __init__(self) -> None:
        self.report: dict = {"checks": {}, "details": {}}
        self.failures: list[str] = []

    def check(self, name: str, condition: bool, **details: object) -> None:
        """Записывает проверку и печатает её результат."""
        passed = bool(condition)
        self.report["checks"][name] = passed
        if details:
            self.report["details"][name] = details
        print(f"{'OK  ' if passed else 'FAIL'} {name} {details}", flush=True)
        if not passed:
            self.failures.append(name)


def expected_target_encoding(
    prior: pd.DataFrame,
    codes: np.ndarray,
    n_codes: dict[str, int],
    key: str,
    prefix: str,
    alpha_gain: float,
    alpha_contact: float,
) -> dict[str, np.ndarray]:
    """Независимо пересчитывает сглаженные TE по прошлым строкам prior."""
    target = prior["target"].to_numpy(dtype=np.float64)
    count = np.bincount(
        prior[key].to_numpy(dtype=np.int64),
        minlength=int(n_codes[key]),
    ).astype(np.float64)
    gain = np.bincount(
        prior[key].to_numpy(dtype=np.int64),
        weights=target,
        minlength=int(n_codes[key]),
    )
    click = np.bincount(
        prior[key].to_numpy(dtype=np.int64),
        weights=(target > 0).astype(np.float64),
        minlength=int(n_codes[key]),
    )
    contact = np.bincount(
        prior[key].to_numpy(dtype=np.int64),
        weights=(target == 3).astype(np.float64),
        minlength=int(n_codes[key]),
    )
    prior_gain = target.mean()
    prior_click = (target > 0).mean()
    prior_contact = (target == 3).mean()
    code_counts = count[codes]
    return {
        f"te_{prefix}_gain": (
            (gain[codes] + alpha_gain * prior_gain)
            / (code_counts + alpha_gain)
        ).astype(np.float32),
        f"te_{prefix}_click": (
            (click[codes] + alpha_gain * prior_click)
            / (code_counts + alpha_gain)
        ).astype(np.float32),
        f"te_{prefix}_contact": (
            (contact[codes] + alpha_contact * prior_contact)
            / (code_counts + alpha_contact)
        ).astype(np.float32),
        f"te_{prefix}_count": np.log1p(code_counts).astype(np.float32),
        f"te_{prefix}_seen": (code_counts > 0).astype(np.float32),
    }


def expected_aggregates(
    prior: pd.DataFrame,
    target_codes: dict[str, np.ndarray],
    target_values: dict[str, np.ndarray],
    n_codes: dict[str, int],
    stride: int,
) -> dict[str, np.ndarray]:
    """Независимо пересчитывает unsupervised-агрегаты по прошлым строкам prior."""
    category_counts = np.bincount(
        prior["category_code"].to_numpy(dtype=np.int64),
        minlength=int(n_codes["category_code"]),
    )
    location_counts = np.bincount(
        prior["location_code"].to_numpy(dtype=np.int64),
        minlength=int(n_codes["location_code"]),
    )
    expected: dict[str, np.ndarray] = {
        "category_freq": np.log1p(
            category_counts[target_codes["category_code"]]
        ).astype(np.float32),
        "location_freq": np.log1p(
            location_counts[target_codes["location_code"]]
        ).astype(np.float32),
    }
    for code_column in ("query_code", "title_code", "item_code"):
        count = int(n_codes[code_column])
        frequencies = np.bincount(
            prior[code_column].to_numpy(dtype=np.int64), minlength=count
        )
        expected[f"{code_column.split('_')[0]}_freq_rows"] = np.log1p(
            frequencies[target_codes[code_column]]
        ).astype(np.float32)
    for code_column, other_column, output_column in [
        ("query_code", "group", "query_freq_searches"),
        ("item_code", "group", "item_freq_searches"),
        ("query_code", "day", "query_freq_days"),
    ]:
        count = int(n_codes[code_column])
        keys = (
            prior[code_column].to_numpy(dtype=np.int64) * stride
            + prior[other_column].to_numpy(dtype=np.int64)
        )
        frequencies = np.bincount(np.unique(keys) // stride, minlength=count)
        expected[output_column] = np.log1p(
            frequencies[target_codes[code_column]]
        ).astype(np.float32)
    medians = prior[["log_price", "pctr", "log_age"]].median()
    for key_column, name in [
        ("category_code", "category"),
        ("location_code", "location"),
    ]:
        count = int(n_codes[key_column])
        grouped_medians = prior.groupby(key_column, sort=False)[
            ["log_price", "pctr", "log_age"]
        ].median()
        arrays: dict[str, np.ndarray] = {}
        for column, short in [
            ("log_price", "lp"),
            ("pctr", "pc"),
            ("log_age", "la"),
        ]:
            filled = np.full(count, float(medians[column]), dtype=np.float64)
            filled[grouped_medians.index.to_numpy(dtype=np.int64)] = (
                grouped_medians[column].to_numpy(dtype=np.float64)
            )
            arrays[short] = filled
        codes = target_codes[key_column]
        expected[f"price_vs_{name}_median_log"] = (
            target_values["log_price"] - arrays["lp"][codes]
        ).astype(np.float32)
        expected[f"pctr_vs_{name}_median"] = (
            target_values["pctr"] - arrays["pc"][codes]
        ).astype(np.float32)
        expected[f"age_vs_{name}_median_log"] = (
            target_values["log_age"] - arrays["la"][codes]
        ).astype(np.float32)
    return expected


def max_abs_difference(expected: np.ndarray, actual: np.ndarray) -> float:
    """Считает максимальное абсолютное расхождение без пропуска NaN/inf.

    Несовпадение форм и любые нефинитные значения считаются провалом
    (возвращается ``inf``), чтобы пропуск или NaN не скрыли расхождение.
    """
    expected = np.asarray(expected, dtype=np.float64)
    actual = np.asarray(actual, dtype=np.float64)
    if expected.shape != actual.shape:
        return float("inf")
    if not np.isfinite(expected).all() or not np.isfinite(actual).all():
        return float("inf")
    return float(np.max(np.abs(expected - actual), initial=0.0))


def validate_metadata_and_schema(
    recorder: AuditRecorder,
) -> tuple[dict, list[str], list[str]]:
    """Проверяет метаданные, отсутствие E5 и итоговую схему 138+2."""
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    recorder.check(
        "metadata_declares_no_external_model",
        metadata.get("uses_external_semantic_model") is False
        and metadata.get("semantic_features") == [],
    )
    train_columns = pq.ParquetFile(TRAIN_FEATURES_PATH).schema.names
    test_columns = pq.ParquetFile(TEST_FEATURES_PATH).schema.names
    bad_train = sorted(
        column
        for column in train_columns
        if "e5" in column.lower() or "semantic" in column.lower()
    )
    bad_test = sorted(
        column
        for column in test_columns
        if "e5" in column.lower() or "semantic" in column.lower()
    )
    recorder.check(
        "train_features_no_semantic_columns",
        not bad_train,
        bad_columns=bad_train,
    )
    recorder.check(
        "test_features_no_semantic_columns",
        not bad_test,
        bad_columns=bad_test,
    )
    recorder.check(
        "train_test_feature_columns_identical",
        train_columns == test_columns,
        n_columns=len(train_columns),
    )
    categorical_names = list(CATEGORICAL_FEATURES)
    continuous, categorical = training_utils.select_transformer_features(
        training_utils.numeric_columns_from_parquet(
            TRAIN_FEATURES_PATH, categorical_names
        ),
        categorical_names,
    )
    bad_transformer = [
        column
        for column in continuous
        if "e5" in column.lower() or "semantic" in column.lower()
    ]
    recorder.check(
        "transformer_schema_138_plus_2",
        len(continuous) == 138
        and categorical == categorical_names
        and not bad_transformer,
        continuous=len(continuous),
        categorical=categorical,
        bad=bad_transformer,
    )
    return metadata, continuous, categorical


def validate_causal_features(
    recorder: AuditRecorder,
    metadata: dict,
) -> None:
    """Проверяет выравнивание base/causal и expanding-window пересчётом."""
    n_codes = metadata["n_codes"]
    encoding_columns = list(causal_features.TARGET_ENCODING_BASE_COLUMNS)
    aggregate_columns = list(causal_features.AGGREGATE_COLUMNS)

    base_train = pd.read_parquet(TRAIN_BASE_PATH, columns=BASE_COLUMNS)
    causal_train = pd.read_parquet(
        TRAIN_FEATURES_PATH,
        columns=[
            "day",
            "group",
            *aggregate_columns,
            *encoding_columns,
            *DAY0_ZERO_DERIVATIVE_COLUMNS,
        ],
    )
    recorder.check(
        "train_base_and_features_alignment",
        len(base_train) == len(causal_train)
        and np.array_equal(
            base_train["day"].to_numpy(), causal_train["day"].to_numpy()
        )
        and np.array_equal(
            base_train["group"].to_numpy(), causal_train["group"].to_numpy()
        ),
        rows=len(base_train),
    )
    day_train = base_train["day"].to_numpy()
    day_zero = day_train == 0
    day_zero_values = causal_train.loc[
        day_zero, [*aggregate_columns, *encoding_columns]
    ].to_numpy(dtype=np.float64)
    day_zero_max = max_abs_difference(
        np.zeros_like(day_zero_values), day_zero_values
    )
    recorder.check(
        "day0_target_dependent_features_zero",
        day_zero_max == 0.0,
        day0_rows=int(day_zero.sum()),
        max_abs=day_zero_max,
    )
    day_zero_derivatives = causal_train.loc[
        day_zero, DAY0_ZERO_DERIVATIVE_COLUMNS
    ].to_numpy(dtype=np.float64)
    day_zero_diff = max_abs_difference(
        np.zeros_like(day_zero_derivatives), day_zero_derivatives
    )
    recorder.check(
        "day0_target_encoding_differences_zero",
        day_zero_diff == 0.0,
        max_abs=day_zero_diff,
        n_columns=len(DAY0_ZERO_DERIVATIVE_COLUMNS),
    )
    del causal_train
    gc.collect()

    causal_encodings = pd.read_parquet(
        TRAIN_FEATURES_PATH, columns=["day", *encoding_columns]
    )
    causal_aggregates = pd.read_parquet(
        TRAIN_FEATURES_PATH, columns=["day", *aggregate_columns]
    )
    base_test = pd.read_parquet(TEST_BASE_PATH, columns=BASE_COLUMNS)
    causal_test = pd.read_parquet(
        TEST_FEATURES_PATH, columns=["group", *encoding_columns, *aggregate_columns]
    )
    causal_test_encodings = causal_test[encoding_columns]
    causal_test_aggregates = causal_test[aggregate_columns]
    recorder.check(
        "test_base_and_features_alignment",
        len(base_test) == len(causal_test)
        and np.array_equal(
            base_test["group"].to_numpy(), causal_test["group"].to_numpy()
        ),
        test_rows=len(base_test),
    )

    encoding_max_diff = 0.0
    aggregate_max_diff = 0.0
    checked_windows: list[str] = []
    for day in (1, 2, 3, 4):
        prior = base_train.loc[day_train < day]
        indices = np.flatnonzero(day_train == day)
        codes_day = {
            key: base_train[key].to_numpy(dtype=np.int64)[indices]
            for key in CODE_COLUMNS
        }
        for key, prefix, alpha_gain, alpha_contact in (
            build_features.TARGET_ENCODING_SPECS
        ):
            expected = expected_target_encoding(
                prior,
                codes_day[key],
                n_codes,
                key,
                prefix,
                alpha_gain,
                alpha_contact,
            )
            for column, values in expected.items():
                diff = max_abs_difference(
                    values,
                    causal_encodings[column]
                    .to_numpy(dtype=np.float32)[indices],
                )
                encoding_max_diff = max(encoding_max_diff, diff)
        target_values = {
            column: base_train[column].to_numpy(dtype=np.float32)[indices]
            for column in ("log_price", "pctr", "log_age")
        }
        stride = int(max(prior["group"].max(), base_test["group"].max())) + 1
        expected_agg = expected_aggregates(
            prior, codes_day, target_values, n_codes, stride
        )
        for column, values in expected_agg.items():
            diff = max_abs_difference(
                values,
                causal_aggregates[column]
                .to_numpy(dtype=np.float32)[indices],
            )
            aggregate_max_diff = max(aggregate_max_diff, diff)
        checked_windows.append(f"train_day{day}_from_days<{day}")
        print(
            f"  проверен train-день {day}: "
            f"TE={encoding_max_diff:.2e} AGG={aggregate_max_diff:.2e}",
            flush=True,
        )

    test_codes = {
        key: base_test[key].to_numpy(dtype=np.int64) for key in CODE_COLUMNS
    }
    for key, prefix, alpha_gain, alpha_contact in (
        build_features.TARGET_ENCODING_SPECS
    ):
        expected = expected_target_encoding(
            base_train,
            test_codes[key],
            n_codes,
            key,
            prefix,
            alpha_gain,
            alpha_contact,
        )
        for column, values in expected.items():
            diff = max_abs_difference(
                values, causal_test_encodings[column].to_numpy(dtype=np.float64)
            )
            encoding_max_diff = max(encoding_max_diff, diff)
    test_values = {
        column: base_test[column].to_numpy(dtype=np.float32)
        for column in ("log_price", "pctr", "log_age")
    }
    stride = int(max(base_train["group"].max(), base_test["group"].max())) + 1
    expected_test_agg = expected_aggregates(
        base_train, test_codes, test_values, n_codes, stride
    )
    for column, values in expected_test_agg.items():
        diff = max_abs_difference(
            values, causal_test_aggregates[column].to_numpy(dtype=np.float64)
        )
        aggregate_max_diff = max(aggregate_max_diff, diff)
    checked_windows.append("test_from_train_days0_4")

    recorder.check(
        "expanding_window_target_encodings_reproduced",
        encoding_max_diff < 1e-5,
        max_abs_diff=encoding_max_diff,
        windows=checked_windows,
    )
    recorder.check(
        "expanding_window_aggregates_reproduced",
        aggregate_max_diff < 1e-5,
        max_abs_diff=aggregate_max_diff,
        windows=checked_windows,
    )
    del (
        base_train,
        causal_encodings,
        causal_aggregates,
        base_test,
        causal_test,
        causal_test_encodings,
        causal_test_aggregates,
    )
    gc.collect()


def validate_model_info_and_submission(
    recorder: AuditRecorder,
    categorical: list[str],
) -> None:
    """Проверяет model_info.json, финальный CSV и сохранённые скоры test."""
    info_exists = MODEL_INFO_PATH.is_file()
    info = (
        json.loads(MODEL_INFO_PATH.read_text(encoding="utf-8"))
        if info_exists
        else {}
    )
    expected_features = {"continuous": 138, "categorical": categorical}
    recorder.check(
        "model_info_recipe_consistent",
        info_exists
        and info.get("uses_external_semantic_model") is False
        and info.get("features") == expected_features
        and info.get("seeds") == list(train_script.SEEDS)
        and info.get("epochs") == train_script.EPOCHS
        and info.get("snapshot_epochs") == list(train_script.SNAPSHOT_EPOCHS)
        and info.get("train_days") == [0, 1, 2, 3, 4]
        and abs(
            float(info.get("val_day4_ndcg10", float("nan")))
            - train_script.REFERENCE_VAL_DAY4_NDCG
        )
        < 1e-12,
        features=info.get("features"),
        seeds=info.get("seeds"),
        epochs=info.get("epochs"),
        snapshot_epochs=info.get("snapshot_epochs"),
        val_day4_ndcg10=info.get("val_day4_ndcg10"),
    )
    if not (info_exists and SUBMISSION_PATH.is_file()):
        recorder.check(
            "final_submission_present",
            False,
            info_exists=info_exists,
            submission_exists=SUBMISSION_PATH.is_file(),
        )
        return

    submission = pd.read_csv(
        SUBMISSION_PATH,
        dtype={"search_id": str, "item_id": str},
        keep_default_na=False,
        float_precision="round_trip",
    )
    sample = pd.read_csv(
        training_utils.DATA_DIR / "sample_submission.csv",
        usecols=training_utils.KEY_COLUMNS,
        dtype=str,
        keep_default_na=False,
    )
    scores = pd.to_numeric(submission["score"], errors="coerce").to_numpy(
        dtype=np.float64
    )
    recorder.check(
        "submission_format_and_keys",
        list(submission.columns) == ["search_id", "item_id", "score"]
        and len(submission) == len(sample)
        and not submission.duplicated(training_utils.KEY_COLUMNS).any()
        and submission[training_utils.KEY_COLUMNS]
        .reset_index(drop=True)
        .equals(sample.reset_index(drop=True)),
        rows=len(submission),
        columns=list(submission.columns),
    )
    recorder.check(
        "submission_scores_finite",
        bool(np.isfinite(scores).all()) and float(np.std(scores)) > 0.0,
        finite=bool(np.isfinite(scores).all()),
        mean=float(np.mean(scores)),
        std=float(np.std(scores)),
        n_unique=int(len(np.unique(scores))),
    )
    digest = hashlib.sha256(SUBMISSION_PATH.read_bytes()).hexdigest().upper()
    matches_model_info = info.get("submission_sha256") == digest
    matches_published = digest == PUBLISHED_SUBMISSION_SHA256
    recorder.check(
        "submission_sha256_matches_model_info",
        matches_model_info and matches_published,
        sha256=digest,
        matches_model_info=matches_model_info,
        matches_published_artifact=matches_published,
    )

    scores_exists = TEST_SCORES_PATH.is_file()
    saved_scores = np.load(TEST_SCORES_PATH) if scores_exists else np.array([])
    recorder.check(
        "saved_test_scores_finite_and_shaped",
        scores_exists
        and saved_scores.shape == (len(submission),)
        and bool(np.isfinite(saved_scores).all()),
        shape=list(saved_scores.shape),
    )
    if saved_scores.shape == (len(submission),):
        test_keys = pd.read_parquet(
            TEST_FEATURES_PATH, columns=training_utils.KEY_COLUMNS
        )
        predictions = test_keys.assign(score=saved_scores.astype(np.float64))
        merged = submission[training_utils.KEY_COLUMNS].merge(
            predictions,
            on=training_utils.KEY_COLUMNS,
            how="left",
            sort=False,
            validate="one_to_one",
        )
        diff = max_abs_difference(
            merged["score"].to_numpy(dtype=np.float64),
            scores,
        )
        recorder.check(
            "saved_test_scores_match_submission",
            diff < 1e-6,
            max_abs_diff=diff,
        )
        del merged, predictions, test_keys
    else:
        recorder.check(
            "saved_test_scores_match_submission",
            False,
            reason="форма сохранённых скоров не совпадает с сабмитом",
        )

    recorder.report["details"]["final_training"] = {
        "submission_sha256": info.get("submission_sha256"),
        "val_day4_ndcg10": info.get("val_day4_ndcg10"),
        "train_days": info.get("train_days"),
        "train_rows": info.get("train_rows"),
        "test_rows": info.get("test_rows"),
        "candidate_features": info.get("features"),
        "seeds": info.get("seeds"),
        "epochs": info.get("epochs"),
        "snapshot_epochs": info.get("snapshot_epochs"),
    }
    del submission, sample, saved_scores
    gc.collect()


def main() -> None:
    """Запускает все проверки и сохраняет audit_report.json."""
    started = time.time()
    recorder = AuditRecorder()
    metadata, _, categorical = validate_metadata_and_schema(recorder)
    validate_causal_features(recorder, metadata)
    validate_model_info_and_submission(recorder, categorical)
    recorder.report["seconds"] = round(time.time() - started, 1)
    recorder.report["passed"] = not recorder.failures
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    output_path = ARTIFACTS / "audit_report.json"
    output_path.write_text(
        json.dumps(
            recorder.report,
            ensure_ascii=False,
            indent=2,
            default=lambda value: (
                value.item() if hasattr(value, "item") else str(value)
            ),
        ),
        encoding="utf-8",
    )
    print(
        f"AUDIT {'PASS' if not recorder.failures else 'FAIL'}: записан {output_path}",
        flush=True,
    )
    if recorder.failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
