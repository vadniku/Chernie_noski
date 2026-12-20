"""Проверка упакованного сабмита BOOTCAMP-TOP10-1 по CSV со скорами.

Сверяются заголовок и отпечаток кандидатов, количество и тип индексов,
top-10 из CSV, а также ключи, уникальность, конечность скоров и число строк.
"""
from __future__ import annotations

import argparse
import base64
import binascii
import hashlib
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from avito_ranker import pack_submission as packer  # noqa: E402

KEY_COLUMNS = ["search_id", "item_id"]


def decode_packed(packed_path: Path) -> tuple[bytes, str, bytes]:
    """Читает упакованный файл и возвращает байты, отпечаток и индексы."""
    raw_bytes = packed_path.read_bytes()
    lines = raw_bytes.decode("ascii").splitlines()
    if len(lines) != 3:
        raise ValueError(f"Ожидались 3 строки, получено {len(lines)}")
    if lines[0] != packer.HEADER:
        raise ValueError(f"Неверный заголовок: {lines[0]!r}")
    try:
        compressed = base64.b64decode(lines[2], validate=True)
        raw_indices = zlib.decompress(compressed)
    except (binascii.Error, zlib.error) as error:
        raise ValueError(f"Не удалось распаковать индексы: {error}") from error
    return raw_bytes, lines[1], raw_indices


def verify_submission(
    packed_path: Path,
    submission_path: Path,
    candidates_path: Path,
    sample_path: Path | None = None,
) -> dict:
    """Проверяет упакованный файл и возвращает сводку для вывода."""
    raw_bytes, fingerprint, raw_indices = decode_packed(packed_path)

    candidates = pd.read_csv(
        candidates_path,
        usecols=KEY_COLUMNS,
        dtype=str,
        keep_default_na=False,
    ).sort_values(KEY_COLUMNS)
    if candidates.duplicated(KEY_COLUMNS).any():
        raise ValueError("В кандидатах повторяются пары search_id,item_id")
    if fingerprint != packer.candidate_fingerprint(candidates):
        raise ValueError("Отпечаток кандидатов не совпадает")

    candidates["item_position"] = candidates.groupby(
        "search_id", sort=False
    ).cumcount()
    group_sizes = candidates.groupby("search_id", sort=False).size()
    expected_count = int(group_sizes.clip(upper=packer.CUTOFF).sum())
    if expected_count == 0 or len(raw_indices) % expected_count != 0:
        raise ValueError("Длина массива индексов не делится на число позиций")
    width = len(raw_indices) // expected_count
    dtype = {1: "u1", 2: "<u2", 4: "<u4"}.get(width)
    if dtype is None:
        raise ValueError(f"Неожиданная ширина индекса: {width} байт")
    indices = np.frombuffer(raw_indices, dtype=dtype)
    if len(indices) != expected_count:
        raise ValueError(
            f"Распаковано {len(indices)} индексов, ожидалось {expected_count}"
        )
    if len(indices) and int(indices.max()) >= int(group_sizes.max()):
        raise ValueError("Индекс выходит за границы самого большого поиска")

    submission = pd.read_csv(
        submission_path,
        dtype={"search_id": str, "item_id": str},
        keep_default_na=False,
        float_precision="round_trip",
    )
    if (
        set(submission.columns) != {*KEY_COLUMNS, "score"}
        or len(submission.columns) != 3
    ):
        raise ValueError("В сабмите должны быть ровно search_id,item_id,score")
    if len(submission) != len(candidates):
        raise ValueError("Число строк сабмита не совпадает с кандидатами")
    if submission.duplicated(KEY_COLUMNS).any():
        raise ValueError("В сабмите повторяются пары search_id,item_id")
    scores = pd.to_numeric(submission["score"], errors="coerce").to_numpy(
        dtype=float
    )
    if not np.isfinite(scores).all():
        raise ValueError("В сабмите есть нефинитный score")

    merged = candidates[KEY_COLUMNS + ["item_position"]].merge(
        submission.assign(score=scores),
        on=KEY_COLUMNS,
        how="left",
        sort=False,
        validate="one_to_one",
    )
    if merged["score"].isna().any():
        raise ValueError("В сабмите не хватает пар из кандидатов")
    ranked = merged.sort_values(
        ["search_id", "score", "item_id"], ascending=[True, False, True]
    )
    in_top = ranked.groupby("search_id", sort=False).cumcount().lt(packer.CUTOFF)
    expected_positions = ranked.loc[in_top, "item_position"].to_numpy(dtype=dtype)
    if not np.array_equal(indices, expected_positions):
        mismatches = int((indices != expected_positions).sum())
        raise ValueError(
            f"Упакованный top-10 расходится с CSV ({mismatches} несовпадений)"
        )

    if sample_path is not None:
        sample = pd.read_csv(
            sample_path,
            usecols=KEY_COLUMNS,
            dtype=str,
            keep_default_na=False,
        )
        if not sample[KEY_COLUMNS].reset_index(drop=True).equals(
            submission[KEY_COLUMNS].reset_index(drop=True)
        ):
            raise ValueError(
                "Порядок ключей сабмита отличается от sample_submission"
            )

    return {
        "raw_bytes": raw_bytes,
        "rows": len(submission),
        "searches": int(group_sizes.size),
        "indices": len(indices),
        "width": width,
    }


def main() -> None:
    """Разбирает аргументы командной строки и печатает итог проверки."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packed", required=True, type=Path)
    parser.add_argument("--submission", required=True, type=Path)
    parser.add_argument("--candidates", required=True, type=Path)
    parser.add_argument("--sample", default=None, type=Path)
    args = parser.parse_args()

    try:
        summary = verify_submission(
            args.packed, args.submission, args.candidates, args.sample
        )
    except (ValueError, OSError, EOFError) as error:
        parser.exit(1, f"Ошибка проверки: {error}\n")

    raw_bytes = summary["raw_bytes"]
    digest = hashlib.sha256(raw_bytes).hexdigest().upper()
    ratio = len(raw_bytes) / 1024.0
    print(f"OK  {args.packed}")
    print(
        f"    строк={summary['rows']:,}  поисков={summary['searches']:,}  "
        f"индексов={summary['indices']:,}  ширина={summary['width']}B"
    )
    print(
        f"    размер={len(raw_bytes):,} байт ({ratio:.1f} KiB)  sha256={digest}"
    )


if __name__ == "__main__":
    main()
