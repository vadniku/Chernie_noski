"""Проверки упаковки, выравнивания и верификации сабмита Stepik."""

from __future__ import annotations

import base64
import hashlib
import os
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from avito_ranker.pack_submission import (
    CANDIDATE_KEY,
    CUTOFF,
    HEADER,
    align_predictions,
    candidate_fingerprint,
    encode_submission,
    index_format,
    pack_submission,
)
from pipeline.verify_submission import decode_packed, verify_submission

ROOT = Path(__file__).resolve().parents[1]
PACK_SCRIPT = ROOT / "src" / "avito_ranker" / "pack_submission.py"


def _submission_fixture() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for index in range(12):
        rows.append(("s1", f"i{index:02d}", float(index) / 100.0))
    rows.extend(
        [
            ("s2", "j1", 0.5),
            ("s2", "j2", 0.8),
            ("s2", "j3", 0.8),
        ]
    )
    submission = pd.DataFrame(rows, columns=["search_id", "item_id", "score"])
    candidates = submission[["search_id", "item_id"]].copy()
    return candidates, submission


def test_index_format_boundaries() -> None:
    assert index_format(1) == "B"
    assert index_format(256) == "B"
    assert index_format(257) == "H"
    assert index_format(65536) == "H"
    assert index_format(65537) == "I"


def test_candidate_fingerprint_uses_length_prefixes_and_order() -> None:
    left = pd.DataFrame(
        {"search_id": ["a", "ab"], "item_id": ["bc", "c"]}
    )
    right = pd.DataFrame(
        {"search_id": ["a", "ab"], "item_id": ["bc", "c"]}
    )
    expected = hashlib.sha256(b"1:a2:bc2:ab1:c").hexdigest()
    assert candidate_fingerprint(left) == expected
    assert candidate_fingerprint(right) == expected

    swapped = pd.DataFrame(
        {"search_id": ["ab", "a"], "item_id": ["c", "bc"]}
    )
    assert candidate_fingerprint(swapped) != expected

    collision_candidate = pd.DataFrame(
        {"search_id": ["a"], "item_id": ["bc"]}
    )
    other = pd.DataFrame({"search_id": ["ab"], "item_id": ["c"]})
    assert candidate_fingerprint(
        collision_candidate
    ) != candidate_fingerprint(other)


def test_align_predictions_restores_candidate_order_and_validates() -> None:
    keys = pd.DataFrame(
        {"search_id": ["s1", "s1", "s2"], "item_id": ["a", "b", "c"]}
    )
    predictions = pd.DataFrame(
        {
            "search_id": ["s2", "s1", "s1"],
            "item_id": ["c", "a", "b"],
            "score": ["0.3", "0.1", "0.2"],
        }
    )
    aligned = align_predictions(keys, predictions)
    assert aligned[["search_id", "item_id"]].values.tolist() == [
        ["s1", "a"],
        ["s1", "b"],
        ["s2", "c"],
    ]
    assert aligned["score"].tolist() == pytest.approx([0.1, 0.2, 0.3])

    with pytest.raises(ValueError, match="три колонки"):
        align_predictions(keys, predictions.drop(columns=["score"]))
    with pytest.raises(ValueError, match="три колонки"):
        align_predictions(
            keys, predictions.assign(extra=1)
        )
    with pytest.raises(ValueError, match="непустые"):
        align_predictions(keys.iloc[0:0], predictions)

    duplicate_keys = pd.DataFrame(
        {"search_id": ["s1", "s1"], "item_id": ["a", "a"]}
    )
    with pytest.raises(ValueError, match="повторяется"):
        align_predictions(duplicate_keys, predictions)
    with pytest.raises(ValueError, match="повторяется"):
        align_predictions(
            keys,
            pd.concat([predictions, predictions.iloc[[0]]], ignore_index=True),
        )
    with pytest.raises(ValueError, match="конечным"):
        align_predictions(keys, predictions.assign(score=["1", "2", "nan"]))
    with pytest.raises(ValueError, match="конечным"):
        align_predictions(keys, predictions.assign(score=["1", "2", "inf"]))
    with pytest.raises(ValueError, match="Число пар"):
        align_predictions(keys, predictions.iloc[:2])
    with pytest.raises(ValueError, match="различаются"):
        align_predictions(keys, predictions.assign(item_id=["c", "a", "x"]))
    with pytest.raises(ValueError, match="непустые"):
        align_predictions(
            keys.assign(item_id=["a", "", "c"]), predictions
        )


def test_pack_submission_orders_indices_and_handles_ties() -> None:
    candidates, submission = _submission_fixture()
    merged = align_predictions(candidates, submission)
    packed = pack_submission(merged.sample(frac=1.0, random_state=3))
    lines = packed.splitlines()
    assert len(lines) == 3
    assert lines[0] == HEADER
    assert lines[1] == candidate_fingerprint(
        candidates.sort_values(CANDIDATE_KEY)
    )
    raw = zlib.decompress(base64.b64decode(lines[2]))
    indices = np.frombuffer(raw, dtype="u1")
    # s1: топ-10 из 12 — позиции 11,10,...,2 (позиции по item_id).
    expected = list(range(11, 1, -1)) + [1, 2, 0]
    assert indices.tolist() == expected
    assert len(indices) == CUTOFF + 3


def test_pack_submission_uses_two_byte_indices_for_large_searches() -> None:
    submission = pd.DataFrame(
        {
            "search_id": "big",
            "item_id": [f"i{index:03d}" for index in range(300)],
            "score": np.arange(300, dtype=np.float64),
        }
    )
    candidates = submission[["search_id", "item_id"]]
    packed = pack_submission(candidates.assign(score=submission["score"]))
    lines = packed.splitlines()
    raw = zlib.decompress(base64.b64decode(lines[2]))
    assert len(raw) == CUTOFF * 2
    indices = np.frombuffer(raw, dtype="<u2")
    assert indices.tolist() == list(range(299, 289, -1))


def _write_files(tmp_path: Path) -> tuple[pd.DataFrame, pd.DataFrame, Path, Path, Path]:
    candidates, submission = _submission_fixture()
    # Сабмит и sample идут в порядке «сначала s2, затем s1».
    submission = pd.concat(
        [submission[submission.search_id == "s2"], submission[submission.search_id == "s1"]],
        ignore_index=True,
    )
    candidates_path = tmp_path / "candidates.csv"
    submission_path = tmp_path / "submission.csv"
    sample_path = tmp_path / "sample.csv"
    candidates.to_csv(candidates_path, index=False)
    submission.to_csv(submission_path, index=False)
    submission[["search_id", "item_id"]].to_csv(sample_path, index=False)
    return candidates, submission, candidates_path, submission_path, sample_path


def test_verify_submission_accepts_valid_pack_and_rejects_corruption(
    tmp_path,
) -> None:
    candidates, submission, candidates_path, submission_path, sample_path = (
        _write_files(tmp_path)
    )
    merged = align_predictions(
        pd.read_csv(candidates_path, dtype=str, keep_default_na=False),
        submission,
    )
    packed_path = tmp_path / "packed.txt"
    packed_path.write_text(pack_submission(merged), encoding="ascii")
    raw_bytes, fingerprint, raw_indices = decode_packed(packed_path)
    assert raw_bytes == packed_path.read_bytes()
    assert fingerprint == candidate_fingerprint(candidates.sort_values(CANDIDATE_KEY))
    assert len(raw_indices) == (CUTOFF + 3) * 1

    summary = verify_submission(
        packed_path, submission_path, candidates_path, sample_path
    )
    assert summary["rows"] == len(submission)
    assert summary["searches"] == 2
    assert summary["indices"] == CUTOFF + 3
    assert summary["width"] == 1

    def write_packed(name: str, text: str) -> Path:
        path = tmp_path / name
        path.write_text(text, encoding="ascii")
        return path

    with pytest.raises(ValueError, match="3 строки"):
        decode_packed(write_packed("two_lines.txt", "a\nb\n"))
    bad_base64 = write_packed(
        "bad_base64.txt", f"{HEADER}\n{'0' * 64}\n!!!!\n"
    )
    with pytest.raises(ValueError, match="распаковать"):
        decode_packed(bad_base64)
    bad_zlib = write_packed(
        "bad_zlib.txt",
        f"{HEADER}\n{'0' * 64}\n{base64.b64encode(b'not-zlib').decode('ascii')}\n",
    )
    with pytest.raises(ValueError, match="распаковать"):
        decode_packed(bad_zlib)
    bad_header = write_packed(
        "bad_header.txt", packed_path.read_text(encoding="ascii").replace(HEADER, "OTHER", 1)
    )
    with pytest.raises(ValueError, match="заголовок"):
        verify_submission(bad_header, submission_path, candidates_path)

    wrong_fingerprint = write_packed(
        "wrong_fp.txt",
        f"{HEADER}\n{'0' * 64}\n{packed_path.read_text(encoding='ascii').splitlines()[2]}\n",
    )
    with pytest.raises(ValueError, match="Отпечаток"):
        verify_submission(wrong_fingerprint, submission_path, candidates_path)

    wrong_positions = np.frombuffer(raw_indices, dtype="u1").copy()
    wrong_positions[0] = 0
    corrupted = write_packed(
        "wrong_positions.txt",
        encode_submission(fingerprint, wrong_positions.tobytes()),
    )
    with pytest.raises(ValueError, match="расходится"):
        verify_submission(corrupted, submission_path, candidates_path)

    out_of_bounds = np.frombuffer(raw_indices, dtype="u1").copy()
    out_of_bounds[0] = 200
    out_of_bounds_path = write_packed(
        "out_of_bounds.txt",
        encode_submission(fingerprint, out_of_bounds.tobytes()),
    )
    with pytest.raises(ValueError, match="границы"):
        verify_submission(out_of_bounds_path, submission_path, candidates_path)

    swapped_sample = tmp_path / "swapped_sample.csv"
    submission[["search_id", "item_id"]].iloc[::-1].to_csv(
        swapped_sample, index=False
    )
    with pytest.raises(ValueError, match="Порядок ключей"):
        verify_submission(
            packed_path, submission_path, candidates_path, swapped_sample
        )

    broken_submission = tmp_path / "broken_submission.csv"
    broken = submission.copy()
    broken.loc[0, "score"] = np.nan
    broken.to_csv(broken_submission, index=False)
    with pytest.raises(ValueError, match="нефинитный"):
        verify_submission(packed_path, broken_submission, candidates_path)

    missing_row = tmp_path / "missing_row.csv"
    submission.iloc[1:].to_csv(missing_row, index=False)
    with pytest.raises(ValueError, match="Число строк"):
        verify_submission(packed_path, missing_row, candidates_path)


def test_pack_cli_is_repeatable_and_matches_function(tmp_path) -> None:
    _, submission, candidates_path, submission_path, _ = _write_files(tmp_path)
    output_path = tmp_path / "packed.txt"
    command = [
        sys.executable,
        str(PACK_SCRIPT),
        str(submission_path),
        "--candidates",
        str(candidates_path),
        "--output",
        str(output_path),
    ]
    merged = align_predictions(
        pd.read_csv(candidates_path, dtype=str, keep_default_na=False),
        submission,
    )
    expected = pack_submission(merged)
    for _ in range(2):
        result = subprocess.run(
            command,
            cwd=ROOT,
            env={**os.environ, "PYTHONUTF8": "1"},
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert result.returncode == 0, result.stderr
        assert output_path.read_text(encoding="ascii") == expected
    assert not output_path.with_name(output_path.name + ".tmp").exists()
