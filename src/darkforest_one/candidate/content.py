from __future__ import annotations

from collections.abc import Sequence
from hashlib import sha256
from typing import Any, cast

import pandas as pd

from darkforest_one.candidate.schema import (
    CANDIDATE_INTRINSIC_COLUMNS,
    FLOAT_COLUMNS,
    SAMPLE_COLUMNS,
    TIME_COLUMNS,
    as_datetime,
)
from darkforest_one.candidate.validation import validate_candidate_frame


def _frame_content_sha256(frame: pd.DataFrame, columns: Sequence[str]) -> str:
    digest = sha256()
    records = cast(list[dict[str, Any]], frame.to_dict(orient="records"))
    for row in records:
        encoded: list[str] = []
        for column in columns:
            value = row[column]
            if column in TIME_COLUMNS:
                encoded.append(as_datetime(value).isoformat())
            elif column in FLOAT_COLUMNS:
                encoded.append(float(value).hex())
            else:
                encoded.append(str(value))
        digest.update("\t".join(encoded).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def candidate_content_sha256(frame: pd.DataFrame) -> str:
    validate_candidate_frame(frame)
    return _frame_content_sha256(frame, SAMPLE_COLUMNS)


def candidate_rows_content_sha256(frame: pd.DataFrame) -> str:
    validate_candidate_frame(frame)
    candidates = frame.loc[frame["sample_kind"] == "candidate"]
    return _frame_content_sha256(candidates, CANDIDATE_INTRINSIC_COLUMNS)


def control_rows_content_sha256(frame: pd.DataFrame) -> str:
    validate_candidate_frame(frame)
    controls = frame.loc[frame["sample_kind"] == "control"]
    return _frame_content_sha256(controls, SAMPLE_COLUMNS)
