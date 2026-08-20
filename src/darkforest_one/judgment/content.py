from __future__ import annotations

import json
from datetime import datetime, timedelta
from hashlib import sha256
from math import isfinite
from typing import Any

import numpy as np
import pandas as pd


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def json_content_sha256(value: Any) -> str:
    return sha256(canonical_json(value).encode("utf-8")).hexdigest()


def text_content_sha256(value: str) -> str:
    return sha256(value.encode("utf-8")).hexdigest()


def frame_content_sha256(
    frame: pd.DataFrame,
    *,
    columns: tuple[str, ...] | list[str] | None = None,
) -> str:
    ordered = list(frame.columns if columns is None else columns)
    if list(frame.columns) != ordered:
        missing = [column for column in ordered if column not in frame.columns]
        extra = [column for column in frame.columns if column not in ordered]
        if missing or extra:
            raise ValueError(f"frame columns do not match: missing={missing}, extra={extra}")
        frame = frame.loc[:, ordered]

    digest = sha256()
    digest.update(canonical_json(ordered).encode("utf-8"))
    digest.update(b"\n")
    for row in frame.itertuples(index=False, name=None):
        encoded = [_encode_scalar(value) for value in row]
        digest.update(canonical_json(encoded).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _encode_scalar(value: Any) -> list[str]:
    if value is None or value is pd.NA:
        raise ValueError("semantic frame hashes forbid missing values")
    if isinstance(value, pd.Timestamp):
        value = value.to_pydatetime()
    if isinstance(value, datetime):
        if value.tzinfo is None or value.utcoffset() != timedelta(0):
            raise ValueError("semantic frame hashes require UTC datetimes")
        return ["datetime", value.isoformat()]
    if isinstance(value, (bool, np.bool_)):
        return ["bool", "true" if bool(value) else "false"]
    if isinstance(value, (int, np.integer)):
        return ["int", str(int(value))]
    if isinstance(value, (float, np.floating)):
        numeric = float(value)
        if not isfinite(numeric):
            raise ValueError("semantic frame hashes forbid non-finite floats")
        return ["float", numeric.hex()]
    if isinstance(value, str):
        return ["string", value]
    raise TypeError(f"unsupported semantic hash value: {type(value).__name__}")
