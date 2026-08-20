from __future__ import annotations

from datetime import datetime, timedelta
from math import isclose, isfinite
from typing import Any

COHORT_KEYS = {
    "count",
    "gross_return_sum",
    "gross_return_mean",
    "fee_return_sum",
    "fee_return_mean",
    "slippage_return_sum",
    "slippage_return_mean",
    "net_return_sum",
    "net_return_mean",
    "win_rate",
}


def validate_cohort(cohort: dict[str, Any], *, name: str) -> None:
    exact_keys(cohort, COHORT_KEYS, f"judgment cohort {name}")
    count = integer(cohort, "count")
    for prefix in ("gross_return", "fee_return", "slippage_return", "net_return"):
        total = number(cohort, f"{prefix}_sum")
        mean = cohort[f"{prefix}_mean"]
        if count == 0:
            if total != 0.0 or mean is not None:
                raise ValueError("empty judgment cohorts must use zero sums and null means")
        elif not isinstance(mean, (int, float)) or isinstance(mean, bool) or not isfinite(mean):
            raise ValueError("non-empty judgment cohort means must be finite")
        elif not isclose(total / count, float(mean), rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError("judgment cohort sums and means do not reconcile")
        if prefix in {"fee_return", "slippage_return"} and total < 0.0:
            raise ValueError("judgment cohort costs cannot be negative")
    win_rate = cohort["win_rate"]
    if count == 0 and win_rate is not None:
        raise ValueError("empty judgment cohort win_rate must be null")
    if count > 0 and (
        not isinstance(win_rate, (int, float))
        or isinstance(win_rate, bool)
        or not isfinite(win_rate)
        or not 0.0 <= win_rate <= 1.0
    ):
        raise ValueError("judgment cohort win_rate must be within [0, 1]")


def exact_keys(value: dict[str, Any], expected: set[str], name: str) -> None:
    if set(value) != expected:
        raise ValueError(f"{name} keys do not match the frozen schema")


def mapping(value: dict[str, Any], key: str) -> dict[str, Any]:
    result = value.get(key)
    if not isinstance(result, dict):
        raise ValueError(f"judgment metrics {key} must be an object")
    return result


def integer(value: dict[str, Any], key: str, *, minimum: int = 0) -> int:
    result = value.get(key)
    if not isinstance(result, int) or isinstance(result, bool) or result < minimum:
        raise ValueError(f"judgment metrics {key} must be an integer >= {minimum}")
    return result


def number(
    value: dict[str, Any], key: str, *, minimum: float | None = None
) -> float:
    result = value.get(key)
    if not isinstance(result, (int, float)) or isinstance(result, bool) or not isfinite(result):
        raise ValueError(f"judgment metrics {key} must be finite")
    converted = float(result)
    if minimum is not None and converted < minimum:
        raise ValueError(f"judgment metrics {key} is below its minimum")
    return converted


def utc(name: str, value: Any) -> datetime:
    if not isinstance(value, str):
        raise ValueError(f"judgment metrics {name} must be an ISO timestamp")
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None or parsed.utcoffset() != timedelta(0):
        raise ValueError(f"judgment metrics {name} must be timezone-aware UTC")
    return parsed


def sha256_digest(value: str) -> bool:
    return len(value) == 64 and all(character in "0123456789abcdef" for character in value)
