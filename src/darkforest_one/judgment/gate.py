from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


def economic_gate_from_metrics(
    folds: Sequence[Mapping[str, Any]],
    overall: Mapping[str, Any],
) -> dict[str, Any]:
    fold_results: list[dict[str, Any]] = []
    for fold in folds:
        accepted = cohort(fold, "accepted")
        all_candidates = cohort(fold, "all_candidates")
        controls = cohort(fold, "accepted_matched_controls")
        accepted_mean = mean_net(accepted)
        all_mean = mean_net(all_candidates)
        control_mean = mean_net(controls)
        passed = (
            int(accepted["count"]) > 0
            and accepted_mean is not None
            and all_mean is not None
            and control_mean is not None
            and accepted_mean > 0.0
            and accepted_mean > all_mean
            and accepted_mean > control_mean
        )
        fold_results.append(
            {
                "fold_id": int(fold["fold_id"]),
                "passed": passed,
                "accepted_net_return_mean": accepted_mean,
                "all_candidates_net_return_mean": all_mean,
                "accepted_matched_controls_net_return_mean": control_mean,
            }
        )

    overall_accepted = cohort(overall, "accepted")
    overall_all = cohort(overall, "all_candidates")
    overall_controls = cohort(overall, "accepted_matched_controls")
    accepted_mean = mean_net(overall_accepted)
    all_mean = mean_net(overall_all)
    control_mean = mean_net(overall_controls)
    overall_positive = accepted_mean is not None and accepted_mean > 0.0
    overall_improved = (
        accepted_mean is not None
        and all_mean is not None
        and control_mean is not None
        and accepted_mean > all_mean
        and accepted_mean > control_mean
    )
    stable = all(bool(fold["passed"]) for fold in fold_results)
    passed = stable and overall_positive and overall_improved
    reasons: list[str] = []
    if not stable:
        reasons.append("accepted candidates do not improve positively in every time fold")
    if not overall_positive:
        reasons.append("accepted candidates are not positive after costs overall")
    if not overall_improved:
        reasons.append(
            "accepted candidates do not beat both all candidates and their paired controls "
            "overall"
        )
    return {
        "passed": passed,
        "rule": (
            "accepted mean net return must be positive and exceed all candidates and "
            "their matched controls in every fold and overall"
        ),
        "passing_fold_count": sum(bool(fold["passed"]) for fold in fold_results),
        "fold_count": len(fold_results),
        "overall_positive_after_costs": overall_positive,
        "overall_improved": overall_improved,
        "folds": fold_results,
        "reasons": reasons,
    }


def cohort(metrics: Mapping[str, Any], name: str) -> dict[str, Any]:
    value = metrics.get(name)
    if not isinstance(value, dict):
        raise ValueError(f"missing economic cohort metrics: {name}")
    return value


def mean_net(metrics: Mapping[str, Any]) -> float | None:
    value = metrics.get("net_return_mean")
    if value is None:
        return None
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError("net_return_mean must be numeric or null")
    return float(value)
