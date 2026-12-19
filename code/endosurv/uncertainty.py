from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy.stats import norm, t

from .discrimination import Binary, delong, estimable, validate
from .impute import Array, Pooled, Sample, rubin
from .incidence import Curve


@dataclass(frozen=True)
class Statistic:
    estimate: float
    variance: float


def pooled_statistics(draws: Sequence[Statistic]) -> Pooled:
    return rubin([item.estimate for item in draws], [item.variance for item in draws])


def average_statistic(x: Array) -> Statistic:
    if x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("Expected finite independent observations")
    return Statistic(float(np.mean(x)), float(np.var(x, ddof=1) / len(x)))


def delete_one_antolini(times: Array, status: Array, curve: Curve) -> Statistic | None:
    n = len(times)
    if n <= 2:
        return None
    comparisons = np.zeros(n)
    concordant = np.zeros(n)
    for time in np.unique(times[status == 1]):
        earlier = np.flatnonzero((times == time) & (status == 1))
        remaining = np.flatnonzero(times > time)
        if not len(remaining):
            continue
        risk = curve.at(float(time))
        ordered = np.subtract.outer(risk[earlier], risk[remaining])
        score = (ordered > 0) + 0.5 * (ordered == 0)
        concordant[earlier] += score.sum(axis=1)
        concordant[remaining] += score.sum(axis=0)
        comparisons[earlier] += len(remaining)
        comparisons[remaining] += len(earlier)
    total = float(comparisons.sum() / 2)
    wins = float(concordant.sum() / 2)
    if not total or np.any(total - comparisons == 0):
        return None
    deleted = (wins - concordant) / (total - comparisons)
    variance = float((n - 1) * np.mean((deleted - deleted.mean()) ** 2))
    return Statistic(wins / total, variance)


def weighted_risk(binary: Binary, risk: Array, threshold: float) -> dict[str, Statistic]:
    validate(binary, risk)
    outcome = binary.label
    w = binary.weight
    flagged = (risk >= threshold).astype(float)
    ratio = threshold / (1 - threshold)
    gain = flagged * (outcome - (1 - outcome) * ratio)
    benefit = float(np.average(gain, weights=w))
    influence = w * (gain - benefit) / w.mean()
    base = average_statistic(influence)
    return {
        "mean_risk": average_statistic(risk),
        "brier": average_statistic(w * (outcome - risk) ** 2),
        "flagged_fraction": average_statistic(flagged),
        "net_benefit": Statistic(benefit, base.variance),
    }


def pooled_secondary(sample: Sample, curves: list[Curve], threshold: float) -> dict[str, Any]:
    index: list[Statistic] = []
    horizon = Binary.horizon(sample.times, sample.status, 12)
    supported = estimable(horizon) and sample.times.max() >= 12
    metrics: dict[str, list[Statistic]] = {}
    for curve in curves:
        concordance = delete_one_antolini(sample.times, sample.status, curve)
        if concordance is not None:
            index.append(concordance)
        if supported:
            probabilities = np.clip(curve.at(12), 0, 1)
            for name, statistic in weighted_risk(horizon, probabilities, threshold).items():
                metrics.setdefault(name, []).append(statistic)
    if len(index) == len(curves):
        metrics["antolini"] = index
    return {name: asdict(pooled_statistics(items)) for name, items in metrics.items()}


def pooled_significance(value: Pooled, draws: int) -> float:
    if value.variance <= 0:
        return float(value.estimate == 0)
    z = abs(value.estimate) / np.sqrt(value.variance)
    if value.between <= 0:
        return float(2 * norm.sf(z))
    additional = (1 + 1 / draws) * value.between
    df = (draws - 1) * (1 + value.within / additional) ** 2
    return float(2 * t.sf(z, df))


def paired_imputations(
    binary: Binary, curves: list[Curve], reference: list[Curve], target: float, margin: float
) -> dict[str, Any]:
    auc_gain = []
    main_auc = []
    error_gain = []
    for fitted, other in zip(curves, reference, strict=True):
        risk = np.clip(fitted.at(12), 0, 1)
        baseline = np.clip(other.at(12), 0, 1)
        pair = delong(binary, risk, baseline)
        current = delong(binary, risk)
        auc_gain.append(Statistic(pair.value, pair.variance))
        main_auc.append(Statistic(current.value, current.variance))
        improvement = (baseline - binary.label) ** 2 - (risk - binary.label) ** 2
        error_gain.append(average_statistic(binary.weight * improvement))
    pooled = pooled_statistics(auc_gain)
    primary = pooled_statistics(main_auc)
    error = pooled_statistics(error_gain)
    return {
        "auc_difference": asdict(pooled),
        "p": pooled_significance(pooled, len(curves)),
        "brier_reduction": asdict(error),
        "meets_auc_target": primary.estimate >= target,
        "meets_mcid": pooled.estimate >= margin,
        "joint_criterion": primary.estimate >= target and pooled.estimate >= margin,
    }


def transport_differences(internal: dict[str, Any], external: dict[str, Any]) -> dict[str, Any]:
    summaries: dict[str, Any] = {}
    for name in ("endosurv", "clinical_cox", "endoscopy_cox", "deepsurv"):
        if name not in internal or name not in external:
            continue
        base = internal[name]["rubin_auc"]["12"]
        shifted = external[name]["rubin_auc"]["12"]
        if "estimate" not in base or "estimate" not in shifted:
            continue
        change = shifted["estimate"] - base["estimate"]
        slope1 = internal[name]["calibration"]["12"].get("slope")
        slope2 = external[name]["calibration"]["12"].get("slope")
        slope_delta = None if slope1 is None or slope2 is None else slope2 - slope1
        brier_delta = external[name]["brier_12"] - internal[name]["brier_12"]
        summaries[name] = {"auc_change": change, "slope_change": slope_delta, "brier_change": brier_delta}
    return summaries
