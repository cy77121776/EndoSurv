from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

from .impute import Array, Indices
from .incidence import Curve


@dataclass(frozen=True)
class Censoring:
    times: Array
    survival: Array

    @classmethod
    def fit(cls, times: Array, status: Array) -> "Censoring":
        censored = times[status == 0]
        grid, count = np.unique(censored, return_counts=True)
        at_risk = len(times) - np.searchsorted(np.sort(times), grid, side="left")
        return cls(grid, np.cumprod(1 - count / at_risk, dtype=np.float64))

    def probability(self, when: Array, left: bool) -> Array:
        pos = np.searchsorted(self.times, when, side="left" if left else "right")
        return np.concatenate(([1.0], self.survival))[pos]


@dataclass(frozen=True)
class Binary:
    label: Array
    weight: Array

    @classmethod
    def horizon(cls, times: Array, status: Array, horizon: float) -> "Binary":
        if horizon <= 0 or times.shape != status.shape or np.any(times <= 0):
            raise ValueError("Invalid follow-up")
        if not np.isin(status, [0, 1, 2]).all():
            raise ValueError("Unknown event status")
        censor = Censoring.fit(times, status)
        observed = (times <= horizon) & (status != 0)
        later = times > horizon
        probability = censor.probability(times, left=True)
        tail = censor.probability(np.array([horizon]), left=False)[0]
        probability[later] = tail
        known = observed | later | (times == horizon)
        weights = np.zeros(len(times))
        if np.any(probability[known] <= 0):
            raise ValueError("Censoring positivity violation")
        weights[known] = 1 / probability[known]
        return cls((observed & (status == 1)).astype(float), weights)

    def groups(self) -> tuple[Array, Array]:
        cases = (self.weight > 0) & (self.label == 1)
        controls = (self.weight > 0) & (self.label == 0)
        if not cases.any() or not controls.any():
            raise ValueError("Both cases and controls required")
        return cases, controls

    def brier(self, risk: Array) -> float:
        validate(self, risk)
        return float(np.mean(self.weight * (self.label - risk) ** 2))

    def subset(self, indices: Indices) -> "Binary":
        return Binary(self.label[indices], self.weight[indices])


def validate(binary: Binary, risk: Array) -> None:
    if risk.shape != binary.label.shape or risk.shape != binary.weight.shape or risk.ndim != 1:
        raise ValueError("Misaligned binary data")
    if not np.isfinite(risk).all() or np.any((risk < 0) | (risk > 1)):
        raise ValueError("Risk outside probability scale")
    if np.any(binary.weight < 0) or not np.isfinite(binary.weight).all() or binary.weight.sum() <= 0:
        raise ValueError("Invalid weights")
    if not np.isin(binary.label, [0, 1]).all():
        raise ValueError("Invalid labels")


def placements(x: Array, y: Array, w: Array) -> Array:
    order = np.argsort(y)
    sorted_y = y[order]
    prefix = np.r_[0.0, np.cumsum(w[order])] / w.sum()
    below = np.searchsorted(sorted_y, x, side="left")
    above = np.searchsorted(sorted_y, x, side="right")
    return np.asarray((prefix[below] + prefix[above]) / 2)


def auc(binary: Binary, risk: Array) -> float:
    validate(binary, risk)
    yes, no = binary.groups()
    values = placements(risk[yes], risk[no], binary.weight[no])
    return float(np.average(values, weights=binary.weight[yes]))


def antolini(times: Array, status: Array, curve: Curve) -> float | None:
    if len(curve.event) != len(times):
        raise ValueError("Missing individual curves")
    wins = 0.0
    pairs = 0
    for t in np.unique(times[status == 1]):
        cases = (times == t) & (status == 1)
        other = times > t
        risk = curve.at(float(t))
        delta = risk[cases, None] - risk[None, other]
        wins += float((delta > 0).sum() + 0.5 * (delta == 0).sum())
        pairs += delta.size
    return wins / pairs if pairs else None


@dataclass(frozen=True)
class Estimate:
    value: float
    variance: float
    low: float
    high: float
    p: float | None = None


def interval(value: float, variance: float, test: bool = False) -> Estimate:
    se = float(np.sqrt(max(variance, 0)))
    half = float(norm.ppf(0.975) * se)
    p = None
    if test:
        p = float(2 * norm.sf(abs(value) / se)) if se else float(value == 0)
    return Estimate(value, variance, value - half, value + half, p)


def mean_variance(values: Array, weights: Array) -> float:
    w = weights / weights.sum()
    denominator = float(1 - w @ w)
    if denominator <= 0:
        raise ValueError("At least two independent observations required")
    centered = values - float(w @ values)
    return float((w * centered) @ (w * centered) / denominator)


def delong(binary: Binary, risk: Array, reference: Array | None = None) -> Estimate:
    validate(binary, risk)
    yes, no = binary.groups()
    wp = binary.weight[yes]
    wn = binary.weight[no]

    def influence(scores: Array) -> tuple[Array, Array]:
        a = placements(scores[yes], scores[no], wn)
        b = placements(-scores[no], -scores[yes], wp)
        return a, b

    cases, controls = influence(risk)
    if reference is not None:
        validate(binary, reference)
        cases_ref, controls_ref = influence(reference)
        cases = cases - cases_ref
        controls = controls - controls_ref
    value = float(np.average(cases, weights=wp))
    variance = mean_variance(cases, wp) + mean_variance(controls, wn)
    return interval(value, variance, reference is not None)


def estimable(binary: Binary, minimum: int = 2) -> bool:
    active = binary.weight > 0
    counts = np.bincount(binary.label[active].astype(int), minlength=2)
    return bool(counts.min() >= minimum)


def resample(
    n: int, statistic: Callable[[Indices], float | None], repeats: int, seed: int
) -> dict[str, float | int]:
    rng = np.random.default_rng(seed)
    effects = []
    for _ in range(repeats):
        indices = rng.integers(n, size=n)
        value = statistic(indices)
        if value is not None and np.isfinite(value):
            effects.append(value)
    if len(effects) < 2:
        raise ValueError("Too few usable resamples")
    low, high = np.quantile(effects, [0.025, 0.975])
    return {
        "lower": float(low),
        "upper": float(high),
        "variance": float(np.var(effects, ddof=1)),
        "valid": len(effects),
    }
