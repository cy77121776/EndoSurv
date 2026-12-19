from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
from scipy.stats import kendalltau

from . import Clock
from .discrimination import Binary, delong, estimable
from .fit import Fitted, Solver
from .hazards import Inputs
from .impute import Array, Sample
from .incidence import observed
from .protocol import Study
from .shapes import Variant


def fidelity(reference: Array, reconstructed: Array) -> dict[str, float | None]:
    if reference.shape != reconstructed.shape or not reference.size:
        raise ValueError("Misaligned reconstruction")
    residual = reference - reconstructed
    squared = float(np.square(residual).sum())
    total = float(np.square(reference - reference.mean()).sum())
    return {
        "r2": 1 - squared / total if total > 0 else None,
        "mae": float(np.mean(np.abs(residual))),
        "max_error": float(np.max(np.abs(residual))),
    }


def contributions(fit: Fitted, data: Sample) -> Array:
    x = Inputs.origin(fit.model.basis, data)
    with torch.no_grad():
        return np.asarray(fit.model.contributions(x).numpy())


def local_summary(matrix: Array, labels: list[str]) -> dict[str, Any]:
    if matrix.shape[1] != len(labels):
        raise ValueError("Unlabelled feature contributions")
    order = np.argsort(-np.abs(matrix), axis=1, kind="stable")
    top = order[:, :3]
    result = {}
    for j, name in enumerate(labels):
        retained = np.any(top == j, axis=1) & (matrix[:, j] != 0)
        effects = matrix[:, j]
        q = np.quantile(effects, [0.1, 0.5, 0.9])
        result[name] = {
            "mean": float(effects.mean()),
            "mean_absolute": float(np.mean(np.abs(effects))),
            "positive_fraction": float(np.mean(effects > 0)),
            "top_three_fraction": float(retained.mean()),
            "p10": float(q[0]),
            "median": float(q[1]),
            "p90": float(q[2]),
        }
    return result


def explanation(fit: Fitted, data: Sample) -> dict[str, Any]:
    model = fit.model
    pieces = contributions(fit, data)
    x = Inputs.origin(model.basis, data)
    with torch.no_grad():
        original = model.scores(x).numpy()
    assembled = pieces.sum(1) + float(model.offset)
    main = fit.assess(data).at(12)
    reconstructed = fit.assess(data, reconstruct=True).at(12)
    magnitude = np.abs(pieces).sum(0)
    leading = np.argsort(-magnitude)[:5]
    share = float(magnitude[leading].sum() / magnitude.sum()) if magnitude.sum() else None
    names = model.basis.labels()
    return {
        "log_hazard": fidelity(original, assembled),
        "absolute_risk": fidelity(main, reconstructed),
        "top_five": [names[i] for i in leading],
        "top_five_share": share,
        "terms": local_summary(pieces, names),
    }


def contrasts(fit: Fitted, sample: Sample) -> dict[str, float]:
    pairs = {
        "stage": (0.0, 3.0),
        "deformity": (0.0, 2.0),
        "metaplasia": (0.0, 2.0),
        "hp": (0.0, 1.0),
        "nsaid": (0.0, 1.0),
        "smoking": (0.0, 2.0),
        "prior_ulcer": (0.0, 1.0),
        "multiple": (0.0, 1.0),
    }
    result = {}
    for shape, w in zip(fit.model.basis.shapes, fit.model.weights, strict=True):
        x = sample.column(shape.name)
        if shape.name == "diameter":
            a = x
            b = x + 5.0
        elif shape.name == "albumin":
            if not (np.any(x < 35) and np.any(x >= 35)):
                continue
            a = x[x >= 35]
            b = x[x < 35]
        elif shape.name in pairs:
            lo, hi = pairs[shape.name]
            a, b = np.array([lo]), np.array([hi])
        else:
            continue
        delta = shape.matrix(b).mean(0) - shape.matrix(a).mean(0)
        result[shape.name] = float(np.dot(delta, w.detach().numpy()))
    coefficients = (fit.model.beta.detach() * fit.model.orient).numpy()
    for index, name in enumerate(fit.model.basis.treatments):
        result[name] = float(coefficients[0, index]) * (0.8 if name == "pdc" else 1.0)
    return result


def bootstrap_stability(
    fits: Sequence[Fitted], training: Sequence[Sample], testing: Sequence[Sample], study: Study
) -> dict[str, Any]:
    if not (len(fits) == len(training) == len(testing) > 0):
        raise ValueError("Unavailable imputation-specific cohorts")
    reference = np.mean(
        [np.abs(contributions(fit, data)).mean(0) for fit, data in zip(fits, testing, strict=True)], axis=0
    )
    estimates = [contrasts(f, d) for f, d in zip(fits, testing, strict=True)]
    common = set.intersection(*(set(v) for v in estimates))
    target = {name: float(np.mean([v[name] for v in estimates])) for name in sorted(common)}
    rng = np.random.default_rng(study.seed)
    correlations = []
    effects: dict[str, list[float]] = {name: [] for name in target}
    for iteration in range(study.stability_refits):
        j = iteration % len(fits)
        train = training[j]
        n = len(train.times)
        sampled = train.subset([int(index) for index in rng.integers(0, n, size=n)])
        if not np.any(sampled.status == 1):
            continue
        boot = Solver(sampled, study, fits[j].penalty, Variant.FULL).finish()
        ranks = np.abs(contributions(boot, testing[j])).mean(0)
        if np.ptp(reference) > 0 and np.ptp(ranks) > 0:
            correlations.append(float(kendalltau(reference, ranks).statistic))
        current = contrasts(boot, testing[j])
        for label in target:
            effects[label].append(current[label])
    if not correlations:
        raise ValueError("No evaluable rank correlations")
    terms = {}
    for name, distribution in effects.items():
        low, high = np.quantile(distribution, [0.025, 0.975])
        same = np.sign(distribution) == np.sign(target[name])
        terms[name] = {
            "log_hr": target[name],
            "low": float(low),
            "high": float(high),
            "same_sign": float(np.mean(same)),
        }
    return {
        "rank_tau": float(np.mean(correlations)),
        "valid_correlations": len(correlations),
        "successful_refits": len(next(iter(effects.values()))),
        "contrasts": terms,
    }


@dataclass(frozen=True)
class PointsTerm:
    field: str
    cuts: Array
    points: Array

    def assign(self, sample: Sample) -> Array:
        index = np.searchsorted(self.cuts, sample.column(self.field), side="right")
        return self.points[index]


def rounded_terms(fit: Fitted) -> list[PointsTerm]:
    if fit.model.basis.variant != Variant.FULL:
        raise ValueError("Full recurrence model required for points")
    grids = {
        "stage": [0, 1, 2, 3],
        "deformity": [0, 1, 2],
        "metaplasia": [0, 1, 2],
        "multiple": [0, 1],
        "diameter": [2.5, 7.5, 12.5, 17.5, 22.5],
    }
    tables: dict[str, tuple[Array, Array]] = {}
    for shape, weight in zip(fit.model.basis.shapes, fit.model.weights, strict=True):
        if shape.name not in grids:
            continue
        grid = np.asarray(grids[shape.name], dtype=float)
        cuts = (grid[1:] + grid[:-1]) / 2
        scores = np.dot(shape.matrix(grid), weight.detach().numpy())
        tables[shape.name] = (cuts, scores - scores.min())
    for field in ("pdc", "eradication"):
        index = fit.model.basis.treatments.index(field)
        value = float(fit.model.beta[0, index].detach() * fit.model.orient[index])
        cut = 0.8 if field == "pdc" else 0.5
        shift = np.asarray([0.0, value])
        tables[field] = (np.asarray([cut]), shift - shift.min())
    maxima = np.array([float(score.max()) for _, score in tables.values()])
    if maxima.sum() <= 0:
        raise ValueError("No variation in monotone effects")
    quotas = 142 * maxima / maxima.sum()
    assigned = np.floor(quotas)
    remaining = 142 - int(assigned.sum())
    assigned[np.argsort(assigned - quotas)[:remaining]] += 1
    result = []
    for j, (name, (boundaries, score)) in enumerate(tables.items()):
        scale = assigned[j] / maxima[j] if maxima[j] > 0 else 0
        result.append(PointsTerm(name, boundaries, np.rint(score * scale)))
    return result


def score_strata(sample: Sample, points: Array) -> dict[str, Any]:
    if any(p.clock != Clock.RECURRENCE for p in sample.patients):
        raise ValueError("Strata require a post-healing risk set")
    if len(points) != len(sample.times) or not np.isin(points, np.arange(143)).all():
        raise ValueError("Invalid points")
    binary = Binary.horizon(sample.times, sample.status, 12)
    result: dict[str, Any] = {}
    for left, right in ((0, 25), (25, 45), (45, 65), (65, 143)):
        group = (points >= left) & (points < right)
        if group.any():
            incidence = observed(sample.times[group], sample.status[group])
            result[f"{left}-{right-1}"] = {
                "n": int(group.sum()),
                "events": int(binary.label[group].sum()),
                "observed_aj": float(incidence.at(12)[0]),
                "crude": float(binary.label[group].mean()),
            }
    if estimable(binary):
        result["auc"] = asdict(delong(binary, points / 142))
    return result


def points_analysis(fits: Sequence[Fitted], samples: Sequence[Sample]) -> dict[str, Any]:
    totals = []
    for fit, data in zip(fits, samples, strict=True):
        terms = rounded_terms(fit)
        totals.append(np.stack([term.assign(data) for term in terms]).sum(0))
    points = np.rint(np.mean(totals, axis=0))
    return score_strata(samples[0], points)
