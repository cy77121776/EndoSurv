import math
from collections.abc import Sequence
from dataclasses import asdict, replace
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.stats import chi2, rankdata

from . import Clock
from .abstraction import ENDOSCOPY, HP, LABS, SMOKING, STAGES
from .benchmarks import Comparator, Design
from .discrimination import Binary, Censoring, delong, estimable
from .fit import Fitted, Solver
from .hazards import History, RiskSet
from .impute import Array, Sample
from .incidence import Curve
from .protocol import Study
from .records import Course, Episode
from .shapes import Variant


def fine_gray(train: Sample, test: Sample, study: Study) -> Curve:
    data = Design.build(train, test, Comparator.DEEPSURV.fields())
    times = train.times
    status = train.status
    grid, count = np.unique(times[status == 1], return_counts=True)
    if not len(grid):
        raise ValueError("No subdistribution events")
    censor = Censoring.fit(times, status)
    prior = (times[None, :] < grid[:, None]) & (status[None, :] == 2)
    current = censor.probability(grid, True)
    origin = censor.probability(times, True)
    weight = (times[None, :] >= grid[:, None]).astype(float)
    fraction = current[:, None] / np.maximum(origin[None, :], 1e-14)
    weight[prior] = fraction[prior]
    design = torch.from_numpy(data.train)
    risk = torch.from_numpy(weight)
    failures = torch.from_numpy(status == 1)
    counts = torch.as_tensor(count, dtype=torch.double)
    beta = torch.nn.Parameter(torch.zeros(design.shape[1], dtype=torch.double))
    optimizer = torch.optim.Adam([beta], lr=study.comparator_rate)
    for _ in range(study.comparator_epochs):
        optimizer.zero_grad(set_to_none=True)
        eta = design @ beta
        denominator = risk @ eta.exp()
        loss = (counts @ denominator.log() - eta[failures].sum()) / counts.sum()
        torch.autograd.backward(loss)
        optimizer.step()
    with torch.no_grad():
        jumps = counts / (risk @ (design @ beta).exp())
        relative = (torch.from_numpy(data.test) @ beta).exp()
        target = -torch.expm1(-relative[:, None] * jumps.cumsum(0))
        event = target.numpy()
    return Curve(grid, event, np.zeros_like(event), 1 - event)


def schoenfeld(fitted: Fitted, sample: Sample, study: Study) -> dict[str, Any]:
    model = fitted.model
    history = History.build(model.basis, sample, study)
    x = history.values
    with torch.no_grad():
        score = model.scores(x).numpy()
        features = model.contributions(x).numpy()
    start = history.start.numpy()
    stop = history.stop.numpy()
    event = history.status.numpy() == 1
    errors = []
    when = []
    for time in np.unique(stop[event]):
        at_risk = (start < time) & (time <= stop)
        failure = event & (stop == time)
        weight = np.exp(score[at_risk] - np.max(score[at_risk]))
        expected = np.average(features[at_risk], axis=0, weights=weight)
        errors.extend(features[failure] - expected)
        when.extend([time] * int(failure.sum()))
    residuals = np.asarray(errors)
    transformed = rankdata(when)
    centered = transformed - transformed.mean()
    results: dict[str, Any] = {}
    if len(errors) < 3 or np.ptp(transformed) == 0:
        return {"status": "BLOCKED", "reason": "Insufficient failure times"}
    for j, label in enumerate(model.basis.labels()):
        values = residuals[:, j]
        variance = float(np.var(values, ddof=1))
        if variance < 1e-14:
            results[label] = None
            continue
        statistic = float(np.dot(centered, values) ** 2 / (np.dot(centered, centered) * variance))
        results[label] = {"chi2": statistic, "p": float(chi2.sf(statistic, 1))}
    return results


def interaction_gain(full: Fitted, sample: Sample, study: Study) -> float:
    reduced = Solver(sample, study, full.penalty, Variant.NO_INTERACTION).finish()

    def value(fitted: Fitted) -> float:
        data = History.build(fitted.model.basis, sample, study)
        risk = RiskSet.build(data.start, data.stop, data.status)
        with torch.no_grad():
            return float(risk.negative_log_likelihood(fitted.model.scores(data.values), normalize=False))

    return 2 * (value(reduced) - value(full))


def joint_interaction(gains: dict[Clock, list[float]]) -> dict[str, Any]:
    if set(gains) != set(Clock) or not all(gains.values()):
        raise ValueError("Both endpoint likelihoods are required")
    statistic = float(sum(np.mean(v) for v in gains.values()))
    return {
        "twice_log_likelihood_difference": statistic,
        "df": 2,
        "p_reference": float(chi2.sf(max(0.0, statistic), 2)),
        "non_nested_fit_warning": statistic < 0,
    }


def stress_conditions() -> dict[str, tuple[tuple[str, ...], float]]:
    groups = {"endoscopy": ENDOSCOPY, "laboratory": LABS, "both": ENDOSCOPY + LABS}
    return {
        f"{label}_{percent}": (fields, percent / 100)
        for label, fields in groups.items()
        for percent in ((40, 60) if label == "both" else (30, 60))
    }


def mask_fields(
    patients: Sequence[Episode], fields: tuple[str, ...], fraction: float, seed: int
) -> list[Episode]:
    if not 0 < fraction < 1:
        raise ValueError("Invalid stress proportion")
    candidates = [
        (i, name) for i, p in enumerate(patients) for name in fields if np.isfinite(p.initial[name])
    ]
    rng = np.random.default_rng(seed)
    selected = rng.choice(len(candidates), size=round(fraction * len(candidates)), replace=False)
    copies = [p.initial.copy() for p in patients]
    for index in selected:
        row, name = candidates[index]
        copies[row][name] = math.nan
    return [replace(p, initial=values) for p, values in zip(patients, copies, strict=True)]


def sensitivity_cohorts(people: Sequence[Course]) -> dict[str, list[Course]]:
    return {
        "exclude_prehealing_death": [p for p in people if not (p.death == p.end and p.healing is None)],
        "exclude_early_recurrence": [
            p
            for p in people
            if p.recurrence is None or (p.healing is not None and p.recurrence - p.healing > 60)
        ],
    }


def strata(sample: Sample) -> dict[str, dict[str, NDArray[np.bool_]]]:
    age = sample.column("age")
    size = sample.column("diameter")
    result: dict[str, dict[str, NDArray[np.bool_]]] = {
        "age": {"18-44": age < 45, "45-64": (age >= 45) & (age < 65), "65+": age >= 65},
        "diameter": {"under_10": size < 10, "at_least_10": size >= 10},
        "era": {
            era: np.array([p.course.era == era for p in sample.patients])
            for era in ("2008-2016", "2017-2022")
        },
    }
    labels = {
        "female": ("male", "female"),
        "hp": HP,
        "nsaid": ("unexposed", "exposed"),
        "smoking": SMOKING,
        "stage": STAGES,
        "deformity": ("none", "mild", "severe"),
    }
    for name, levels in labels.items():
        values = sample.column(name)
        result[name] = {label: values == i for i, label in enumerate(levels)}
    return result


def subgroup_results(sample: Sample, risk: Array, reference: Array | None) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for field, groups in strata(sample).items():
        output: dict[str, Any] = {}
        effects = []
        precision = []
        for label, mask in groups.items():
            count = int(mask.sum())
            row: dict[str, Any] = {"n": count}
            output[label] = row
            if not count:
                continue
            binary = Binary.horizon(sample.times[mask], sample.status[mask], 12)
            if not estimable(binary) or sample.times[mask].max() < 12:
                row["status"] = "BLOCKED"
                continue
            effect = delong(binary, risk[mask])
            row["auc"] = asdict(effect)
            if reference is not None:
                comparison = delong(binary, risk[mask], reference[mask])
                row["difference"] = asdict(comparison)
                if comparison.variance > 0:
                    effects.append(comparison.value)
                    precision.append(1 / comparison.variance)
        if len(effects) > 1:
            centre = np.average(effects, weights=precision)
            statistic = float(np.dot(precision, (np.asarray(effects) - centre) ** 2))
            output["heterogeneity_p"] = float(chi2.sf(statistic, len(effects) - 1))
        results[field] = output
    return results
