import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy.stats import chi2_contingency, fisher_exact

from . import Clock, Status
from .abstraction import CLINICAL, CONTINUOUS, ENDOSCOPY, FEATURES, LEVELS, TREATMENT
from .decisions import ratio
from .discrimination import Censoring
from .impute import Array
from .protocol import Study
from .records import Course, Episode, episodes


@dataclass(frozen=True)
class Support:
    eligible: int
    observed: int
    missing: int
    distinct: int
    minimum: float | None
    maximum: float | None
    missing_rate: float
    supported: bool


def support(values: Array) -> Support:
    finite = values[np.isfinite(values)]
    n = len(finite)
    total = len(values)
    if not total:
        raise ValueError("No eligible subjects")
    lo = float(finite.min()) if n else None
    hi = float(finite.max()) if n else None
    return Support(total, n, total - n, len(np.unique(finite)), lo, hi, (total - n) / total, n > 0)


def missingness_patterns(data: Array, fields: tuple[str, ...]) -> dict[str, Any]:
    if data.ndim != 2 or len(fields) != data.shape[1]:
        raise ValueError("Incorrect missingness matrix")
    missing = np.isnan(data)
    rows = missing.sum(axis=1)
    histogram = np.bincount(rows, minlength=len(fields) + 1)
    joint = missing.astype(np.int64).T.dot(missing.astype(np.int64))
    frequent: list[dict[str, Any]] = []
    for i, j in zip(*np.triu_indices(len(fields), 1), strict=True):
        if not joint[i, j]:
            continue
        shared = int(joint[i, j])
        union = int(joint[i, i] + joint[j, j] - shared)
        frequent.append(
            {"first": fields[i], "second": fields[j], "shared": shared, "jaccard": shared / union}
        )
    frequent.sort(key=lambda item: item["shared"], reverse=True)
    return {
        "missing_per_subject": histogram.tolist(),
        "none_missing": int(histogram[0]),
        "all_missing": int(histogram[-1]),
        "common_pairs": frequent[:10],
    }


def binary_difference(reference: Array, comparison: Array) -> float | None:
    p = float(reference.mean())
    q = float(comparison.mean())
    scale = math.sqrt((p * (1 - p) + q * (1 - q)) / 2)
    if scale == 0:
        return 0.0 if p == q else None
    return (q - p) / scale


def continuous_difference(reference: Array, comparison: Array) -> float | None:
    if min(len(reference), len(comparison)) < 2:
        return None
    pooled = float(np.sqrt((reference.var(ddof=1) + comparison.var(ddof=1)) / 2))
    delta = float(comparison.mean() - reference.mean())
    if not pooled:
        return 0.0 if delta == 0 else None
    return delta / pooled


def field_shift(name: str, before: Array, after: Array) -> dict[str, Any]:
    old = before[np.isfinite(before)]
    new = after[np.isfinite(after)]
    missing_difference = binary_difference(np.isnan(before), np.isnan(after))
    result: dict[str, Any] = {"missingness_smd": missing_difference}
    if not len(old) or not len(new):
        result["status"] = "BLOCKED"
        result["reason"] = "Unobserved field in at least one cohort"
        return result
    if name in CONTINUOUS:
        result["smd"] = continuous_difference(old, new)
        result["outside_training_support"] = float(np.mean((new < old.min()) | (new > old.max())))
    else:
        levels = range(LEVELS.get(name, 2))
        result["smd_by_level"] = {
            str(level): binary_difference(old == level, new == level) for level in levels
        }
        result["unseen_levels"] = [
            level for level in levels if not np.any(old == level) and np.any(new == level)
        ]
    return result


def missing_by_event(values: Array, status: Array) -> dict[str, Any]:
    gaps = np.isnan(values)
    event = status == Status.EVENT
    table = np.array([[int(np.sum(row & col)) for col in (gaps, ~gaps)] for row in (event, ~event)])
    if not table.sum(0).all() or not table.sum(1).all():
        return {"table": table.tolist(), "p": None}
    expected = np.outer(table.sum(axis=1), table.sum(axis=0)) / table.sum()
    if np.min(expected) < 5:
        p = float(fisher_exact(table).pvalue)
        method = "fisher"
    else:
        p = float(chi2_contingency(table, correction=False).pvalue)
        method = "pearson"
    return {"table": table.tolist(), "p": p, "test": method}


def history_support(people: Sequence[Episode]) -> dict[str, Any]:
    total = len(people)
    if total == 0:
        raise ValueError("An endpoint needs at least one eligible patient")
    counts: Counter[str] = Counter()
    times: dict[str, list[int]] = {name: [] for name in TREATMENT[1:]}
    for item in people:
        dates: dict[str, list[int]] = {name: [] for name in times}
        current = item.initial.copy()
        prior = 0
        for change in item.updates:
            if change.day < prior or not 0 < change.day < item.days:
                raise ValueError("Treatment outside the episode")
            prior = change.day
            if current[change.field] != change.value:
                dates[change.field].append(change.day)
                current[change.field] = change.value
        for name, days in dates.items():
            if days:
                counts[name] += len(days)
                times[name].append(days[0])
    result = {}
    for name, recorded in times.items():
        result[name] = {
            "patients_with_change": len(recorded),
            "total_changes": counts[name],
            "fraction_with_change": len(recorded) / total,
            "median_first_change_day": float(np.median(recorded)) if recorded else None,
        }
    return result


def follow_up(people: Sequence[Episode], study: Study) -> list[dict[str, Any]]:
    times = np.asarray([p.days / study.days_per_month for p in people])
    labels = np.asarray([p.status for p in people])
    censor = Censoring.fit(times, labels)
    records = []
    for horizon in study.auc_months:
        before = times <= horizon
        events = int(((labels == 1) & before).sum())
        competing = int(((labels == 2) & before).sum())
        lost = int(((labels == 0) & (times < horizon)).sum())
        known = len(times) - lost
        event_free = known - events - competing
        if event_free < 0:
            raise ArithmeticError("Invalid outcome partition")
        support_prob = float(censor.probability(np.array([horizon]), True)[0])
        records.append(
            {
                "month": horizon,
                "events": events,
                "competing": competing,
                "event_free": event_free,
                "unknown": lost,
                "at_risk_before": int((times >= horizon).sum()),
                "censor_survival_left": support_prob,
                "max_ipcw_left": ratio(1.0, support_prob),
                "known_fraction": known / len(times),
            }
        )
    return records


def review_origin(
    development: Sequence[Episode], assessment: Sequence[Episode], study: Study
) -> dict[str, Any]:
    if not assessment:
        return {"status": "BLOCKED", "reason": "No subjects with positive follow-up at this origin"}
    matrix = np.array([[p.initial[f] for f in FEATURES] for p in assessment], dtype=float)
    outcome = np.array([p.status for p in assessment], dtype=float)
    result: dict[str, Any] = {}
    for j, name in enumerate(FEATURES):
        x = matrix[:, j]
        field = asdict(support(x))
        field["missing_by_event"] = missing_by_event(x, outcome)
        if development:
            ref = np.asarray([p.initial[name] for p in development])
            field["shift"] = field_shift(name, ref, x)
        result[name] = field
    patterns = {}
    for label, names in (("endoscopy", ENDOSCOPY), ("clinical", CLINICAL), ("therapy", TREATMENT)):
        positions = [FEATURES.index(name) for name in names]
        patterns[label] = missingness_patterns(matrix[:, positions], names)
    return {
        "n": len(outcome),
        "fields": result,
        "block_patterns": patterns,
        "treatment_changes": history_support(assessment),
        "horizon_support": follow_up(assessment, study),
        "complete_cases": int(np.isfinite(matrix).all(axis=1).sum()),
    }


def stratification_profile(people: Sequence[Course]) -> dict[str, int]:
    profile = Counter(f"{person.era}/{person.state}" for person in people)
    return dict(sorted(profile.items()))


def design_review(development: Sequence[Course], holdout: Sequence[Course], study: Study) -> dict[str, Any]:
    development_ids = {p.key for p in development}
    holdout_ids = {p.key for p in holdout}
    if (
        development_ids & holdout_ids
        or len(development_ids) != len(development)
        or len(holdout_ids) != len(holdout)
    ):
        raise ValueError("Repeated key across design partitions")
    internal = [p for p in holdout if p.layer == "public"]
    grouped: dict[str, list[Course]] = {"development": list(development), "internal": internal}
    for patient in holdout:
        if patient.layer != "public":
            grouped.setdefault(patient.layer + "_" + patient.centre, []).append(patient)
    result: dict[str, Any] = {
        "development_strata": stratification_profile(development),
        "internal_strata": stratification_profile(internal),
    }
    for clock in Clock:
        training = episodes(development, clock)
        by_group = {}
        for label, subjects in grouped.items():
            reference = [] if label == "development" else training
            by_group[label] = review_origin(reference, episodes(subjects, clock), study)
        result[clock.value] = by_group
    return result
