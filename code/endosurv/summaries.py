from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from . import Clock
from .abstraction import CONTINUOUS, FEATURES, LEVELS
from .decisions import ratio
from .impute import Array
from .incidence import observed
from .protocol import Study
from .records import Course, episodes, flag, rows


def quartiles(values: Sequence[float]) -> dict[str, float] | None:
    valid = [v for v in values if np.isfinite(v)]
    if not valid:
        return None
    low, median, high = np.quantile(valid, [0.25, 0.5, 0.75])
    return {"q1": float(low), "median": float(median), "q3": float(high)}


def distribution(values: Array, name: str) -> dict[str, Any]:
    observed_values = values[np.isfinite(values)]
    n = len(observed_values)
    result: dict[str, Any] = {"missing": len(values) - n, "observed": n}
    if name in CONTINUOUS:
        result["quartiles"] = quartiles(observed_values.tolist())
        if name == "age":
            result["bands"] = np.histogram(observed_values, [18, 45, 65, np.inf])[0].tolist()
        if name == "diameter":
            result["at_least_10"] = int((observed_values >= 10).sum())
    else:
        count = np.bincount(observed_values.astype(int), minlength=LEVELS.get(name, 2))
        result["counts"] = count.tolist()
        result["proportions"] = (count / n).tolist() if n else None
    return result


def describe(people: Sequence[Course], study: Study) -> dict[str, Any]:
    if not people:
        raise ValueError("Empty cohort summary")
    baseline = episodes(people, Clock.HEALING)
    profiles = {}
    for name in FEATURES:
        values = np.asarray([p.initial[name] for p in baseline])
        profiles[name] = distribution(values, name)
    positive = [p for p in baseline if p.initial["hp"] == 1]
    treated = sum(
        p.initial["eradication"] == 1
        or any(
            item.field == "eradication" and item.value == 1
            for item in p.course.changes
            if item.day <= p.course.end
        )
        for p in positive
    )
    healed = sum(p.healing is not None for p in people)
    recurrence = sum(p.recurrence is not None for p in people)
    outcomes = {}
    for clock in Clock:
        follow = episodes(people, clock)
        duration = [item.days / study.days_per_month for item in follow if item.status == 1]
        outcomes[clock.value] = {
            "n": len(follow),
            "events": len(duration),
            "time_months": quartiles(duration),
            "deaths": sum(p.status == 2 for p in follow),
            "censored": sum(p.status == 0 for p in follow),
        }
    return {
        "n": len(people),
        "healed": healed,
        "healing_proportion": healed / len(people),
        "recurrences": recurrence,
        "recurrence_proportion": ratio(recurrence, healed),
        "predictors": profiles,
        "eradication_among_positive": ratio(treated, len(positive)),
        "months_observed": quartiles([p.end / study.days_per_month for p in people]),
        "endpoints": outcomes,
    }


def diameter_curves(people: Sequence[Course], study: Study) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for clock in Clock:
        cohort = episodes(people, clock)
        info = {}
        for label, large in (("under_10", False), ("at_least_10", True)):
            group = [
                p
                for p in cohort
                if np.isfinite(p.initial["diameter"]) and (p.initial["diameter"] >= 10) == large
            ]
            if not group:
                continue
            times = np.asarray([p.days / study.days_per_month for p in group])
            status = np.asarray([p.status for p in group])
            curve = observed(times, status)
            info[label] = {
                "n": len(times),
                "time": curve.times.tolist(),
                "incidence": curve.event[0].tolist(),
            }
        result[clock.value] = info
    return result


def operation(path: Path, prospective: Sequence[Course]) -> dict[str, Any]:
    expected = {p.key: p.centre for p in prospective}
    seen = set()
    records = []
    for row in rows(path, ("key", "complete", "seconds", "visible")):
        key = row["key"]
        if key in seen or key not in expected:
            raise ValueError("Unmatched operational entry")
        seen.add(key)
        complete = flag(row["complete"])
        visible = flag(row["visible"])
        seconds = float(row["seconds"]) if row["seconds"] else None
        if complete != (seconds is not None) or (
            seconds is not None and (seconds < 0 or not np.isfinite(seconds))
        ):
            raise ValueError("Invalid output timing")
        records.append((expected[key], seconds, visible))
    if seen != set(expected):
        raise ValueError("Operations file must include unsuccessful cases")
    results = {}
    for site in ["pooled", *sorted(set(expected.values()))]:
        local = [item for item in records if site == "pooled" or item[0] == site]
        times = [s for _, s, _ in local if s is not None]
        timely = sum(s <= 300 for s in times)
        results[site] = {
            "n": len(local),
            "complete": len(times),
            "completeness": ratio(len(times), len(local)),
            "within_five_minutes": timely,
            "timely_rate": ratio(timely, len(local)),
            "latency_seconds": quartiles(times),
            "visible": sum(visible for _, _, visible in local),
        }
    return results
