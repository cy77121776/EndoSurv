from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import Clock
from .calibration import calibration
from .decisions import comparisons, decision_curve, operating_point, ratio
from .discrimination import Binary, delong, estimable
from .explanations import score_strata
from .impute import raw
from .protocol import Study
from .records import Course, Episode, episodes, flag, rows


@dataclass(frozen=True)
class Archived:
    key: str
    clock: Clock
    source_day: int
    method: str
    probability: float
    locked: bool

    def validate(self, subject: Course) -> None:
        if subject.layer != "prospective":
            raise ValueError("Expected prospective records only")
        if self.source_day != 0:
            raise ValueError("Only index-date silent assessments are admissible")
        if not self.locked:
            raise ValueError("Unlocked model in prospective assessment")
        if self.method not in ("endosurv", "clinical_cox", "endoscopy_cox", "deepsurv"):
            raise ValueError("Unknown prospective comparison")
        if not 0 <= self.probability <= 1:
            raise ValueError("Invalid stored probability")


def archived_scores(path: Path, people: Sequence[Course]) -> dict[Clock, dict[str, dict[str, float]]]:
    expected = {person.key: person for person in people}
    groups: dict[Clock, dict[str, dict[str, float]]] = {clock: defaultdict(dict) for clock in Clock}
    for row in rows(path, ("key", "clock", "source_day", "method", "probability", "locked")):
        entry = Archived(
            row["key"],
            Clock(row["clock"]),
            int(row["source_day"]),
            row["method"],
            float(row["probability"]),
            flag(row["locked"]),
        )
        if entry.key not in expected:
            raise ValueError("Unmatched archived risk")
        entry.validate(expected[entry.key])
        values = groups[entry.clock][entry.method]
        if entry.key in values:
            raise ValueError("Repeated patient-level risk")
        values[entry.key] = entry.probability
    return groups


def align_operations(path: Path, recurrence: dict[str, float], people: Sequence[Course]) -> None:
    expected = {person.key for person in people}
    observed = set()
    for row in rows(path, ("key", "complete")):
        key = row["key"]
        if key in observed or key not in expected:
            raise ValueError("Operations register and clinical file disagree")
        if flag(row["complete"]) != (key in recurrence):
            raise ValueError("Archived probabilities and recorded completeness disagree")
        observed.add(key)
    if expected != observed:
        raise ValueError("Missing operational assessments")


def archive_performance(cohort: Sequence[Episode], scores: dict[str, float], study: Study) -> dict[str, Any]:
    available = [episode for episode in cohort if episode.course.key in scores]
    n = len(available)
    result: dict[str, Any] = {
        "eligible": len(cohort),
        "scored": n,
        "unscored": len(cohort) - n,
        "coverage": ratio(n, len(cohort)),
    }
    if not available:
        result.update(status="BLOCKED", reason="No stored scores in this group")
        return result
    sample = raw(available, (), study.days_per_month)
    binary = Binary.horizon(sample.times, sample.status, 12)
    risk = np.array([scores[p.course.key] for p in available])
    result["events_observed"] = int(binary.label.sum())
    result["known_by_12"] = int((binary.weight > 0).sum())
    result["above_threshold"] = int((risk >= study.threshold).sum())
    result["per_100_eligible"] = 100 * result["above_threshold"] / len(cohort)
    result["per_100_scored"] = 100 * result["above_threshold"] / n
    if not estimable(binary) or sample.times.max() < 12:
        result.update(status="BLOCKED", reason="Insufficient outcome support at twelve months")
        return result
    result["auc"] = asdict(delong(binary, risk))
    result["brier"] = binary.brier(risk)
    result["calibration"] = calibration(sample.times, sample.status, risk, 12)
    if available[0].clock == Clock.RECURRENCE:
        result["operating"] = asdict(operating_point(binary, risk, study.threshold))
        result["decisions"] = decision_curve(binary, risk)
    return result


def archive_contrasts(
    cohort: Sequence[Episode], scores: dict[str, dict[str, float]], study: Study
) -> dict[str, Any]:
    reference = scores["endosurv"]
    paired: dict[str, Any] = {}
    for label, values in scores.items():
        if label == "endosurv":
            continue
        eligible = [p for p in cohort if p.course.key in reference and p.course.key in values]
        if not eligible:
            paired[label] = {"status": "BLOCKED", "reason": "No paired records"}
            continue
        sample = raw(eligible, (), study.days_per_month)
        if sample.times.max() < 12:
            paired[label] = {"status": "BLOCKED", "reason": "Short follow-up"}
            continue
        truth = Binary.horizon(sample.times, sample.status, 12)
        main = np.array([reference[p.course.key] for p in eligible])
        comparator = np.array([values[p.course.key] for p in eligible])
        report = comparisons(truth, main, {label: comparator}, study)
        paired[label] = {"n": len(eligible), "contrast": report.get(label, report)}
    return paired


def silent_study(folder: Path, subjects: Sequence[Course], study: Study) -> dict[str, Any]:
    by_clock = archived_scores(folder / "silent_risks.csv", subjects)
    log = folder / "operations.csv"
    if log.exists():
        align_operations(log, by_clock[Clock.RECURRENCE].get("endosurv", {}), subjects)
    reports = {}
    for clock, scores in by_clock.items():
        if not scores:
            continue
        if "endosurv" not in scores:
            raise ValueError("Missing primary method in archive")
        cases = episodes(subjects, clock)
        performance = {name: archive_performance(cases, table, study) for name, table in scores.items()}
        sites = {}
        for centre in sorted({p.centre for p in subjects}):
            subset = [p for p in cases if p.course.centre == centre]
            sites[centre] = archive_performance(subset, scores["endosurv"], study)
        contrasts = archive_contrasts(cases, scores, study)
        reports[clock.value] = {"performance": performance, "centres": sites, "paired": contrasts}
    return reports


def reviewed_points(path: Path, people: Sequence[Course], study: Study) -> dict[str, Any]:
    held = episodes(people, Clock.RECURRENCE)
    allowed = {p.course.key for p in held}
    observed = {}
    for row in rows(path, ("key", "points")):
        if row["key"] not in allowed or row["key"] in observed:
            raise ValueError("Unmatched or repeated points record")
        score = int(row["points"])
        if not 0 <= score <= 142:
            raise ValueError("Points outside the reported scale")
        observed[row["key"]] = score
    by_layer: dict[str, list[Episode]] = defaultdict(list)
    for item in held:
        group = "internal" if item.course.layer == "public" else item.course.layer
        by_layer[group].append(item)
    result: dict[str, Any] = {}
    for layer, cohort in by_layer.items():
        available = [p for p in cohort if p.course.key in observed]
        if not available:
            result[layer] = {"status": "BLOCKED", "reason": "No supplied points"}
            continue
        data = raw(available, (), study.days_per_month)
        points = np.asarray([observed[p.course.key] for p in available], dtype=float)
        result[layer] = {
            "eligible": len(cohort),
            "missing": len(cohort) - len(available),
            "strata": score_strata(data, points),
        }
    return result
