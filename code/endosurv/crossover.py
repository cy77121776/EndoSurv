from collections.abc import Sequence
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest, t

from .decisions import operating_point, ratio
from .discrimination import Binary, auc, delong, estimable, resample
from .impute import Array, Indices
from .protocol import Study
from .records import flag, rows
from .summaries import quartiles


@dataclass(frozen=True)
class Rating:
    probability: float
    high: bool
    seconds: float
    confidence: int

    def __post_init__(self) -> None:
        if not 0 <= self.probability <= 1 or not 1 <= self.confidence <= 5:
            raise ValueError("Invalid rating")
        if not np.isfinite(self.seconds) or self.seconds <= 0:
            raise ValueError("Invalid assessment time")


@dataclass(frozen=True)
class Pair:
    reader: str
    case: str
    experience: str
    first: str
    washout: int
    event: bool
    model: float
    alone: Rating
    combined: Rating


def read_pairs(path: Path) -> list[Pair]:
    required = ("reader", "case", "experience", "first", "washout_days", "event", "model")
    fields = ("probability", "high", "seconds", "confidence")
    ratings = tuple(f"{arm}_{field}" for arm in ("alone", "combined") for field in fields)
    output = []
    for item in rows(path, required + ratings):

        def arm(name: str) -> Rating:
            return Rating(
                float(item[name + "_probability"]),
                flag(item[name + "_high"]),
                float(item[name + "_seconds"]),
                int(item[name + "_confidence"]),
            )

        pair = Pair(
            item["reader"],
            item["case"],
            item["experience"],
            item["first"],
            int(item["washout_days"]),
            flag(item["event"]),
            float(item["model"]),
            arm("alone"),
            arm("combined"),
        )
        output.append(pair)
    validate_pairs(output)
    return output


def validate_pairs(pairs: Sequence[Pair]) -> None:
    if not pairs:
        raise ValueError("Empty paired assessment file")
    keys = set()
    cases: dict[str, tuple[bool, float]] = {}
    readers: dict[str, str] = {}
    for pair in pairs:
        key = (pair.reader, pair.case)
        if not all(key) or key in keys:
            raise ValueError("Duplicate or missing reader-case key")
        keys.add(key)
        if pair.washout < 28 or pair.first not in ("alone", "combined"):
            raise ValueError("Invalid crossover order or washout")
        if pair.experience not in ("trainee", "consultant") or not 0 <= pair.model <= 1:
            raise ValueError("Invalid model probability or experience")
        truth = (pair.event, pair.model)
        if cases.setdefault(pair.case, truth) != truth:
            raise ValueError("Inconsistent vignette outcome or model risk")
        if readers.setdefault(pair.reader, pair.experience) != pair.experience:
            raise ValueError("Inconsistent experience")
    if len(keys) != len(cases) * len(readers):
        raise ValueError("Incomplete crossover matrix")


def kappa(first: Array, second: Array) -> float | None:
    if first.shape != second.shape or not len(first):
        raise ValueError("Agreement requires paired ratings")
    pa = float(np.mean(first == second))
    p = float(np.mean(first))
    q = float(np.mean(second))
    chance = p * q + (1 - p) * (1 - q)
    return ratio(pa - chance, 1 - chance)


def agreement(pairs: Sequence[Pair], combined: bool) -> float | None:
    readers = sorted({p.reader for p in pairs})
    labels = []
    for reader in readers:
        subset = sorted((p for p in pairs if p.reader == reader), key=lambda p: p.case)
        labels.append(np.array([(p.combined if combined else p.alone).high for p in subset], dtype=float))
    values = [kappa(a, b) for a, b in combinations(labels, 2)]
    defined = [x for x in values if x is not None]
    return float(np.mean(defined)) if defined else None


def paired_times(pairs: Sequence[Pair]) -> dict[str, Any]:
    readers = sorted({p.reader for p in pairs})
    means = []
    for reader in readers:
        delta = [p.combined.seconds - p.alone.seconds for p in pairs if p.reader == reader]
        means.append(float(np.mean(delta)))
    value = float(np.mean(means))
    result = {"difference_seconds": value}
    if len(means) > 1:
        error = float(np.std(means, ddof=1) / np.sqrt(len(means)))
        critical = float(t.ppf(0.975, len(means) - 1))
        p = float(2 * t.sf(abs(value) / error, len(means) - 1)) if error > 0 else float(value == 0)
        result.update(lower=value - critical * error, upper=value + critical * error, p=p)
    return result


def assessment(
    truth: Binary, scores: Array, threshold: float, ratings: Sequence[Rating] | None
) -> dict[str, Any]:
    high = None if ratings is None else np.array([r.high for r in ratings])
    result: dict[str, Any] = {
        "auc": asdict(delong(truth, scores)),
        "brier": truth.brier(scores),
        "classification": asdict(operating_point(truth, scores, threshold, high)),
    }
    if ratings is not None:
        result["seconds"] = quartiles([r.seconds for r in ratings])
        result["confidence"] = float(np.mean([r.confidence for r in ratings]))
        result["classification_probability_disagreements"] = int(np.sum(high != (scores >= threshold)))
    return result


def revisions(pairs: Sequence[Pair], threshold: float) -> dict[str, Any]:
    event = np.asarray([p.event for p in pairs])
    machine = np.asarray([p.model >= threshold for p in pairs])
    initial = np.asarray([p.alone.high for p in pairs])
    final = np.asarray([p.combined.high for p in pairs])
    mistaken = (machine == event) & (initial != event)
    correct = (machine != event) & (initial == event)
    toward = int(np.sum(mistaken & (final == machine)))
    override = int(np.sum(correct & (final == event)))
    up = int((~initial & final).sum())
    down = int((initial & ~final).sum())
    p = float(binomtest(up, up + down).pvalue) if up + down else 1.0
    return {
        "can_revise": int(mistaken.sum()),
        "revised": toward,
        "revision_rate": ratio(toward, int(mistaken.sum())),
        "can_override": int(correct.sum()),
        "overrode": override,
        "override_rate": ratio(override, int(correct.sum())),
        "up": up,
        "down": down,
        "mcnemar_exact": p,
    }


def grouped_auc(pairs: Sequence[Pair], study: Study) -> dict[str, Any]:
    truth = Binary(np.asarray([p.event for p in pairs], dtype=float), np.ones(len(pairs)))
    initial = np.asarray([p.alone.probability for p in pairs])
    combined = np.asarray([p.combined.probability for p in pairs])
    model = np.asarray([p.model for p in pairs])
    cases = sorted({p.case for p in pairs})
    groups = [np.asarray([j for j, p in enumerate(pairs) if p.case == case]) for case in cases]
    output = {}
    for label, other in (("alone", initial), ("model", model)):

        def diff(index: Indices) -> float | None:
            selection = np.concatenate([groups[i] for i in index])
            subset = truth.subset(selection)
            if not estimable(subset, 1):
                return None
            return auc(subset, combined[selection]) - auc(subset, other[selection])

        change = delong(truth, combined, other)
        output[label] = {
            "paired_delong": asdict(change),
            "case_bootstrap": resample(len(cases), diff, study.uncertainty_resamples, study.seed),
        }
    return output


def design_balance(pairs: Sequence[Pair]) -> dict[str, Any]:
    readers = {p.reader: p.experience for p in pairs}
    cases = {p.case: p.event for p in pairs}
    consultants = sum(label == "consultant" for label in readers.values())
    trainees = sum(label == "trainee" for label in readers.values())
    positives = sum(cases.values())
    negatives = len(cases) - positives
    observed = {
        "consultants": consultants,
        "trainees": trainees,
        "recurrence": positives,
        "no_recurrence": negatives,
    }
    specified = {"consultants": 16, "trainees": 8, "recurrence": 60, "no_recurrence": 60}
    delta = {name: observed[name] - target for name, target in specified.items()}
    gaps = [p.washout for p in pairs]
    sequence = {}
    for first in ("alone", "combined"):
        selected = [p for p in pairs if p.first == first]
        if not selected:
            continue
        event_rate = sum(p.event for p in selected) / len(selected)
        time_change = [p.combined.seconds - p.alone.seconds for p in selected]
        sequence[first] = {
            "pairs": len(selected),
            "event_rate": event_rate,
            "time_change": quartiles(time_change),
            "reader_count": len({p.reader for p in selected}),
        }
    return {
        "observed": observed,
        "difference_from_design": delta,
        "minimum_washout": min(gaps),
        "maximum_washout": max(gaps),
        "arm_order": sequence,
    }


def crossover(pairs: Sequence[Pair], study: Study) -> dict[str, Any]:
    validate_pairs(pairs)
    distinct = list({p.case: p for p in pairs}.values())
    outcomes = Binary(np.asarray([p.event for p in distinct], dtype=float), np.ones(len(distinct)))
    if not estimable(outcomes):
        raise ValueError("At least two vignettes per class required")
    model = np.asarray([p.model for p in distinct])
    result: dict[str, Any] = {
        "design": design_balance(pairs),
        "cases": len(distinct),
        "events": int(outcomes.label.sum()),
        "assessments_per_arm": len(pairs),
        "model": assessment(outcomes, model, study.threshold, None),
        "revisions": revisions(pairs, study.threshold),
        "readers": len({p.reader for p in pairs}),
        "alone_first": sum(p.first == "alone" for p in pairs),
    }
    for name in ("all", "consultant", "trainee"):
        subset = [p for p in pairs if name == "all" or p.experience == name]
        if not subset:
            continue
        truth = Binary(np.asarray([p.event for p in subset], dtype=float), np.ones(len(subset)))
        arms: dict[str, Any] = {}
        for label in ("alone", "combined"):
            ratings = [p.alone if label == "alone" else p.combined for p in subset]
            scores = np.asarray([r.probability for r in ratings])
            arms[label] = assessment(truth, scores, study.threshold, ratings)
            arms[label]["mean_pairwise_kappa"] = agreement(subset, label == "combined")
        arms["change"] = grouped_auc(subset, study)
        arms["time"] = paired_times(subset)
        primary = arms["combined"]["auc"]["value"]
        difference = arms["change"]["alone"]["paired_delong"]["value"]
        arms["benchmarks"] = {
            "combined_at_target": primary >= study.target_auc,
            "gain_over_unassisted_at_mcid": difference >= study.meaningful_difference,
            "clinical_cox_comparison": {
                "status": "BLOCKED",
                "reason": "Paired ratings do not contain clinical-only Cox scores",
            },
        }
        result[name] = arms
    return result
