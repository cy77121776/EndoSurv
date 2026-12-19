from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from .discrimination import Binary, delong, estimable, resample, validate
from .impute import Array, Indices
from .protocol import Study


def ratio(a: float, b: float) -> float | None:
    return a / b if b > 0 else None


@dataclass(frozen=True)
class Classification:
    threshold: float
    prevalence: float
    sensitivity: float | None
    specificity: float | None
    ppv: float | None
    npv: float | None
    flagged: int
    flagged_per_100: float
    missed_observed: int
    benefit: float
    treat_all: float
    treat_none: float


def operating_point(
    binary: Binary, risk: Array, threshold: float, decision: Array | None = None
) -> Classification:
    validate(binary, risk)
    if not 0 < threshold < 1:
        raise ValueError("Threshold outside unit interval")
    if decision is not None and (decision.shape != risk.shape or not np.isin(decision, [0, 1]).all()):
        raise ValueError("Invalid classifications")
    positive = risk >= threshold if decision is None else decision.astype(bool)
    cases = binary.label == 1
    w = binary.weight / binary.weight.sum()
    tp = float(w[positive & cases].sum())
    tn = float(w[~positive & ~cases].sum())
    fp = float(w[positive & ~cases].sum())
    fn = float(w[~positive & cases].sum())
    prevalence = tp + fn
    odds = threshold / (1 - threshold)
    net = tp - fp * odds
    all_benefit = prevalence - (1 - prevalence) * odds
    missed = int((~positive & cases & (w > 0)).sum())
    return Classification(
        threshold,
        prevalence,
        ratio(tp, tp + fn),
        ratio(tn, tn + fp),
        ratio(tp, tp + fp),
        ratio(tn, tn + fn),
        int(positive.sum()),
        100 * float(positive.mean()),
        missed,
        net,
        all_benefit,
        0.0,
    )


def decision_curve(binary: Binary, risk: Array) -> list[dict[str, Any]]:
    return [asdict(operating_point(binary, risk, i / 100)) for i in range(5, 41)]


def improvements(binary: Binary, risk: Array, baseline: Array) -> tuple[float, float]:
    validate(binary, risk)
    validate(binary, baseline)
    yes, no = binary.groups()
    delta = risk - baseline

    def contrast(values: Array) -> float:
        case = np.average(values[yes], weights=binary.weight[yes])
        control = np.average(values[no], weights=binary.weight[no])
        return float(case - control)

    return contrast(np.sign(delta)), contrast(delta)


def reclassification(binary: Binary, risk: Array, old: Array, study: Study) -> dict[str, Any]:
    scores = improvements(binary, risk, old)
    result = {}
    for j, name in enumerate(("continuous_nri", "idi")):

        def statistic(index: Indices) -> float | None:
            sliced = binary.subset(index)
            if not estimable(sliced, 1):
                return None
            return improvements(sliced, risk[index], old[index])[j]

        ci = resample(len(risk), statistic, study.uncertainty_resamples, study.seed)
        result[name] = {"value": scores[j], **ci}
    return result


def comparisons(binary: Binary, main: Array, others: dict[str, Array], study: Study) -> dict[str, Any]:
    if not estimable(binary):
        return {"status": "BLOCKED", "reason": "Insufficient outcome groups"}
    result: dict[str, Any] = {}
    primary = delong(binary, main).value
    for name, other in others.items():
        difference = delong(binary, main, other)
        result[name] = {
            "difference": asdict(difference),
            "reaches_mcid": difference.value >= study.meaningful_difference,
        }
        if name == "clinical_cox":
            result[name]["joint_criterion"] = (
                primary >= study.target_auc and difference.value >= study.meaningful_difference
            )
            result[name].update(reclassification(binary, main, other, study))
    return result
