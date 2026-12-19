from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import expit, logit

from .discrimination import Binary, antolini, delong, estimable, validate
from .impute import Array, Sample
from .incidence import Curve, observed
from .protocol import Study


@dataclass(frozen=True)
class Bin:
    n: int
    predicted: float
    actual: float
    lower: float
    upper: float


def deciles(times: Array, status: Array, risk: Array, horizon: float) -> list[Bin]:
    order = np.argsort(risk, kind="stable")
    groups = np.array_split(order, min(10, len(times)))
    result = []
    for group in groups:
        values = risk[group]
        incidence = observed(times[group], status[group]).at(horizon)
        result.append(
            Bin(
                len(group),
                float(values.mean()),
                float(incidence[0]),
                float(values.min()),
                float(values.max()),
            )
        )
    return result


def calibration_fit(binary: Binary, risk: Array) -> dict[str, float | None]:
    validate(binary, risk)
    logits = logit(np.clip(risk, 1e-7, 1 - 1e-7))
    y = binary.label
    w = binary.weight

    def equation(intercept: float) -> float:
        return float(w @ (expit(logits + intercept) - y))

    intercept = float(brentq(equation, -80, 80))
    result: dict[str, float | None] = {"intercept_offset": intercept, "slope": None, "intercept_joint": None}
    if np.ptp(logits[w > 0]) < 1e-10:
        return result
    x = np.column_stack((np.ones(len(y)), logits))

    def objective(beta: Array) -> tuple[float, Array]:
        z = np.dot(x, beta)
        loss = float(w @ (np.logaddexp(0, z) - y * z))
        grad = np.dot(x.T, w * (expit(z) - y))
        return loss, grad

    fit = minimize(objective, [0.0, 1.0], jac=True, method="BFGS")
    if fit.success and np.max(np.abs(fit.x)) < 100:
        result["slope"] = float(fit.x[1])
        result["intercept_joint"] = float(fit.x[0])
    return result


def calibration(times: Array, status: Array, risk: Array, horizon: float) -> dict[str, Any]:
    bins = deciles(times, status, risk, horizon)
    expected = float(risk.mean())
    actual = float(observed(times, status).at(horizon)[0])
    error = sum(abs(b.actual - b.predicted) * b.n for b in bins) / len(times)
    response = Binary.horizon(times, status, horizon)
    summary: dict[str, Any] = {
        "deciles": [asdict(b) for b in bins],
        "ece": error,
        "predicted": expected,
        "observed": actual,
        "observed_minus_predicted": actual - expected,
    }
    if estimable(response):
        summary.update(calibration_fit(response, risk))
    return summary


def performance(sample: Sample, curve: Curve, study: Study, prospective: bool = False) -> dict[str, Any]:
    times = sample.times
    status = sample.status
    result: dict[str, Any] = {
        "patients": len(times),
        "events": int((status == 1).sum()),
        "antolini": antolini(times, status, curve),
    }
    aucs: dict[str, Any] = {}
    calibration_data: dict[str, Any] = {}
    for horizon in study.auc_months:
        if prospective and horizon != 12:
            continue
        binary = Binary.horizon(times, status, horizon)
        risk = np.clip(curve.at(horizon), 0, 1)
        if not estimable(binary) or times.max() < horizon:
            aucs[str(horizon)] = {
                "status": "BLOCKED",
                "reason": "Insufficient horizon support or outcome groups",
            }
            continue
        aucs[str(horizon)] = asdict(delong(binary, risk))
        if horizon in study.calibration_months:
            calibration_data[str(horizon)] = calibration(times, status, risk, horizon)
        if horizon == 12:
            result["brier_12"] = binary.brier(risk)
    result["auc"] = aucs
    result["calibration"] = calibration_data
    return result
