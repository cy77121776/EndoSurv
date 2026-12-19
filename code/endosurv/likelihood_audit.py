import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from . import Clock
from .abstraction import CLINICAL, ENDOSCOPY, NOMINAL, ORDERED
from .fit import Fitted
from .impute import Array, Sample
from .protocol import Study
from .shapes import Variant


@dataclass(frozen=True)
class Audit:
    training_subjects: int
    event_times: int
    deaths: int
    likelihood: float
    group_cost: float
    loss_error: float
    maximum_jump_error: float
    maximum_centre_error: float
    constrained_minimum: float | None
    effective_shape_terms: int
    active_spline_coefficients: int
    clipped_risk_sets: int

    def enforce(self, tolerance: float = 1e-7) -> None:
        errors = [self.loss_error, self.maximum_jump_error, self.maximum_centre_error]
        if not np.isfinite(errors).all() or max(errors) > tolerance:
            raise ArithmeticError("Independent likelihood reconstruction failed")
        if self.constrained_minimum is not None and self.constrained_minimum < -tolerance:
            raise ArithmeticError("Projected sign condition failed")


def de_boor(knots: Sequence[float], controls: Sequence[float], point: float) -> float:
    if len(knots) != len(controls) + 4:
        raise ValueError("Incompatible cubic spline")
    if point <= knots[0]:
        return controls[0]
    if point >= knots[-1]:
        return controls[-1]
    left = next(i for i in range(3, len(controls)) if knots[i] <= point < knots[i + 1])
    local = list(controls[left - 3 : left + 1])
    for depth in (1, 2, 3):
        for j in range(3, depth - 1, -1):
            lo = knots[j + left - 3]
            hi = knots[j + 1 + left - depth]
            alpha = (point - lo) / (hi - lo)
            local[j] = (1 - alpha) * local[j - 1] + alpha * local[j]
    return local[3]


def scalar_term(name: str, knots: list[float], weights: list[float], point: float) -> float:
    if name in NOMINAL:
        return weights[int(point) - 1] if point else 0.0
    if len(knots) == 1:
        return 0.0
    if len(knots) == 2:
        fraction = min(1.0, max(0.0, (point - knots[0]) / (knots[1] - knots[0])))
        return weights[0] * fraction
    controls = [0.0]
    for weight in weights:
        controls.append(controls[-1] + weight)
    return de_boor(knots, controls, point)


def anatomical_effects(fit: Fitted, sample: Sample) -> tuple[Array, float]:
    model = fit.model
    basis = model.basis
    ascending = sample.patients[0].clock == Clock.RECURRENCE
    constrained = basis.variant != Variant.UNCONSTRAINED
    parts = np.zeros((2, len(sample.times)))
    maximum = 0.0
    for j, shape in enumerate(basis.shapes):
        name = shape.name
        if name not in ENDOSCOPY + CLINICAL:
            raise ValueError("Unrecognised spline block")
        weights = model.weights[j].detach().tolist()
        knots = [float(knot) for knot in shape.knots]
        column = sample.values[:, sample.names.index(name)]
        mapped = {float(value): scalar_term(name, knots, weights, float(value)) for value in set(column)}
        scores = np.array([mapped[float(value)] for value in column])
        centre = float(np.mean(scores))
        discrepancy = abs(centre - math.fsum(x * y for x, y in zip(shape.centre, weights, strict=True)))
        maximum = max(maximum, discrepancy)
        sign = -1 if name in ORDERED and constrained and not ascending else 1
        parts[int(name in CLINICAL)] += sign * (scores - centre)
    combined = parts[0] + parts[1]
    if model.theta is not None:
        combined += float(model.theta.detach()) * parts[0] * parts[1]
    if model.delta is not None:
        for index, name in enumerate(basis.indicators):
            combined += float(model.delta[index].detach()) * sample.missing[:, sample.names.index(name)]
    return combined, maximum


@dataclass(frozen=True)
class TreatmentHistory:
    initial: Array
    changes: list[tuple[float, int, int, float]]
    coefficients: Array
    breaks: list[float]

    @classmethod
    def from_draw(cls, fit: Fitted, sample: Sample, study: Study) -> "TreatmentHistory":
        model = fit.model
        names = model.basis.treatments
        initial = sample.values[:, [sample.names.index(name) for name in names]]
        coefficients = model.beta.detach().numpy().copy()
        if sample.patients[0].clock == Clock.RECURRENCE and model.basis.variant != Variant.UNCONSTRAINED:
            for j, name in enumerate(names):
                if name in ("pdc", "eradication"):
                    coefficients[:, j] *= -1
        changes = []
        for i, item in enumerate(sample.patients):
            for change in item.updates:
                if change.field in names:
                    changes.append(
                        (change.day / study.days_per_month, i, names.index(change.field), change.value)
                    )
        return cls(initial, sorted(changes), coefficients, study.treatment_breaks_months)


def unconstrained_risk_sets(fit: Fitted, sample: Sample, study: Study) -> tuple[float, float, float, int]:
    fixed, centre_error = anatomical_effects(fit, sample)
    times = sample.times
    statuses = sample.status
    treatment = TreatmentHistory.from_draw(fit, sample, study)
    current = treatment.initial.copy()
    pos = 0
    sum_logs = []
    errors = []
    clipped = 0
    observed_grid = sorted(set(float(t) for t, c in zip(times, statuses, strict=True) if c != 0))
    if observed_grid != fit.baseline.times.tolist():
        raise ArithmeticError("Unexpected event grid")
    for j, time in enumerate(observed_grid):
        while pos < len(treatment.changes) and treatment.changes[pos][0] < time:
            _, patient, field, value = treatment.changes[pos]
            current[patient, field] = value
            pos += 1
        period = sum(t < time for t in treatment.breaks)
        eta = fixed + np.sum(current * treatment.coefficients[period], axis=1)
        present = times >= time
        events = (times == time) & (statuses == 1)
        deaths = (times == time) & (statuses == 2)
        denominator = math.fsum(math.exp(score) for score in eta[present])
        primary = float(events.sum() / denominator)
        mortality = float(deaths.sum() / present.sum())
        if events.any():
            sum_logs.append(float(events.sum()) * math.log(denominator) - math.fsum(eta[events]))
        errors.append(abs(primary - float(fit.baseline.target[j])))
        errors.append(abs(mortality - float(fit.baseline.competing[j])))
        if primary * np.exp(eta[present].max()) + mortality > 1 + 1e-12:
            clipped += 1
    likelihood = math.fsum(sum_logs) / int((statuses == 1).sum())
    return likelihood, max(errors), centre_error, clipped


def inspect_fit(fit: Fitted, sample: Sample, study: Study) -> Audit:
    coefficients = []
    shape_cost = []
    nonzero = 0
    model = fit.model
    for shape, group in zip(model.basis.shapes, model.weights, strict=True):
        vector = group.detach().tolist()
        shape_cost.append(math.sqrt(math.fsum(v * v for v in vector)))
        nonzero += sum(v != 0 for v in vector)
        if shape.name in ORDERED and model.basis.variant != Variant.UNCONSTRAINED:
            coefficients.extend(vector)
    for j, name in enumerate(model.basis.treatments):
        if name in ("pdc", "eradication") and model.basis.variant != Variant.UNCONSTRAINED:
            coefficients.extend(model.beta[:, j].detach().tolist())
    likelihood, jumps, centre, overshoot = unconstrained_risk_sets(fit, sample, study)
    cost = fit.penalty * math.fsum(shape_cost)
    residual = abs(likelihood + cost - fit.losses[-1])
    smallest = min(coefficients) if coefficients else None
    audit = Audit(
        len(sample.times),
        len(fit.baseline.times),
        int((sample.status == 2).sum()),
        likelihood,
        cost,
        residual,
        jumps,
        centre,
        smallest,
        sum(c > 0 for c in shape_cost),
        nonzero,
        overshoot,
    )
    audit.enforce()
    return audit
