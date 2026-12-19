from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import numpy as np
import torch
from scipy.interpolate import CubicSpline
from sksurv.ensemble import RandomSurvivalForest
from torch import Tensor, nn
from xgboost import XGBRegressor

from .abstraction import CLINICAL, ENDOSCOPY, NOMINAL, TREATMENT
from .hazards import RiskSet
from .impute import Array, Sample
from .incidence import Baseline, Curve, product_integral
from .protocol import Study, set_seed


class Comparator(StrEnum):
    DEEPSURV = "deepsurv"
    DEEPHIT = "deephit"
    FOREST = "rsf"
    BOOST = "xgboost_cox"
    PARAMETRIC = "royston_parmar"
    CLINICAL = "clinical_cox"
    ENDOSCOPY = "endoscopy_cox"

    def fields(self) -> tuple[str, ...]:
        if self == Comparator.CLINICAL:
            return CLINICAL + TREATMENT
        if self == Comparator.ENDOSCOPY:
            return ENDOSCOPY
        return ENDOSCOPY + CLINICAL + TREATMENT

    def prospective(self) -> bool:
        return self in (Comparator.CLINICAL, Comparator.ENDOSCOPY, Comparator.DEEPSURV)


def expanded(sample: Sample, names: tuple[str, ...]) -> Array:
    blocks = []
    for name in names:
        x = sample.column(name)
        if name in NOMINAL:
            blocks.append((x[:, None] == np.arange(1, NOMINAL[name])).astype(float))
        else:
            blocks.append(x[:, None])
    return np.column_stack(blocks)


@dataclass(frozen=True)
class Design:
    train: Array
    test: Array
    time: Tensor
    status: Tensor

    @classmethod
    def build(cls, train: Sample, hold: Sample, fields: tuple[str, ...]) -> "Design":
        x = expanded(train, fields)
        y = expanded(hold, fields)
        scale = x.std(0)
        active = scale > 1e-9
        if not active.any():
            raise ValueError("No variable predictors")

        def transform(a: Array) -> Array:
            return np.asarray((a[:, active] - x[:, active].mean(0)) / scale[active])

        return cls(transform(x), transform(y), torch.from_numpy(train.times), torch.from_numpy(train.status))

    def risk(self, cause: int) -> RiskSet:
        return RiskSet.build(torch.zeros_like(self.time), self.time, self.status, cause)

    def mortality(self) -> tuple[Array, Array]:
        death = self.risk(2)
        return death.times.numpy(), death.increments(torch.zeros_like(self.time))

    def with_cox(self, train: Tensor, hold: Tensor) -> Curve:
        risk = self.risk(1)
        baseline = Baseline.merge(risk.times.numpy(), risk.increments(train), *self.mortality())
        return baseline.curves(hold.detach().exp().numpy()[:, None], [])

    def with_jumps(self, times: Array, jumps: Array) -> Curve:
        fatal, death = self.mortality()
        grid = np.union1d(times, fatal)
        target = np.zeros((len(self.test), len(grid)))
        competing = np.zeros_like(target)
        target[:, np.searchsorted(grid, times)] = jumps
        competing[:, np.searchsorted(grid, fatal)] = death
        return product_integral(grid, target, competing)


def network(width: int, outputs: int, study: Study) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(width, study.hidden_width),
        nn.ReLU(),
        nn.Linear(study.hidden_width, study.hidden_width),
        nn.ReLU(),
        nn.Linear(study.hidden_width, outputs, bias=outputs > 1),
    ).double()


def partial_model(data: Design, study: Study, deep: bool) -> Curve:
    p = data.train.shape[1]
    model: nn.Module = network(p, 1, study) if deep else nn.Linear(p, 1, bias=False).double()
    optimizer = torch.optim.Adam(model.parameters(), lr=study.comparator_rate)
    risk = data.risk(1)
    x = torch.from_numpy(data.train)
    for _ in range(study.comparator_epochs):
        optimizer.zero_grad(set_to_none=True)
        eta = model(x).flatten()
        loss = risk.negative_log_likelihood(eta)
        torch.autograd.backward(loss)
        optimizer.step()
    with torch.no_grad():
        return data.with_cox(model(x).flatten(), model(torch.from_numpy(data.test)).flatten())


def forest(data: Design, study: Study) -> Curve:
    label = np.empty(len(data.train), dtype=[("failed", "?"), ("time", "<f8")])
    label["failed"] = data.status.numpy() == 1
    label["time"] = data.time.numpy()
    estimator = RandomSurvivalForest(
        n_estimators=study.trees,
        max_depth=study.max_depth,
        min_samples_leaf=3,
        max_features="sqrt",
        random_state=study.seed,
        n_jobs=1,
    )
    estimator.fit(data.train, label)
    cumulative = estimator.predict_cumulative_hazard_function(data.test, return_array=True)
    raw = np.diff(cumulative, axis=1, prepend=0)
    return data.with_jumps(estimator.unique_times_, np.maximum(0, raw))


def boosted(data: Design, study: Study) -> Curve:
    signed = np.where(data.status.numpy() == 1, data.time.numpy(), -data.time.numpy())
    estimator = XGBRegressor(
        objective="survival:cox",
        n_estimators=study.trees,
        max_depth=study.max_depth,
        random_state=study.seed,
        n_jobs=1,
        learning_rate=0.05,
    )
    estimator.fit(data.train, signed)

    def margin(matrix: Array) -> Tensor:
        return torch.as_tensor(estimator.predict(matrix, output_margin=True), dtype=torch.double)

    return data.with_cox(margin(data.train), margin(data.test))


def hit_mass(logits: Tensor, bins: int) -> Tensor:
    return logits.softmax(1)[:, : 2 * bins].reshape(-1, 2, bins)


def hit_objective(mass: Tensor, step: Tensor, status: Tensor, scale: float = 0.1) -> Tensor:
    n = len(step)
    subject = torch.arange(n)
    cumulative = mass.cumsum(2)
    failure = status.long().clamp(min=1) - 1
    likelihood = mass[subject, failure, step]
    survival = 1 - cumulative.sum(1)[subject, step]
    probability = torch.where(status == 0, survival, likelihood)
    nll = -torch.log(probability.clamp_min(1e-14)).mean()
    ranking = mass.new_zeros(())
    pairs = 0
    for cause in (1, 2):
        selected = torch.nonzero(status == cause).flatten()
        when = step[selected]
        valid = step[None, :] > when[:, None]
        earlier = cumulative[selected, cause - 1, when]
        reference = cumulative[:, cause - 1, when].T
        margins = earlier[:, None] - reference
        ranking = ranking + torch.exp(-margins[valid] / scale).sum()
        pairs += int(valid.sum())
    return nll + ranking / max(pairs, 1)


def deephit(data: Design, study: Study) -> Curve:
    bins = int(torch.ceil(data.time.max()))
    step = torch.ceil(data.time).long() - 1
    model = network(data.train.shape[1], 2 * bins + 1, study)
    optimizer = torch.optim.Adam(model.parameters(), lr=study.comparator_rate)
    x = torch.from_numpy(data.train)
    for _ in range(study.comparator_epochs):
        optimizer.zero_grad(set_to_none=True)
        mass = hit_mass(model(x), bins)
        loss = hit_objective(mass, step, data.status)
        torch.autograd.backward(loss)
        optimizer.step()
    with torch.no_grad():
        distribution = hit_mass(model(torch.from_numpy(data.test)), bins).cumsum(2).numpy()
    grid = np.arange(1, bins + 1, dtype=float)
    return Curve(grid, distribution[:, 0], distribution[:, 1], 1 - distribution.sum(1))


@dataclass(frozen=True)
class NaturalSpline:
    knots: Array

    @classmethod
    def fit(cls, data: Design) -> "NaturalSpline":
        failure = np.log(data.time[data.status == 1].numpy())
        knots = np.unique(np.quantile(failure, [0, 0.33, 0.67, 1]))
        if len(knots) < 2:
            raise ValueError("Flexible baseline requires distinct failure times")
        return cls(knots)

    def matrices(self, x: Array) -> tuple[Tensor, Tensor]:
        lo, hi = self.knots[0], self.knots[-1]
        clamped = np.clip(x, lo, hi)
        interpolator = CubicSpline(self.knots, np.eye(len(self.knots)), bc_type="natural", axis=0)
        deriv = interpolator(clamped, 1)
        value = interpolator(clamped) + deriv * (x - clamped)[:, None]
        return torch.from_numpy(value), torch.from_numpy(deriv)


def parametric(data: Design, study: Study) -> Curve:
    spline = NaturalSpline.fit(data)
    log_t = torch.log(data.time)
    basis, deriv = spline.matrices(log_t.numpy())
    coeff = nn.Parameter(torch.from_numpy(spline.knots) - log_t.mean())
    beta = nn.Parameter(torch.zeros(data.train.shape[1], dtype=torch.double))
    optimizer = torch.optim.Adam([coeff, beta], lr=study.comparator_rate)
    x = torch.from_numpy(data.train)
    failure = data.status == 1
    check = np.linspace(float(log_t.min()), float(log_t.max()), 512, dtype=np.float64)
    _, constraint = spline.matrices(check)
    for _ in range(study.comparator_epochs):
        optimizer.zero_grad(set_to_none=True)
        cumulative = basis @ coeff + x @ beta
        slope = deriv @ coeff
        log_hazard = cumulative + torch.log(slope.clamp_min(1e-9)) - log_t
        loss = (cumulative.exp().sum() - log_hazard[failure].sum()) / len(x)
        torch.autograd.backward(loss)
        old = coeff.detach().clone()
        optimizer.step()
        with torch.no_grad():
            while torch.any(constraint @ coeff <= 1e-5):
                coeff.copy_((old + coeff) * 0.5)
    grid = np.union1d(np.unique(data.time.numpy()), np.arange(1, 37, dtype=float))
    evaluation, _ = spline.matrices(np.log(grid))
    with torch.no_grad():
        linear = torch.from_numpy(data.test) @ beta
        cumulative_hazard = torch.exp(linear[:, None] + (evaluation @ coeff)[None, :]).numpy()
    jump = np.diff(cumulative_hazard, axis=1, prepend=0)
    if np.min(jump) < -1e-8:
        raise ArithmeticError("Decreasing fitted cumulative hazard")
    return data.with_jumps(grid, -np.expm1(-np.maximum(jump, 0)))


def benchmark(train: Sample, test: Sample, method: Comparator, study: Study) -> Curve:
    set_seed(study.seed)
    if any(p.course.layer != "public" for p in train.patients):
        raise ValueError("Comparator development cohort is restricted")
    data = Design.build(train, test, method.fields())
    handlers: dict[Comparator, Any] = {
        Comparator.FOREST: forest,
        Comparator.BOOST: boosted,
        Comparator.DEEPHIT: deephit,
        Comparator.PARAMETRIC: parametric,
    }
    if method in handlers:
        output: Curve = handlers[method](data, study)
        return output
    return partial_model(data, study, method == Comparator.DEEPSURV)
