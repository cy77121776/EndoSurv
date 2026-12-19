from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm, t

from .abstraction import FEATURES, NOMINAL
from .protocol import Study
from .records import Episode

Indices = NDArray[np.int64]
Array = NDArray[np.float64]


@dataclass(frozen=True)
class Sample:
    patients: Sequence[Episode]
    names: tuple[str, ...]
    values: Array
    missing: Array
    times: Array
    status: Array

    def column(self, name: str) -> Array:
        return self.values[:, self.names.index(name)]

    def subset(self, indices: Sequence[int]) -> "Sample":
        selection = list(indices)
        return Sample(
            [self.patients[i] for i in selection],
            self.names,
            self.values[selection],
            self.missing[selection],
            self.times[selection],
            self.status[selection],
        )


def raw(patients: Sequence[Episode], names: tuple[str, ...], month: float) -> Sample:
    if not patients or any(item.clock != patients[0].clock for item in patients):
        raise ValueError("Require nonempty data from one time origin")
    values = np.asarray([[item.initial[name] for name in names] for item in patients], dtype=float)
    times = np.asarray([item.days / month for item in patients], dtype=float)
    status = np.asarray([item.status for item in patients], dtype=float)
    return Sample(patients, names, values, np.isnan(values).astype(float), times, status)


def design(values: Array, names: tuple[str, ...], target: int) -> Array:
    cols: list[Array] = []
    for idx, name in enumerate(names):
        if idx == target:
            continue
        x = values[:, idx]
        if name in NOMINAL:
            cols.extend((x == k).astype(float) for k in range(1, NOMINAL[name]))
        else:
            cols.append(x)
    return np.column_stack(cols) if cols else np.empty((len(values), 0))


@dataclass(frozen=True)
class Conditional:
    mean: Array
    scale: Array
    coefficients: Array
    donors: Array
    outcomes: Array

    def scores(self, values: Array) -> Array:
        z = (values - self.mean) / self.scale
        return np.asarray(self.coefficients[0] + np.dot(z, self.coefficients[1:]))

    def draw(self, values: Array, rng: np.random.Generator, neighbors: int) -> Array:
        predictions = self.scores(values)
        distance = np.abs(predictions[:, None] - self.donors[None, :])
        k = min(neighbors, len(self.donors))
        selected = np.argpartition(distance, k - 1, axis=1)[:, :k]
        index = rng.integers(0, k, len(values))
        return np.asarray(self.outcomes[selected[np.arange(len(values)), index]])


def regress(x: Array, y: Array, rng: np.random.Generator) -> Conditional:
    if not len(y):
        raise ValueError("Missing development donors")
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-10] = 1
    matrix = np.column_stack((np.ones(len(x)), (x - mean) / scale))
    precision = np.dot(matrix.T, matrix)
    precision.flat[:: len(precision) + 1] += 1e-5
    root = np.linalg.cholesky(precision)
    estimate = np.linalg.solve(precision, np.dot(matrix.T, y))
    residual = y - np.dot(matrix, estimate)
    df = max(1, len(y) - np.linalg.matrix_rank(matrix))
    variance = (residual @ residual + 1e-10) / rng.chisquare(df)
    draw = estimate + np.linalg.solve(root.T, rng.normal(size=len(estimate))) * np.sqrt(variance)
    order = rng.permutation(len(y))
    return Conditional(mean, scale, draw, (np.dot(matrix, estimate))[order], y[order])


@dataclass(frozen=True)
class Chain:
    names: tuple[str, ...]
    initial: Array
    steps: tuple[tuple[int, Conditional], ...]
    donors: int
    seed: int

    def complete(self, sample: Sample) -> Sample:
        if sample.names != self.names:
            raise ValueError("Predictor order mismatch")
        rng = np.random.default_rng(self.seed)
        values = np.where(sample.missing > 0, self.initial, sample.values)
        for index, model in self.steps:
            gaps = sample.missing[:, index] > 0
            if gaps.any():
                x = design(values[gaps], self.names, index)
                values[gaps, index] = model.draw(x, rng, self.donors)
        return completed(sample, values)


def completed(source: Sample, values: Array) -> Sample:
    if not np.isfinite(values).all():
        raise ValueError("Imputation incomplete")
    return Sample(source.patients, source.names, values, source.missing, source.times, source.status)


def fit_chain(sample: Sample, study: Study, seed: int) -> tuple[Chain, Sample]:
    if any(p.course.layer != "public" for p in sample.patients):
        raise ValueError("Conditional specification requires development data")
    rng = np.random.default_rng(seed)
    initial = []
    for index, name in enumerate(sample.names):
        available = sample.values[sample.missing[:, index] == 0, index]
        if not len(available):
            raise ValueError(f"No observed development values for {name}")
        initial.append(rng.choice(available))
    start = np.asarray(initial)
    values = np.where(sample.missing > 0, start, sample.values)
    auxiliary = np.asarray([p.auxiliary() for p in sample.patients])
    steps = []
    for _ in range(study.imputation_sweeps):
        for j in np.argsort(sample.missing.sum(axis=0)):
            gaps = sample.missing[:, j] > 0
            observed = ~gaps
            x = design(values, sample.names, int(j))
            y = sample.values[observed, j]
            blind = regress(x[observed], y, rng)
            steps.append((int(j), blind))
            if gaps.any():
                full = np.column_stack((x, auxiliary))
                model = regress(full[observed], y, rng)
                values[gaps, j] = model.draw(full[gaps], rng, study.donors)
    chain = Chain(sample.names, start, tuple(steps), study.donors, seed + 1)
    return chain, completed(sample, values)


def draws(
    patients: Sequence[Episode], study: Study, names: tuple[str, ...] = FEATURES
) -> Iterator[tuple[Chain, Sample]]:
    data = raw(patients, names, study.days_per_month)
    for index in range(study.imputations):
        yield fit_chain(data, study, study.seed + 1009 * index)


@dataclass(frozen=True)
class Pooled:
    estimate: float
    within: float
    between: float
    variance: float
    lower: float
    upper: float


def rubin(estimates: Sequence[float], variances: Sequence[float], level: float = 0.95) -> Pooled:
    m = len(estimates)
    if not m or len(variances) != m or not 0 < level < 1:
        raise ValueError("Incomplete pooling inputs")
    if not np.isfinite([estimates, variances]).all() or min(variances) < 0:
        raise ValueError("Invalid variance or point estimate")
    mean = float(np.mean(estimates))
    within = float(np.mean(variances))
    between = float(np.var(estimates, ddof=1)) if m > 1 else 0.0
    extra = (1 + 1 / m) * between
    total = within + extra
    tail = (1 + level) / 2
    critical = norm.ppf(tail) if extra == 0 else t.ppf(tail, (m - 1) * (1 + within / extra) ** 2)
    half = float(critical * np.sqrt(total))
    return Pooled(mean, within, between, total, mean - half, mean + half)
