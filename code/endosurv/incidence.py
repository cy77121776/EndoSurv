from dataclasses import dataclass

import numpy as np

from .impute import Array


@dataclass(frozen=True)
class Curve:
    times: Array
    event: Array
    death: Array
    survival: Array

    def at(self, horizon: float) -> Array:
        if horizon < 0:
            raise ValueError("Negative horizon")
        j = np.searchsorted(self.times, horizon, side="right")
        if j == 0:
            return np.zeros(self.event.shape[0])
        return self.event[:, j - 1]

    def take(self, indices: list[int]) -> "Curve":
        return Curve(self.times, self.event[indices], self.death[indices], self.survival[indices])

    def aligned(self, grid: Array) -> "Curve":
        if len(grid) > 1 and np.any(np.diff(grid) <= 0):
            raise ValueError("Grid must increase")
        pos = np.searchsorted(self.times, grid, side="right")

        def carry(x: Array, initial: float) -> Array:
            start = np.full((len(x), 1), initial)
            return np.column_stack((start, x))[:, pos]

        return Curve(grid, carry(self.event, 0.0), carry(self.death, 0.0), carry(self.survival, 1.0))


def combine(curves: list[Curve]) -> Curve:
    if not curves:
        raise ValueError("Missing imputation curves")
    grid = np.unique(np.concatenate([c.times for c in curves]))
    aligned = [c.aligned(grid) for c in curves]
    event = np.mean([c.event for c in aligned], axis=0)
    death = np.mean([c.death for c in aligned], axis=0)
    return Curve(grid, event, death, 1 - event - death)


def product_integral(times: Array, target: Array, death: Array) -> Curve:
    if target.shape != death.shape or target.ndim != 2 or target.shape[1] != len(times):
        raise ValueError("Incompatible transition matrices")
    if np.any(np.diff(times) <= 0) or np.any(times <= 0):
        raise ValueError("Invalid event grid")
    if np.any(target < 0) or np.any(death < 0) or not np.isfinite(target + death).all():
        raise ValueError("Invalid hazard increments")
    total = target + death
    factor = np.maximum(total, 1)
    remaining = np.maximum(0, 1 - total)
    survival = np.cumprod(remaining, axis=1, dtype=np.float64)
    before = np.column_stack((np.ones(len(total)), survival))[:, : len(times)]
    cif = np.cumsum(before * (target / factor), axis=1)
    fatal = np.cumsum(before * (death / factor), axis=1)
    return Curve(times, cif, fatal, survival)


def observed(times: Array, status: Array) -> Curve:
    if not len(times) or times.shape != status.shape or not np.isin(status, [0, 1, 2]).all():
        raise ValueError("Empty or invalid outcome data")
    grid = np.unique(times[status != 0])
    risk = len(times) - np.searchsorted(np.sort(times), grid, side="left")

    def jumps(cause: int) -> Array:
        pos = np.searchsorted(grid, times[status == cause])
        return np.asarray((np.bincount(pos, minlength=len(grid)) / risk)[None, :])

    return product_integral(grid, jumps(1), jumps(2))


@dataclass(frozen=True)
class Baseline:
    times: Array
    target: Array
    competing: Array

    @classmethod
    def merge(cls, first: Array, events: Array, second: Array, deaths: Array) -> "Baseline":
        grid = np.union1d(first, second)
        primary = np.zeros_like(grid, dtype=float)
        competing = np.zeros_like(primary)
        primary[np.searchsorted(grid, first)] = events
        competing[np.searchsorted(grid, second)] = deaths
        return cls(grid, primary, competing)

    def curves(self, relative: Array, breaks: list[float]) -> Curve:
        periods = np.searchsorted(breaks, self.times, side="left")
        if relative.shape[1] != len(breaks) + 1:
            raise ValueError("Coefficient period mismatch")
        target = self.target[None, :] * relative[:, periods]
        death = np.broadcast_to(self.competing, target.shape)
        return product_integral(self.times, target, death)
