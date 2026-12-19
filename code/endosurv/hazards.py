from dataclasses import dataclass
from typing import cast

import numpy as np
import torch
from torch import Tensor, nn

from .abstraction import ENDOSCOPY
from .exposures import Interval, split_rows
from .impute import Array, Sample
from .protocol import Study
from .shapes import Basis


@dataclass(frozen=True)
class Inputs:
    static: tuple[Tensor, ...]
    missing: Tensor
    owner: Tensor
    period: Tensor
    therapy: Tensor

    @classmethod
    def origin(cls, basis: Basis, data: Sample, epoch: int = 0) -> "Inputs":
        n = len(data.times)
        return cls(
            tuple(torch.from_numpy(x) for x in basis.matrices(data)),
            torch.from_numpy(basis.mask(data)),
            torch.arange(n),
            torch.full((n,), epoch, dtype=torch.long),
            torch.from_numpy(basis.initial(data)),
        )


@dataclass(frozen=True)
class History:
    values: Inputs
    start: Tensor
    stop: Tensor
    status: Tensor

    @classmethod
    def build(cls, basis: Basis, data: Sample, study: Study) -> "History":
        origin = Inputs.origin(basis, data)
        rows: list[Interval] = []
        for i, patient in enumerate(data.patients):
            initial = dict(zip(basis.treatments, origin.therapy[i].tolist(), strict=True))
            rows.extend(
                split_rows(
                    i,
                    float(data.times[i]),
                    int(data.status[i]),
                    initial,
                    patient.updates,
                    basis.breaks,
                    study.days_per_month,
                )
            )
        owners = torch.tensor([x.subject for x in rows])
        periods = torch.tensor([x.epoch for x in rows])
        therapy = torch.tensor([x.exposures for x in rows], dtype=torch.double)
        inputs = Inputs(origin.static, origin.missing, owners, periods, therapy)
        starts = torch.tensor([x.start for x in rows], dtype=torch.double)
        stops = torch.tensor([x.stop for x in rows], dtype=torch.double)
        status = torch.tensor([x.status for x in rows])
        return cls(inputs, starts, stops, status)


class Additive(nn.Module):
    offset: Tensor
    orient: Tensor

    def __init__(self, basis: Basis) -> None:
        super().__init__()
        self.basis = basis
        self.weights = nn.ParameterList(
            [nn.Parameter(torch.zeros(len(s.centre), dtype=torch.double)) for s in basis.shapes]
        )
        self.end_count = sum(s.name in ENDOSCOPY for s in basis.shapes)
        self.register_buffer("offset", torch.zeros((), dtype=torch.double))
        self.register_buffer("orient", torch.tensor([s or 1 for s in basis.signs], dtype=torch.double))
        self.beta = nn.Parameter(
            torch.zeros((len(basis.breaks) + 1, len(basis.treatments)), dtype=torch.double)
        )
        self.delta = (
            nn.Parameter(torch.zeros(len(basis.indicators), dtype=torch.double)) if basis.indicators else None
        )
        self.theta = (
            nn.Parameter(torch.zeros((), dtype=torch.double)) if basis.variant.interaction() else None
        )

    def parts(self, x: Inputs) -> tuple[Tensor, Tensor, Tensor]:
        terms = [a @ b for a, b in zip(x.static, self.weights, strict=True)]
        effects = torch.stack(terms, dim=1)[x.owner]
        therapy = x.therapy * self.beta[x.period] * self.orient
        missing = x.missing[x.owner]
        if self.delta is not None:
            missing = missing * self.delta
        return effects, therapy, missing

    def blocks(self, effects: Tensor) -> tuple[Tensor, Tensor]:
        endoscopic = effects[:, : self.end_count].sum(1)
        clinical = effects[:, self.end_count :].sum(1)
        return endoscopic, clinical

    def contributions(self, x: Inputs) -> Tensor:
        effects, therapy, missing = self.parts(x)
        columns = [effects, therapy, missing]
        if self.theta is not None:
            e, c = self.blocks(effects)
            columns.append((self.theta * e * c)[:, None])
        return torch.cat(columns, dim=1)

    def forward(self, x: Inputs) -> Tensor:
        effects, therapy, missing = self.parts(x)
        e, c = self.blocks(effects)
        score = self.offset + e + c + therapy.sum(1) + missing.sum(1)
        if self.theta is not None:
            score = score + self.theta * e * c
        return score

    def penalty(self) -> Tensor:
        norms = [torch.linalg.vector_norm(w) for w in self.weights]
        return torch.stack(norms).sum()

    @torch.no_grad()
    def project(self, shrink: float) -> None:
        for shape, w in zip(self.basis.shapes, self.weights, strict=True):
            if shape.sign:
                w.clamp_(min=0)
            norm = float(torch.linalg.vector_norm(w))
            if norm > 0:
                w.mul_(max(0.0, 1 - shrink / norm))
        for j, sign in enumerate(self.basis.signs):
            if sign:
                self.beta[:, j].clamp_(min=0)

    def scores(self, x: Inputs) -> Tensor:
        return cast(Tensor, self(x))


def relative_risk(model: Additive, sample: Sample, reconstruct: bool = False) -> Array:
    origin = Inputs.origin(model.basis, sample)
    scores = []
    with torch.no_grad():
        for period in range(len(model.basis.breaks) + 1):
            inputs = Inputs(
                origin.static,
                origin.missing,
                origin.owner,
                torch.full_like(origin.period, period),
                origin.therapy,
            )
            if reconstruct:
                eta = model.contributions(inputs).sum(1) + model.offset
            else:
                eta = model.scores(inputs)
            scores.append(eta.exp().numpy())
    return np.column_stack(scores)


@dataclass(frozen=True)
class RiskSet:
    times: Tensor
    counts: Tensor
    failures: Tensor
    entry: Tensor
    exit: Tensor

    @classmethod
    def build(cls, start: Tensor, stop: Tensor, status: Tensor, cause: int = 1) -> "RiskSet":
        if start.shape != stop.shape or start.shape != status.shape or start.ndim != 1:
            raise ValueError("Misaligned start-stop rows")
        if (start >= stop).any():
            raise ValueError("Invalid counting interval")
        failures = status == cause
        times, counts = torch.unique(stop[failures], sorted=True, return_counts=True)
        entry = torch.searchsorted(times, start, right=True)
        exit = torch.searchsorted(times, stop, right=True)
        return cls(times, counts, failures, entry, exit)

    def sums(self, weights: Tensor) -> Tensor:
        length = len(self.times) + 1
        delta = weights.new_zeros(length)
        delta = delta.index_add(0, self.entry, weights)
        delta = delta.index_add(0, self.exit, -weights)
        return delta.cumsum(0)[:-1]

    def log_denominator(self, eta: Tensor) -> Tensor:
        if eta.shape != self.entry.shape:
            raise ValueError("Expected one log hazard per interval")
        shift = eta.detach().max()
        sums = self.sums((eta - shift).exp())
        if torch.any(sums < 1e-9) or float(shift - eta.detach().min()) > 25:
            terms = []
            for index in range(len(self.times)):
                active = (self.entry <= index) & (self.exit > index)
                terms.append(torch.logsumexp(eta[active], 0))
            return torch.stack(terms)
        return sums.log() + shift

    def negative_log_likelihood(self, eta: Tensor, normalize: bool = True) -> Tensor:
        if len(self.times) == 0:
            raise ValueError("Cause-specific likelihood needs at least one event")
        denominators = self.log_denominator(eta)
        value = (denominators * self.counts).sum() - eta[self.failures].sum()
        return value / self.counts.sum() if normalize else value

    def increments(self, eta: Tensor) -> Array:
        if not len(self.times):
            return np.empty(0)
        jumps = self.counts * torch.exp(-self.log_denominator(eta))
        return np.asarray(jumps.detach().cpu().numpy(), dtype=float)
