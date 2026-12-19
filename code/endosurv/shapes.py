from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from scipy.interpolate import BSpline

from . import Clock
from .abstraction import CLINICAL, ENDOSCOPY, FEATURES, NOMINAL, ORDERED, TREATMENT
from .impute import Array, Sample
from .protocol import Study


class Variant(StrEnum):
    FULL = "full"
    NO_ENDOSCOPY = "no_endoscopy"
    NO_CLINICAL = "no_clinical"
    NO_DYNAMIC = "no_dynamic"
    UNCONSTRAINED = "unconstrained"
    NO_INDICATORS = "no_indicators"
    NO_INTERACTION = "no_interaction"
    NO_HP = "no_hp"
    NO_METAPLASIA = "no_metaplasia"

    def fields(self) -> tuple[str, ...]:
        removed: dict[Variant, tuple[str, ...]] = {
            Variant.NO_ENDOSCOPY: ENDOSCOPY,
            Variant.NO_CLINICAL: CLINICAL,
            Variant.NO_DYNAMIC: TREATMENT[1:],
            Variant.NO_HP: ("hp", "eradication"),
            Variant.NO_METAPLASIA: ("metaplasia",),
        }
        return tuple(x for x in FEATURES if x not in removed.get(self, ()))

    def interaction(self) -> bool:
        return self not in (Variant.NO_INTERACTION, Variant.NO_ENDOSCOPY, Variant.NO_CLINICAL)


def direction(name: str, clock: Clock, variant: Variant) -> int:
    if variant == Variant.UNCONSTRAINED:
        return 0
    sign = 1 if clock == Clock.RECURRENCE else -1
    if name in ORDERED:
        return sign
    if name in ("pdc", "eradication"):
        return -sign
    return 0


def spline_basis(x: Array, knots: Array) -> Array:
    values = np.clip(x, knots[0], knots[-1])
    base = BSpline.design_matrix(values, knots, 3, extrapolate=False).toarray()
    return np.asarray(np.cumsum(base[:, ::-1], axis=1)[:, ::-1][:, 1:])


def evaluate(name: str, x: Array, knots: Array) -> Array:
    if name in NOMINAL:
        return np.asarray((x[:, None] == np.arange(1, NOMINAL[name])).astype(float))
    if len(knots) == 1:
        return np.zeros((len(x), 1))
    if len(knots) == 2:
        return np.asarray(np.clip((x[:, None] - knots[0]) / (knots[1] - knots[0]), 0.0, 1.0))
    return spline_basis(x, knots)


@dataclass(frozen=True)
class Shape:
    name: str
    knots: Array
    centre: Array
    sign: int

    def matrix(self, values: Array) -> Array:
        basis = evaluate(self.name, values, self.knots) - self.centre
        return basis * (self.sign or 1)


def make_shape(sample: Sample, name: str, study: Study, variant: Variant) -> Shape:
    x = sample.column(name)
    support = np.unique(x)
    if name in NOMINAL or len(support) <= 2:
        knots = support
    else:
        interior = np.unique(np.quantile(x, study.interior_quantiles))
        interior = interior[(interior > support[0]) & (interior < support[-1])]
        knots = np.r_[np.repeat(support[0], 4), interior, np.repeat(support[-1], 4)]
    sign = direction(name, sample.patients[0].clock, variant)
    centre = evaluate(name, x, knots).mean(axis=0)
    return Shape(name, knots, centre, sign)


@dataclass(frozen=True)
class Basis:
    variant: Variant
    shapes: tuple[Shape, ...]
    treatments: tuple[str, ...]
    signs: tuple[int, ...]
    indicators: tuple[str, ...]
    breaks: list[float]

    @classmethod
    def fit(cls, train: Sample, study: Study, variant: Variant) -> "Basis":
        if train.names != variant.fields():
            raise ValueError("Unexpected fields for ablation")
        shapes = tuple(make_shape(train, n, study, variant) for n in train.names if n not in TREATMENT)
        treatments = tuple(n for n in TREATMENT if n in train.names)
        signs = tuple(direction(n, train.patients[0].clock, variant) for n in treatments)
        indicators = () if variant == Variant.NO_INDICATORS else train.names
        return cls(variant, shapes, treatments, signs, indicators, study.treatment_breaks_months)

    def matrices(self, sample: Sample) -> tuple[Array, ...]:
        return tuple(shape.matrix(sample.column(shape.name)) for shape in self.shapes)

    def mask(self, sample: Sample) -> Array:
        return sample.missing[:, [sample.names.index(n) for n in self.indicators]]

    def initial(self, sample: Sample) -> Array:
        return sample.values[:, [sample.names.index(n) for n in self.treatments]]

    def labels(self) -> list[str]:
        labels = [s.name for s in self.shapes]
        labels.extend(self.treatments)
        labels.extend("missing_" + x for x in self.indicators)
        if self.variant.interaction():
            labels.append("endoscopy_x_clinical")
        return labels
