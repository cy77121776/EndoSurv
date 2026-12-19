import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from omegaconf import OmegaConf


@dataclass(frozen=True)
class Study:
    folds: int
    imputations: int
    stability_refits: int
    development_fraction: float
    pdc_days: int
    auc_months: list[int]
    calibration_months: list[int]
    threshold: float
    target_auc: float
    meaningful_difference: float
    seed: int
    iterations: int
    learning_rate: float
    penalties: list[float]
    interior_quantiles: list[float]
    treatment_breaks_months: list[float]
    imputation_sweeps: int
    donors: int
    days_per_month: float
    uncertainty_resamples: int
    comparator_epochs: int
    hidden_width: int
    comparator_rate: float
    trees: int
    max_depth: int
    precision: str

    def __post_init__(self) -> None:
        counts = (
            self.iterations,
            self.imputations,
            self.stability_refits,
            self.imputation_sweeps,
            self.donors,
            self.comparator_epochs,
            self.hidden_width,
            self.trees,
            self.max_depth,
            self.uncertainty_resamples,
        )
        if self.uncertainty_resamples < 2 or self.pdc_days < 1:
            raise ValueError("At least two resamples and a positive coverage window are required")
        for frequency in (
            self.development_fraction,
            self.threshold,
            self.target_auc,
            self.meaningful_difference,
        ):
            if not 0 < frequency < 1:
                raise ValueError("Expected study fractions in the open unit interval")
        if not set(self.calibration_months).issubset(self.auc_months) or 12 not in self.calibration_months:
            raise ValueError("Primary horizon missing from the evaluation schedule")
        numeric = [
            self.learning_rate,
            self.days_per_month,
            self.comparator_rate,
            *self.penalties,
            *self.treatment_breaks_months,
        ]
        if not np.isfinite(numeric).all():
            raise ValueError("Nonfinite study parameter")
        if min(counts) < 1 or self.folds < 2:
            raise ValueError("Invalid repetition or fold count")
        if (
            self.precision != "float64"
            or min(self.learning_rate, self.days_per_month, self.comparator_rate) <= 0
        ):
            raise ValueError("Expected positive scales and double precision")
        if not self.penalties or min(self.penalties) < 0:
            raise ValueError("At least one nonnegative penalty is required")
        if sorted(set(self.treatment_breaks_months)) != self.treatment_breaks_months or any(
            x <= 0 for x in self.treatment_breaks_months
        ):
            raise ValueError("Treatment boundaries must increase from zero")
        if not all(0 < x < 1 for x in self.interior_quantiles):
            raise ValueError("Quantiles must be internal")


def settings(overrides: Sequence[str] = ()) -> Study:
    base = Path(__file__).resolve().parents[1]
    config = OmegaConf.load(base / "study.yaml")
    OmegaConf.set_struct(config, True)
    if any(not item.startswith("engineering_defaults.") for item in overrides):
        raise ValueError("Only engineering defaults are adjustable")
    values: Any = OmegaConf.to_container(
        OmegaConf.merge(config, OmegaConf.from_dotlist(list(overrides))), resolve=True
    )
    return Study(**values["reported"], **values["engineering_defaults"])


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
