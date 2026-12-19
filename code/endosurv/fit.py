import hashlib
import os
import tempfile
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from . import Clock
from .hazards import Additive, History, RiskSet, relative_risk
from .impute import Sample, draws, raw
from .incidence import Baseline, Curve
from .partition import folds
from .protocol import Study, set_seed
from .records import Course, episodes
from .shapes import Basis, Variant


@dataclass(frozen=True)
class Fitted:
    model: Additive
    baseline: Baseline
    losses: list[float]
    penalty: float

    def assess(self, sample: Sample, reconstruct: bool = False) -> Curve:
        relative = relative_risk(self.model, sample, reconstruct)
        return self.baseline.curves(relative, self.model.basis.breaks)


class Solver:
    def __init__(self, sample: Sample, study: Study, penalty: float, variant: Variant = Variant.FULL) -> None:
        if any(p.course.layer != "public" for p in sample.patients):
            raise ValueError("Training limited to development data")
        self.basis = Basis.fit(sample, study, variant)
        self.model = Additive(self.basis)
        self.data = History.build(self.basis, sample, study)
        self.risk = RiskSet.build(self.data.start, self.data.stop, self.data.status)
        self.study = study
        self.penalty = penalty
        self.rate = study.learning_rate
        self.seed = study.seed
        self.losses: list[float] = []
        self.clock = sample.patients[0].clock
        self.fingerprint = self.signature()

    def signature(self) -> str:
        digest = hashlib.sha256()
        tensors = self.data.values
        for x in (
            *tensors.static,
            tensors.missing,
            tensors.period,
            tensors.owner,
            tensors.therapy,
            self.data.start,
            self.data.stop,
            self.data.status,
        ):
            digest.update(x.numpy().tobytes())
        for shape in self.basis.shapes:
            digest.update(shape.knots.tobytes())
            digest.update(shape.centre.tobytes())
        return digest.hexdigest()

    def smooth(self) -> torch.Tensor:
        eta = self.model.scores(self.data.values)
        return self.risk.negative_log_likelihood(eta)

    def objective(self) -> torch.Tensor:
        return self.smooth() + self.penalty * self.model.penalty()

    def step(self) -> float:
        self.model.zero_grad(set_to_none=True)
        loss = self.smooth()
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite partial likelihood")
        torch.autograd.backward(loss)
        before = float(loss.detach() + self.penalty * self.model.penalty().detach())
        parameters = list(self.model.parameters())
        original = [w.detach().clone() for w in parameters]
        with torch.no_grad():
            gradients = []
            for w in parameters:
                if w.grad is None or not torch.isfinite(w.grad).all():
                    raise FloatingPointError("Invalid derivative")
                gradients.append(w.grad)
            for _ in range(30):
                for w, old, grad in zip(parameters, original, gradients, strict=True):
                    w.copy_(old - self.rate * grad)
                self.model.project(self.rate * self.penalty)
                after = float(self.objective())
                if np.isfinite(after) and after <= before + 1e-12:
                    self.losses.append(after)
                    return after
                self.rate *= 0.5
            for w, old in zip(parameters, original, strict=True):
                w.copy_(old)
        raise ArithmeticError("Projected update did not decrease objective")

    def finish(self) -> Fitted:
        while len(self.losses) < self.study.iterations:
            self.step()
        with torch.no_grad():
            eta = self.model.scores(self.data.values)
            competing = RiskSet.build(self.data.start, self.data.stop, self.data.status, 2)
            deaths = competing.increments(torch.zeros_like(eta))
            jumps = self.risk.increments(eta)
        baseline = Baseline.merge(self.risk.times.numpy(), jumps, competing.times.numpy(), deaths)
        return Fitted(self.model, baseline, self.losses.copy(), self.penalty)

    def save(self, path: Path) -> None:
        payload = {
            "seed": self.seed,
            "state": self.model.state_dict(),
            "rate": self.rate,
            "penalty": self.penalty,
            "variant": self.basis.variant.value,
            "clock": self.clock.value,
            "losses": self.losses,
            "signature": self.fingerprint,
            "settings": asdict(self.study),
            "torch_rng": torch.random.get_rng_state(),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            try:
                torch.save(payload, stream)
                stream.flush()
                os.fsync(stream.fileno())
                stream.close()
                os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)

    def restore(self, path: Path) -> None:
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["clock"] != self.clock.value or saved["variant"] != self.basis.variant.value:
            raise ValueError("Different endpoint or ablation")
        if saved["penalty"] != self.penalty or saved["signature"] != self.fingerprint:
            raise ValueError("Training inputs differ")
        if saved["settings"] != asdict(self.study):
            raise ValueError("Training configuration differs")
        self.model.load_state_dict(saved["state"], strict=True)
        self.seed = saved["seed"]
        self.rate = saved["rate"]
        self.losses = saved["losses"]
        set_seed(self.seed)
        torch.random.set_rng_state(saved["torch_rng"])


def validation_loss(fit: Fitted, validation: Sample, study: Study) -> float:
    history = History.build(fit.model.basis, validation, study)
    risk = RiskSet.build(history.start, history.stop, history.status)
    with torch.no_grad():
        score = fit.model.scores(history.values)
        return float(risk.negative_log_likelihood(score))


@dataclass(frozen=True)
class Selection:
    chosen: float
    penalties: list[float]
    losses: list[list[float]]


def tune(development: Sequence[Course], clock: Clock, study: Study, variant: Variant) -> Selection:
    result = np.zeros((len(study.penalties), study.folds))
    distributed = torch.distributed.is_initialized()
    rank = torch.distributed.get_rank() if distributed else 0
    world = torch.distributed.get_world_size() if distributed else 1
    for j, (train, val) in enumerate(folds(development, study.folds, study.seed)):
        if j % world != rank:
            continue
        training = episodes(train, clock)
        testing = raw(episodes(val, clock), variant.fields(), study.days_per_month)
        for chain, sample in draws(training, study, variant.fields()):
            held = chain.complete(testing)
            for k, weight in enumerate(study.penalties):
                fit = Solver(sample, study, weight, variant).finish()
                result[k, j] += validation_loss(fit, held, study) / study.imputations
    if distributed:
        torch.distributed.all_reduce(torch.from_numpy(result))
    best = int(np.argmin(result.mean(axis=1)))
    return Selection(study.penalties[best], study.penalties, result.tolist())
