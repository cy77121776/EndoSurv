from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from . import Clock
from .benchmarks import Comparator, benchmark
from .calibration import performance
from .decisions import comparisons, decision_curve, operating_point
from .diagnostics import (
    fine_gray,
    interaction_gain,
    mask_fields,
    schoenfeld,
    stress_conditions,
    subgroup_results,
)
from .discrimination import Binary, delong, estimable
from .explanations import bootstrap_stability, explanation, points_analysis
from .fit import Fitted, Selection, Solver, tune
from .impute import Array, Chain, Sample, draws, raw, rubin
from .incidence import Curve, combine
from .likelihood_audit import inspect_fit
from .protocol import Study
from .records import Course, Episode, episodes
from .shapes import Variant
from .uncertainty import paired_imputations, pooled_secondary, transport_differences


@dataclass(frozen=True)
class Development:
    clock: Clock
    selection: Selection
    fits: list[Fitted]
    samples: list[Sample]
    chains: list[Chain]
    study: Study
    variant: Variant

    def apply(self, patients: Sequence[Episode]) -> list[Sample]:
        training_keys = {item.course.key for item in self.samples[0].patients}
        if any(p.course.key in training_keys for p in patients):
            raise ValueError("Repeated development patient in evaluation")
        if any(p.clock != self.clock for p in patients):
            raise ValueError("Incompatible assessment clock")
        incomplete = raw(patients, self.variant.fields(), self.study.days_per_month)
        return [chain.complete(incomplete) for chain in self.chains]

    def curves(self, test: list[Sample]) -> list[Curve]:
        return [fit.assess(sample) for fit, sample in zip(self.fits, test, strict=True)]

    def details(self) -> dict[str, Any]:
        losses = [f.losses for f in self.fits]
        return {
            "selection": asdict(self.selection),
            "objective_by_update": losses,
            "independent_likelihood_audits": [
                asdict(inspect_fit(fit, sample, self.study))
                for fit, sample in zip(self.fits, self.samples, strict=True)
            ],
            "subjects": len(self.samples[0].patients),
            "fields": self.variant.fields(),
            "effective_parameters": [
                sum(int(torch.count_nonzero(p)) for p in f.model.parameters()) for f in self.fits
            ],
        }

    def stress(self, people: Sequence[Course]) -> dict[str, Any]:
        episodes_test = episodes(people, self.clock)
        output = {}
        for name, (fields, share) in stress_conditions().items():
            altered = mask_fields(episodes_test, fields, share, self.study.seed)
            draws_test = self.apply(altered)
            curves = self.curves(draws_test)
            output[name] = pooled_auc(draws_test[0], curves, 12)
        return output


def train_endpoint(
    people: Sequence[Course],
    clock: Clock,
    study: Study,
    variant: Variant,
    store: Path | None = None,
    resume: bool = False,
) -> Development:
    selected = tune(people, clock, study, variant)
    training = episodes(people, clock)
    fits = []
    samples = []
    chains = []
    lead = not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0
    for j, (chain, sample) in enumerate(draws(training, study, variant.fields())):
        solver = Solver(sample, study, selected.chosen, variant)
        if store is not None:
            file = store / variant.value / clock.value / f"draw_{j+1:02d}.pt"
            if resume and file.is_file():
                solver.restore(file)
            while len(solver.losses) < study.iterations:
                solver.step()
                if lead and len(solver.losses) % 20 == 0:
                    solver.save(file)
            if lead:
                solver.save(file)
        fits.append(solver.finish())
        samples.append(sample)
        chains.append(chain)
    return Development(clock, selected, fits, samples, chains, study, variant)


def pooled_auc(sample: Sample, curves: list[Curve], horizon: float) -> dict[str, Any]:
    binary = Binary.horizon(sample.times, sample.status, horizon)
    if not estimable(binary) or sample.times.max() < horizon:
        return {"status": "BLOCKED", "reason": "Insufficient horizon support or outcome groups"}
    estimates = [delong(binary, np.clip(c.at(horizon), 0, 1)) for c in curves]
    pooled = rubin([x.value for x in estimates], [x.variance for x in estimates])
    return asdict(pooled)


def performance_pool(sample: Sample, curves: list[Curve], study: Study, prospective: bool) -> dict[str, Any]:
    result = performance(sample, combine(curves), study, prospective)
    result["rubin_secondary"] = pooled_secondary(sample, curves, study.threshold)
    result["rubin_auc"] = {
        str(h): pooled_auc(sample, curves, h) for h in study.auc_months if not prospective or h == 12
    }
    return result


def auxiliary_models(
    development: Development, test: list[Sample], subdistribution: bool
) -> dict[str, list[Curve]]:
    results: dict[str, list[Curve]] = {}
    for method in Comparator:
        output = []
        if method in (Comparator.CLINICAL, Comparator.ENDOSCOPY):
            fields = method.fields()
            assessment = raw(test[0].patients, fields, development.study.days_per_month)
            for chain, training in draws(development.samples[0].patients, development.study, fields):
                output.append(benchmark(training, chain.complete(assessment), method, development.study))
        else:
            for train, hold in zip(development.samples, test, strict=True):
                output.append(benchmark(train, hold, method, development.study))
        results[method.value] = output
    if subdistribution:
        results["fine_gray"] = [
            fine_gray(train, hold, development.study)
            for train, hold in zip(development.samples, test, strict=True)
        ]
    return results


def regions(sample: Sample) -> dict[str, list[int]]:
    partitions: dict[str, list[int]] = {}
    for j, patient in enumerate(sample.patients):
        cohort = patient.course.layer
        if cohort == "public":
            partitions.setdefault("internal", []).append(j)
        else:
            partitions.setdefault(cohort, []).append(j)
            partitions.setdefault(cohort + "_" + patient.course.centre, []).append(j)
    return partitions


def aggregate_results(
    development: Development,
    test: list[Sample],
    main: list[Curve],
    others: dict[str, list[Curve]],
    subset: str,
    indices: list[int],
) -> dict[str, Any]:
    study = development.study
    prospective = subset.startswith("prospective")
    reference = test[0].subset(indices)
    local = [c.take(indices) for c in main]
    summary = performance_pool(reference, local, study, prospective)
    results: dict[str, Any] = {"endosurv": summary}
    binary = Binary.horizon(reference.times, reference.status, 12)
    assessable = estimable(binary) and reference.times.max() >= 12
    local_risk = np.clip(np.mean([curve.at(12) for curve in local], axis=0), 0.0, 1.0)
    others_risk: dict[str, Array] = {}
    for name, curves in others.items():
        if "_" in subset or (prospective and name not in {m.value for m in Comparator if m.prospective()}):
            continue
        if name == "fine_gray" and subset != "internal":
            continue
        comparator = [c.take(indices) for c in curves]
        results[name] = performance_pool(reference, comparator, study, prospective)
        if assessable:
            results.setdefault("rubin_contrasts", {})[name] = paired_imputations(
                binary, local, comparator, study.target_auc, study.meaningful_difference
            )
        others_risk[name] = np.clip(np.mean([curve.at(12) for curve in comparator], axis=0), 0.0, 1.0)
    if assessable and others_risk:
        results["contrasts"] = comparisons(binary, local_risk, others_risk, study)
    if development.clock != Clock.RECURRENCE:
        return results
    if assessable:
        results["operating"] = asdict(operating_point(binary, local_risk, study.threshold))
        results["decisions"] = {"endosurv": decision_curve(binary, local_risk)}
        if "clinical_cox" in others_risk:
            results["decisions"]["clinical_cox"] = decision_curve(binary, others_risk["clinical_cox"])
    if subset == "internal" and development.variant == Variant.FULL:
        results["subgroups"] = subgroup_results(reference, local_risk, others_risk.get("clinical_cox"))
    return results


def explanation_analysis(
    development: Development, test: list[Sample], groups: dict[str, list[int]], stability: bool
) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    internal = [sample.subset(groups["internal"]) for sample in test]
    matches = zip(development.fits, internal, strict=True)
    summary["decomposition_by_draw"] = [explanation(fit, sample) for fit, sample in matches]
    if stability:
        summary["stability"] = bootstrap_stability(
            development.fits, development.samples, internal, development.study
        )
    if development.clock == Clock.RECURRENCE:
        scores = {}
        for key in ("internal", "retrospective", "prospective"):
            if key in groups:
                local = [s.subset(groups[key]) for s in test]
                scores[key] = points_analysis(development.fits, local)
        summary["engineering_points"] = scores
    return summary


def development_diagnostics(development: Development) -> tuple[dict[str, Any], list[float]]:
    checks = []
    gains = []
    for fit, sample in zip(development.fits, development.samples, strict=True):
        checks.append(schoenfeld(fit, sample, development.study))
        gains.append(interaction_gain(fit, sample, development.study))
    return {"schoenfeld_by_draw": checks, "interaction_gains": gains}, gains


def evaluate_locked(
    development: Development, holdout: Sequence[Course], comparators: bool, stability: bool, sensitivity: bool
) -> dict[str, Any]:
    held = episodes(holdout, development.clock)
    test = development.apply(held)
    groups = regions(test[0])
    main = development.curves(test)
    others = auxiliary_models(development, test, sensitivity) if comparators else {}
    result: dict[str, Any] = {"training": development.details()}
    for name, indices in groups.items():
        result[name] = aggregate_results(development, test, main, others, name, indices)
    if "internal" in groups and development.variant == Variant.FULL:
        result["transport"] = {
            layer: transport_differences(result["internal"], result[layer])
            for layer in ("retrospective", "prospective")
            if layer in result
        }
        result["explanations"] = explanation_analysis(development, test, groups, stability)
    return result
