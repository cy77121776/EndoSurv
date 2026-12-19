import argparse
import json
import logging
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from . import Clock
from .analysis import development_diagnostics, evaluate_locked, pooled_auc, train_endpoint
from .archive import reviewed_points, silent_study
from .crossover import crossover, read_pairs
from .design_review import design_review
from .diagnostics import joint_interaction, sensitivity_cohorts
from .intake import inventory_hosp, review_tables
from .link import link_public
from .outcome_audit import inspect_results
from .partition import split
from .protocol import Study, set_seed, settings
from .records import Course, episodes, read_study
from .shapes import Variant
from .summaries import describe, diameter_curves, operation

log = logging.getLogger("endosurv")


@dataclass(frozen=True)
class Cohorts:
    development: list[Course]
    internal: list[Course]
    retrospective: list[Course]
    prospective: list[Course]
    flow: dict[str, int]

    @classmethod
    def read(
        cls, folder: Path, study: Study, *, retrospective: Path | None = None, prospective: Path | None = None
    ) -> "Cohorts":
        separate = retrospective is not None or prospective is not None
        registered: set[str] = set()
        all_people, flow = read_study(
            folder, study, expected_layer="public" if separate else None, registered=registered
        )
        for layer, location in (("retrospective", retrospective), ("prospective", prospective)):
            if location is not None:
                extra, counts = read_study(location, study, expected_layer=layer, registered=registered)
                all_people.extend(extra)
                flow.update(counts)
        public = [p for p in all_people if p.layer == "public"]
        train, test = split(public, study.development_fraction, study.seed)
        external = [p for p in all_people if p.layer == "retrospective"]
        silent = [p for p in all_people if p.layer == "prospective"]
        return cls(train, test, external, silent, flow)

    def validation(self) -> list[Course]:
        return self.internal + self.retrospective + self.prospective

    def baseline(self, study: Study) -> dict[str, Any]:
        result = {}
        for name in ("development", "internal", "retrospective", "prospective"):
            people = getattr(self, name)
            if people:
                result[name] = describe(people, study)
        return result


def write_result(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, indent=2, allow_nan=False, ensure_ascii=False)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(payload + "\n")
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def ablations(cohorts: Cohorts, study: Study, store: Path, resume: bool) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for variant in Variant:
        if variant == Variant.FULL:
            continue
        endpoints = {}
        for clock in Clock:
            development = train_endpoint(cohorts.development, clock, study, variant, store, resume)
            test = development.apply(episodes(cohorts.internal, clock))
            curves = development.curves(test)
            endpoints[clock.value] = {
                "selection": asdict(development.selection),
                "auc_12": pooled_auc(test[0], curves, 12),
            }
        results[variant.value] = endpoints
    return results


def sensitivity_analysis(cohorts: Cohorts, study: Study) -> dict[str, Any]:
    development = sensitivity_cohorts(cohorts.development)
    internal = sensitivity_cohorts(cohorts.internal)
    results: dict[str, Any] = {}
    for label, subjects in development.items():
        endpoints = {}
        for clock in Clock:
            trained = train_endpoint(subjects, clock, study, Variant.FULL)
            sample = trained.apply(episodes(internal[label], clock))
            assessments = trained.curves(sample)
            endpoints[clock.value] = {
                "training_n": len(trained.samples[0].times),
                "test_n": len(sample[0].times),
                "auc_12": pooled_auc(sample[0], assessments, 12),
            }
        results[label] = endpoints
    results["unnamed_four"] = {
        "status": "BLOCKED",
        "reason": "No definitions in sections 2.7, 3.6 or Discussion",
    }
    return results


def is_leader() -> bool:
    return not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0


def conduct(
    folder: Path,
    destination: Path,
    study: Study,
    mode: str,
    resume: bool = False,
    *,
    retrospective: Path | None = None,
    prospective: Path | None = None,
) -> dict[str, Any]:
    if mode not in ("main", "all", "ablations", "sensitivity", "cohorts"):
        raise ValueError("Unrecognized analysis")
    set_seed(study.seed)
    cohorts = Cohorts.read(folder, study, retrospective=retrospective, prospective=prospective)
    summary: dict[str, Any] = {
        "study": asdict(study),
        "mode": mode,
        "screening": cohorts.flow,
        "baseline": cohorts.baseline(study),
        "design_review": design_review(cohorts.development, cohorts.validation(), study),
        "diameter": diameter_curves(cohorts.internal, study),
    }
    storage = destination / "fits"
    if mode in ("main", "all", "sensitivity"):
        gains = {}
        for clock in Clock:
            log.info("Fitting %s with patient-stratified folds", clock.value)
            fitted = train_endpoint(cohorts.development, clock, study, Variant.FULL, storage, resume)
            if not is_leader():
                continue
            if mode in ("main", "all"):
                evaluations = evaluate_locked(
                    fitted, cohorts.validation(), True, mode == "all", mode == "all"
                )
                diagnostics, gains[clock] = development_diagnostics(fitted)
                evaluations["diagnostics"] = diagnostics
                summary[clock.value] = evaluations
            if mode in ("sensitivity", "all"):
                summary.setdefault("missingness", {})[clock.value] = fitted.stress(cohorts.internal)
                if mode == "sensitivity":
                    auxiliary = evaluate_locked(fitted, cohorts.internal, True, False, True)
                    summary.setdefault("fine_gray", {})[clock.value] = auxiliary["internal"]["fine_gray"]
        if gains:
            summary["joint_interaction"] = joint_interaction(gains)
    if mode in ("ablations", "all"):
        summary["ablations"] = ablations(cohorts, study, storage, resume)
    if mode in ("sensitivity", "all"):
        summary["exclusions"] = sensitivity_analysis(cohorts, study)
    if is_leader():
        silent_folder = prospective or folder
        operations = silent_folder / "operations.csv"
        ratings = folder / "ratings.csv"
        if operations.exists():
            summary["operations"] = operation(operations, cohorts.prospective)
        if (silent_folder / "silent_risks.csv").exists():
            summary["archived_silent"] = silent_study(silent_folder, cohorts.prospective, study)
        if (folder / "reviewed_points.csv").exists():
            summary["reviewed_points"] = reviewed_points(
                folder / "reviewed_points.csv", cohorts.validation(), study
            )
        if ratings.exists():
            summary["crossover"] = crossover(read_pairs(ratings), study)
        summary["reconciliation"] = inspect_results(summary)
        write_result(destination / (mode + ".json"), summary)
    return summary


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(prog="endosurv")
    commands = cli.add_subparsers(dest="command", required=True)
    audit = commands.add_parser("inventory")
    audit.add_argument("hosp", type=Path)
    screen = commands.add_parser("screen")
    screen.add_argument("hosp", type=Path)
    screen.add_argument("note", type=Path)
    screen.add_argument("review", type=Path)
    link = commands.add_parser("link")
    link.add_argument("hosp", type=Path)
    link.add_argument("note", type=Path)
    link.add_argument("review", type=Path)
    link.add_argument("output", type=Path)
    analyse = commands.add_parser("study")
    analyse.add_argument("input", type=Path)
    analyse.add_argument("output", type=Path)
    analyse.add_argument(
        "--mode", choices=["main", "all", "cohorts", "ablations", "sensitivity"], default="main"
    )
    analyse.add_argument("--retrospective", type=Path)
    analyse.add_argument("--prospective", type=Path)
    analyse.add_argument("--set", action="append", default=[])
    analyse.add_argument("--resume", action="store_true")
    tables = commands.add_parser("tables")
    tables.add_argument("source", type=Path)
    tables.add_argument("destination", type=Path)
    readers = commands.add_parser("readers")
    readers.add_argument("source", type=Path)
    readers.add_argument("destination", type=Path)
    return cli


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parser().parse_args()
    if args.command == "inventory":
        log.info("%s", json.dumps(inventory_hosp(args.hosp), sort_keys=True))
    elif args.command == "screen":
        log.info("%s", json.dumps(review_tables(args.hosp, args.note, args.review), sort_keys=True))
    elif args.command == "tables":
        from .panels import render

        render(json.loads(args.source.read_text()), args.destination)
    elif args.command == "readers":
        result = crossover(read_pairs(args.source), settings())
        write_result(args.destination, result)
    elif args.command == "link":
        counts = link_public(args.hosp, args.note, args.review, args.output)
        log.info("Linked %d reviewed records and %d procedures", counts["reviewed"], counts["endoscopies"])
    else:
        parallel = int(os.environ.get("WORLD_SIZE", "1")) > 1
        if parallel:
            torch.distributed.init_process_group("gloo")
        try:
            conduct(
                args.input,
                args.output,
                settings(args.set),
                args.mode,
                args.resume,
                retrospective=args.retrospective,
                prospective=args.prospective,
            )
        finally:
            if parallel:
                torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
