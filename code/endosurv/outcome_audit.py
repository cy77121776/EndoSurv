import math
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from . import Clock

Report = dict[str, Any]


@dataclass
class Agreement:
    counts: dict[str, int] = field(default_factory=dict)
    largest: dict[str, float] = field(default_factory=dict)

    def equal(self, label: str, left: float, right: float) -> None:
        if not math.isfinite(left) or not math.isfinite(right):
            raise ArithmeticError(f"Nonfinite {label}")
        error = abs(left - right)
        if not math.isclose(left, right, abs_tol=1e-9, rel_tol=1e-8):
            raise ArithmeticError(f"Failed numerical identity for {label}")
        self.counts[label] = self.counts.get(label, 0) + 1
        self.largest[label] = max(self.largest.get(label, 0.0), error)

    def probability(self, label: str, value: float) -> None:
        if not math.isfinite(value) or not -1e-9 <= value <= 1 + 1e-9:
            raise ArithmeticError(f"Invalid probability for {label}")
        self.counts[label] = self.counts.get(label, 0) + 1

    def results(self) -> Report:
        return {"checked": self.counts, "largest_absolute_difference": self.largest}


def reconcile_flow(report: Report, audit: Agreement) -> None:
    baseline = report["baseline"]
    totals = {"public": baseline["internal"]["n"] + baseline["development"]["n"]}
    for label in ("retrospective", "prospective"):
        if label in baseline:
            totals[label] = baseline[label]["n"]
    records = report["screening"]
    for layer, number in totals.items():
        screened = records[layer + ".screened"]
        excluded = sum(
            v
            for k, v in records.items()
            if k.startswith(layer + ".") and k not in (layer + ".screened", layer + ".included")
        )
        audit.equal("cohort_size", records[layer + ".included"], number)
        audit.equal("exclusion_partition", screened - excluded, number)
    for item in baseline.values():
        audit.equal("healing_denominator", item["healed"], item["n"] * item["healing_proportion"])
        if item["healed"]:
            audit.equal(
                "recurrence_denominator", item["recurrences"], item["healed"] * item["recurrence_proportion"]
            )
        for clock in Clock:
            source = item["endpoints"][clock.value]
            audit.equal(
                "followup_disposition", source["events"] + source["deaths"] + source["censored"], source["n"]
            )
            if clock == Clock.HEALING:
                audit.equal("healing_flow", source["events"], item["healed"])
                audit.equal("index_risk_set", source["n"], item["n"])
            else:
                audit.equal("recurrence_flow", source["events"], item["recurrences"])
                if source["n"] > item["healed"]:
                    raise ArithmeticError("Post-healing cohort exceeds documented healings")
        for values in item["predictors"].values():
            audit.equal("measured_or_missing", values["observed"] + values["missing"], item["n"])
            if "counts" in values:
                audit.equal("level_counts", sum(values["counts"]), values["observed"])


def reconcile_calibration(result: Report, n: int, audit: Agreement) -> None:
    bins = result["deciles"]
    audit.equal("calibration_population", sum(b["n"] for b in bins), n)
    previous = 0.0
    weighted_mean = []
    absolute = []
    for group in bins:
        if not previous - 1e-12 <= group["lower"] <= group["upper"]:
            raise ArithmeticError("Risk bins out of order")
        previous = group["upper"]
        audit.probability("decile_incidence", group["actual"])
        if not group["lower"] - 1e-12 <= group["predicted"] <= group["upper"] + 1e-12:
            raise ArithmeticError("Mean risk outside bin range")
        mass = group["n"] / n
        weighted_mean.append(mass * group["predicted"])
        absolute.append(abs(group["actual"] - group["predicted"]) * mass)
    audit.equal("calibration_mean", math.fsum(weighted_mean), result["predicted"])
    audit.equal("ece", math.fsum(absolute), result["ece"])
    difference = result["observed"] - result["predicted"]
    audit.equal("calibration_difference", difference, result["observed_minus_predicted"])


def reconcile_decision(row: Report, n: int, audit: Agreement) -> None:
    threshold = row["threshold"]
    odds = threshold / (1 - threshold)
    p = row["prevalence"]
    audit.equal("flag_count", row["flagged"], row["flagged_per_100"] * n / 100)
    audit.equal("universal_treatment", row["treat_all"], (p - threshold) / (1 - threshold))
    audit.equal("no_treatment", row["treat_none"], 0.0)
    if row["sensitivity"] is None or row["specificity"] is None:
        return
    true_positive = row["sensitivity"] * p
    false_positive = (1 - row["specificity"]) * (1 - p)
    true_negative = row["specificity"] * (1 - p)
    false_negative = p - true_positive
    audit.equal("decision_equation", row["benefit"], true_positive - false_positive * odds)
    if row["ppv"] is not None:
        audit.equal("positive_predictive_value", row["ppv"] * (true_positive + false_positive), true_positive)
    if row["npv"] is not None:
        audit.equal("negative_predictive_value", row["npv"] * (true_negative + false_negative), true_negative)


def reconcile_pool(values: Report, draws: int, audit: Agreement) -> None:
    if "estimate" not in values:
        if values.get("status") != "BLOCKED":
            raise ArithmeticError("Missing pooling status")
        return
    if min(values["within"], values["between"]) < 0:
        raise ArithmeticError("Negative variance component")
    if not values["lower"] <= values["estimate"] <= values["upper"]:
        raise ArithmeticError("Invalid pooled interval")
    additional = values["between"] / draws
    audit.equal(
        "multiple_imputation_variance", values["variance"], values["within"] + values["between"] + additional
    )


def methods(region: Report) -> Iterator[tuple[str, Report]]:
    for name, data in region.items():
        if isinstance(data, dict) and "patients" in data and "auc" in data:
            yield name, data


def reconcile_models(region: Report, dataset: Report, draws: int, audit: Agreement) -> None:
    for name, model in methods(region):
        audit.equal("locked_cohort_size", model["patients"], dataset["n"])
        audit.equal("locked_event_count", model["events"], dataset["events"])
        if model["antolini"] is not None:
            audit.probability("concordance", model["antolini"])
        for horizon, result in model["auc"].items():
            if "value" in result:
                audit.probability("time_auc", result["value"])
            reconcile_pool(model["rubin_auc"][horizon], draws, audit)
        for estimates in model["rubin_secondary"].values():
            reconcile_pool(estimates, draws, audit)
        for calibration in model["calibration"].values():
            reconcile_calibration(calibration, model["patients"], audit)
        contrast = region.get("rubin_contrasts", {}).get(name)
        if contrast:
            reference = region["endosurv"]["rubin_auc"]["12"]["estimate"]
            gain = contrast["auc_difference"]
            reconcile_pool(gain, draws, audit)
            audit.equal(
                "paired_auc_difference", reference - model["rubin_auc"]["12"]["estimate"], gain["estimate"]
            )
    for rows in region.get("decisions", {}).values():
        flagged = dataset["n"]
        last = 0.0
        for row in rows:
            if row["threshold"] <= last or row["flagged"] > flagged:
                raise ArithmeticError("Invalid decision threshold sequence")
            last = row["threshold"]
            flagged = row["flagged"]
            reconcile_decision(row, dataset["n"], audit)


def reconcile_tuning(training: Report, study: Report, audit: Agreement) -> None:
    selection = training["selection"]
    candidates = selection["penalties"]
    if len(candidates) != len(selection["losses"]):
        raise ArithmeticError("Missing tuning results")
    costs = []
    for row in selection["losses"]:
        audit.equal("patient_folds", len(row), study["folds"])
        costs.append(math.fsum(row) / len(row))
    selected = candidates.index(selection["chosen"])
    audit.equal("minimum_validation_loss", costs[selected], min(costs))
    audit.equal("imputation_count", len(training["objective_by_update"]), study["imputations"])
    for series in training["objective_by_update"]:
        audit.equal("update_count", len(series), study["iterations"])
        if any(a + 1e-10 < b for a, b in zip(series, series[1:])):
            raise ArithmeticError("Accepted loss increase")


def reconcile_ratings(ratings: Report, audit: Agreement) -> None:
    n = ratings["assessments_per_arm"]
    audit.equal("paired_matrix", n, ratings["readers"] * ratings["cases"])
    reconcile_decision(ratings["model"]["classification"], ratings["cases"], audit)
    arm = ratings["all"]
    for name in ("alone", "combined"):
        reconcile_decision(arm[name]["classification"], n, audit)
    for label in ("alone", "model"):
        reference = arm["alone"] if label == "alone" else ratings["model"]
        improvement = arm["combined"]["auc"]["value"] - reference["auc"]["value"]
        audit.equal("paired_reader_gain", improvement, arm["change"][label]["paired_delong"]["value"])
    revisions = ratings["revisions"]
    if revisions["can_revise"]:
        audit.equal(
            "revision_denominator", revisions["revised"], revisions["revision_rate"] * revisions["can_revise"]
        )
    if revisions["can_override"]:
        audit.equal(
            "override_denominator",
            revisions["overrode"],
            revisions["override_rate"] * revisions["can_override"],
        )


def inspect_results(report: Report) -> Report:
    audit = Agreement()
    reconcile_flow(report, audit)
    for clock in Clock:
        if clock.value not in report:
            continue
        endpoint = report[clock.value]
        reconcile_tuning(endpoint["training"], report["study"], audit)
        for name, baseline in report["baseline"].items():
            population = baseline["endpoints"][clock.value]
            if name == "development":
                audit.equal("fitting_cohort", population["n"], endpoint["training"]["subjects"])
                continue
            if population["n"]:
                reconcile_models(endpoint[name], population, report["study"]["imputations"], audit)
            if name in ("retrospective", "prospective"):
                sites = [v["endosurv"] for k, v in endpoint.items() if k.startswith(name + "_")]
                audit.equal("site_denominators", sum(s["patients"] for s in sites), population["n"])
                audit.equal("site_events", sum(s["events"] for s in sites), population["events"])
    if "crossover" in report:
        reconcile_ratings(report["crossover"], audit)
    if "operations" in report:
        archive = report["operations"]
        for name in ("n", "complete", "within_five_minutes", "visible"):
            total = sum(v[name] for site, v in archive.items() if site != "pooled")
            audit.equal("silent_register", total, archive["pooled"][name])
    return audit.results()
