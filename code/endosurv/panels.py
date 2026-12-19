import csv
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.figure import Figure

from . import Clock

Summary = dict[str, Any]
COHORTS = ("internal", "retrospective", "prospective")
COLOURS = {"internal": "#134864", "retrospective": "#B3541D", "prospective": "#16776A"}


def flatten(obj: Summary, prefix: str = "") -> Iterator[tuple[str, Any]]:
    for key, value in obj.items():
        field = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            yield from flatten(value, field)
        elif isinstance(value, (tuple, list)):
            for i, entry in enumerate(value):
                if isinstance(entry, dict):
                    yield from flatten(entry, f"{field}.{i+1}")
                else:
                    yield f"{field}.{i+1}", entry
        else:
            yield field, value


def table(path: Path, data: Iterable[Summary]) -> None:
    records = list(data)
    if not records:
        return
    names = list(dict.fromkeys(key for record in records for key in record))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=names)
        writer.writeheader()
        writer.writerows(records)


def baseline_rows(source: Summary) -> Iterator[Summary]:
    cohorts = source["baseline"]
    values = {layer: dict(flatten(data)) for layer, data in cohorts.items()}
    fields = dict.fromkeys(name for row in values.values() for name in row)
    for field in fields:
        yield {"measure": field, **{label: row.get(field) for label, row in values.items()}}


def model_rows(source: Summary, layer: str) -> Iterator[Summary]:
    for clock in Clock:
        endpoint = source.get(clock.value, {})
        for region, models in endpoint.items():
            if not (region == layer or region.startswith(layer + "_")):
                continue
            for method, results in models.items():
                if "antolini" not in results:
                    continue
                calibration = results["calibration"].get("12", {})
                pooled = results["rubin_auc"].get("12", {})
                auc24 = results["rubin_auc"].get("24", {})
                yield {
                    "population": region,
                    "outcome": clock.value,
                    "model": method,
                    "n": results["patients"],
                    "events": results["events"],
                    "antolini": results["antolini"],
                    "auc_12": pooled.get("estimate"),
                    "lower": pooled.get("lower"),
                    "upper": pooled.get("upper"),
                    "auc_24": auc24.get("estimate"),
                    "brier_12": results.get("brier_12"),
                    "slope": calibration.get("slope"),
                    "ece": calibration.get("ece"),
                    "observed_minus_predicted": calibration.get("observed_minus_predicted"),
                    "status": pooled.get("status"),
                }


def human_rows(study: Summary) -> Iterator[Summary]:
    for group in ("all", "trainee", "consultant"):
        if group not in study:
            continue
        for arm in ("alone", "combined", "model"):
            if arm == "model" and group != "all":
                continue
            values = study["model"] if arm == "model" else study[group][arm]
            yield {"reader_group": group, "arm": arm, **dict(flatten(values))}


def term_rows(source: Summary) -> Iterator[Summary]:
    for clock in Clock:
        panel = source.get(clock.value, {}).get("explanations", {})
        terms = panel.get("stability", {}).get("contrasts", {})
        for name, values in terms.items():
            yield {"endpoint": clock.value, "feature": name, **values}


def stratum_rows(source: Summary) -> Iterator[Summary]:
    panel = source.get("recurrence", {}).get("explanations", {})
    for layer, points in panel.get("engineering_points", {}).items():
        for label, values in points.items():
            if label != "auc":
                yield {"cohort": layer, "points": label, **values, "auc": points.get("auc", {}).get("value")}


def save(figure: Figure, folder: Path, name: str) -> None:
    for axis in figure.axes:
        axis.spines["top"].set_visible(False)
        axis.tick_params(labelsize=9)
    figure.savefig(folder / f"{name}.png", dpi=180, metadata={"Software": None}, bbox_inches="tight")
    figure.clear()


def accrual(source: Summary, folder: Path) -> None:
    layers = source["baseline"]
    fig = Figure(figsize=(8, 4.5), layout="constrained")
    ax = fig.subplots()
    positions = np.arange(len(layers))
    sizes = [s["n"] for s in layers.values()]
    bars = ax.bar(positions, sizes, color="#DBE7ED", width=0.65)
    ax.bar_label(bars, padding=3)
    ax.set_ylabel("Patients")
    ax.set_ylim(0, max(sizes) * 1.23)
    ax.set_xticks(positions, [s.capitalize() for s in layers])
    right = ax.twinx()
    for name, label, marker, colour in (
        ("healing_proportion", "Healed", "o", "#134864"),
        ("recurrence_proportion", "Recurrence among healed", "D", "#B3541D"),
    ):
        values = [np.nan if d[name] is None else 100 * d[name] for d in layers.values()]
        right.plot(positions, values, linestyle="none", marker=marker, color=colour, label=label)
    right.set_ylim(0, 110)
    right.set_ylabel("Proportion (%)")
    right.legend(frameon=False, loc="upper center", ncols=2)
    save(fig, folder, "figure_1_accrual")


def calibration_plot(endpoint: Summary, folder: Path) -> None:
    fig = Figure(figsize=(5.8, 5.2), layout="constrained")
    ax = fig.subplots()
    ax.plot([0, 1], [0, 1], color="#8E999E", linestyle="--", linewidth=1)
    highest = 0.1
    plotted = False
    for layer in COHORTS:
        if layer not in endpoint:
            continue
        metrics = endpoint[layer]["endosurv"]["calibration"]
        if "12" not in metrics:
            continue
        bins = metrics["12"]["deciles"]
        x = [item["predicted"] for item in bins]
        y = [item["actual"] for item in bins]
        highest = max(highest, max(x), max(y))
        ax.plot(x, y, marker="o", markersize=4, label=layer.capitalize(), color=COLOURS[layer])
        plotted = True
    if not plotted:
        return
    limit = min(1.0, highest * 1.1)
    ax.set(
        xlim=(0, limit),
        ylim=(0, limit),
        xlabel="Mean predicted recurrence at 12 months",
        ylabel="Observed cumulative incidence",
    )
    ax.legend(frameon=False)
    save(fig, folder, "figure_2_calibration")


def decisions_plot(endpoint: Summary, folder: Path) -> None:
    available = [name for name in ("internal", "prospective") if "decisions" in endpoint.get(name, {})]
    if not available:
        return
    figure = Figure(figsize=(5 * len(available), 4.4), layout="constrained")
    axes = figure.subplots(1, len(available), squeeze=False)[0]
    for axis, layer in zip(axes, available, strict=True):
        data = endpoint[layer]["decisions"]
        for method, values in data.items():
            label = "ENDOSURV" if method == "endosurv" else "Clinical Cox"
            axis.plot([x["threshold"] for x in values], [x["benefit"] for x in values], label=label)
        base = data["endosurv"]
        axis.plot(
            [x["threshold"] for x in base],
            [x["treat_all"] for x in base],
            "--",
            color="#777777",
            label="Treat all",
        )
        axis.axhline(0, color="#9B9B9B", linewidth=1, label="Treat none")
        axis.set(xlabel="Threshold probability", ylabel="Net benefit", title=layer.capitalize())
        axis.legend(frameon=False, fontsize=8)
    save(figure, folder, "figure_3_decisions")


def incidence_plot(source: Summary, folder: Path) -> None:
    fig = Figure(figsize=(9.5, 4.3), layout="constrained")
    axes = fig.subplots(1, 2)
    for axis, name_clock in zip(axes, Clock, strict=True):
        clock = Clock(name_clock)
        for label, group in source["diameter"][clock.value].items():
            x = [0, *group["time"]]
            y = [0, *group["incidence"]]
            name = "Below 10 mm" if label == "under_10" else "10 mm or larger"
            axis.step(x, y, where="post", label=name)
        origin = "index endoscopy" if clock == Clock.HEALING else "documented healing"
        axis.set(xlabel=f"Months from {origin}", ylabel=f"Cumulative {clock.value}", ylim=(0, 1))
        if axis.lines:
            axis.legend(frameon=False)
    save(fig, folder, "figure_4_diameter")


def render(source: Summary, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    table(folder / "table_1.csv", baseline_rows(source))
    for number, cohort in enumerate(COHORTS, start=2):
        table(folder / f"table_{number}.csv", model_rows(source, cohort))
    if "operations" in source:
        table(
            folder / "table_4_operations.csv",
            ({"centre": site, **dict(flatten(values))} for site, values in source["operations"].items()),
        )
    if "crossover" in source:
        table(folder / "table_5.csv", human_rows(source["crossover"]))
    table(folder / "table_6_contrasts.csv", term_rows(source))
    table(folder / "table_6_engineering_strata.csv", stratum_rows(source))
    accrual(source, folder)
    incidence_plot(source, folder)
    if "recurrence" in source:
        calibration_plot(source["recurrence"], folder)
        decisions_plot(source["recurrence"], folder)
