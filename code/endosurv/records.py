import csv
import gzip
import json
import math
from collections import Counter, defaultdict
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

from . import Clock, Status
from .abstraction import CLINICAL, TREATMENT, checked, crater, duodenal, extract, healed, symptomatic
from .exposures import Change, at_origin, pdc_history, schedule
from .protocol import Study

Row = dict[str, str]


def table_path(path: Path) -> Path:
    if path.suffix == ".gz":
        return path
    compressed = path.with_suffix(path.suffix + ".gz")
    if path.exists():
        return path
    return compressed if compressed.exists() else path


def rows(
    path: Path, required: Sequence[str], *, restrict: Mapping[str, Collection[str]] | None = None
) -> Iterator[Row]:
    path = table_path(path)
    stream: TextIO
    if path.suffix == ".gz":
        stream = gzip.open(path, "rt", encoding="utf-8-sig", newline="")
    else:
        stream = path.open(encoding="utf-8-sig", newline="")
    with stream:
        reader = csv.reader(stream, strict=True)
        fields = next(reader, [])
        filters = restrict or {}
        missing = (set(required) | set(filters)) - set(fields)
        if not fields or len(set(fields)) != len(fields) or missing:
            raise ValueError(f"Missing or duplicate columns in {path.name} {sorted(missing)}")
        checks = [(fields.index(field), accepted) for field, accepted in filters.items()]
        previous = csv.field_size_limit()
        if "text" in fields:
            csv.field_size_limit(max(previous, 32 * 1024 * 1024))
        try:
            for values in reader:
                if not values:
                    continue
                if len(values) != len(fields):
                    raise ValueError(f"Malformed row {reader.line_num} in {path.name}")
                if checks and any(values[j].strip() not in accepted for j, accepted in checks):
                    continue
                yield {k: v if k == "text" else v.strip() for k, v in zip(fields, values, strict=True)}
        finally:
            if "text" in fields:
                csv.field_size_limit(previous)


def flag(value: str) -> bool:
    if value not in ("0", "1"):
        raise ValueError("Expected a documented binary flag")
    return value == "1"


def value_of(row: Row, key: str) -> float:
    value = row[key]
    if not value or value == "NA":
        return math.nan
    return checked(key, float(value))


@dataclass(frozen=True)
class Scope:
    day: int
    site: str
    text: str


@dataclass(frozen=True)
class Course:
    key: str
    layer: str
    centre: str
    era: str
    findings: dict[str, float]
    changes: tuple[Change, ...]
    last: int
    death: int | None
    healing: int | None
    recurrence: int | None

    @property
    def end(self) -> int:
        if self.death is None:
            return self.last
        return min(self.death, self.last)

    @property
    def state(self) -> str:
        if self.recurrence is not None:
            return "recurrence"
        if self.healing is not None:
            return "healing"
        return "death" if self.death == self.end else "censored"


@dataclass(frozen=True)
class Episode:
    course: Course
    clock: Clock
    days: int
    status: Status
    initial: dict[str, float]
    updates: tuple[Change, ...]

    def auxiliary(self) -> list[float]:
        person = self.course
        return [
            float(self.status == Status.EVENT),
            float(self.status == Status.DEATH),
            math.log1p(self.days),
            math.log1p(person.end),
            float(person.healing is not None),
            float(person.recurrence is not None),
        ]


def episodes(cohort: Sequence[Course], clock: Clock) -> list[Episode]:
    result = []
    for person in cohort:
        if clock == Clock.HEALING:
            origin = 0
            outcome = person.healing
        else:
            if person.healing is None or person.healing >= person.end:
                continue
            origin = person.healing
            outcome = person.recurrence
        stop = person.end if outcome is None else outcome
        event = Status.DEATH if stop == person.death else Status.CENSORED
        if outcome is not None:
            event = Status.EVENT
        if stop <= origin or stop > person.end:
            raise ValueError("Invalid endpoint order")
        current = at_origin(person.findings, person.changes, origin)
        updates = tuple(
            Change(x.day - origin, x.field, x.value) for x in person.changes if origin < x.day < stop
        )
        result.append(Episode(person, clock, stop - origin, event, current, updates))
    return result


def ascertain(scopes: Sequence[Scope], site: str, end: int) -> tuple[int | None, int | None]:
    first = None
    recurrent = None
    for scope in sorted(scopes, key=lambda visit: visit.day):
        if not 0 < scope.day <= end or scope.site != site:
            continue
        if first is None and healed(scope.text):
            first = scope.day
        elif first is not None and scope.day > first and crater(scope.text):
            recurrent = scope.day
            break
    return first, recurrent


EXCLUSIONS = ("perforation", "obstruction", "surgery", "malignancy", "zes")
REQUIRED = (
    "key",
    "layer",
    "centre",
    "era",
    "codes",
    "presentation",
    "last",
    "death",
    "pdc_observed",
    *EXCLUSIONS,
    *CLINICAL,
    *TREATMENT[0:1],
    *TREATMENT[2:],
)


def screen(
    row: Row, scopes: list[Scope], changes: list[Change], fills: list[tuple[int, int]], study: Study
) -> Course | str:
    layer = row["layer"]
    if layer not in ("public", "retrospective", "prospective"):
        raise ValueError("Unknown cohort")
    if layer == "public" and row["era"] not in ("2008-2016", "2017-2022"):
        raise ValueError("Public calendar era must be adjudicated")
    if layer != "public" and row["centre"] not in ("A", "B", "C"):
        raise ValueError("Invalid validation centre")
    if not duodenal(row["codes"]):
        return "diagnosis"
    age = value_of(row, "age")
    if math.isnan(age) or age < 18:
        return "age"
    if not row["presentation"] or row["presentation"] == "NA":
        raise ValueError("Review the index presentation before assigning symptom status")
    if symptomatic(row["presentation"]):
        return "symptoms"
    baseline = [s for s in scopes if s.day == 0 and s.site and crater(s.text)]
    if not baseline:
        return "index"
    if len(baseline) > 1:
        raise ValueError("Adjudicate the index lesion before cohort assembly")
    index = baseline[0]
    if symptomatic(index.text):
        return "symptoms"
    if any(flag(row[x]) for x in EXCLUSIONS[:3]):
        return "complicated_or_surgery"
    if any(flag(row[x]) for x in EXCLUSIONS[3:]):
        return "malignancy_or_zes"
    last = int(row["last"])
    death = int(row["death"]) if row["death"] else None
    if last < 0 or (death is not None and death <= 0):
        raise ValueError("Invalid follow-up or death day")
    end = min(last, death) if death is not None else last
    healing, recurrence = ascertain(scopes, index.site, end)
    if end < 30 and healing is None:
        return "short_followup"
    features = extract(index.text)
    for name in (*CLINICAL, *TREATMENT):
        features[name] = math.nan if name == "pdc" else value_of(row, name)
    if flag(row["pdc_observed"]):
        if any(c.field == "pdc" for c in changes):
            raise ValueError("Use either reviewed PDC or dispensing intervals, never both")
        changes = [*changes, *pdc_history(fills, end, study.pdc_days)]
    elif fills:
        raise ValueError("Dispensing records conflict with unobserved coverage")
    return Course(
        row["key"],
        layer,
        row["centre"],
        row["era"],
        features,
        schedule(changes),
        last,
        death,
        healing,
        recurrence,
    )


def read_study(
    folder: Path, study: Study, *, expected_layer: str | None = None, registered: set[str] | None = None
) -> tuple[list[Course], dict[str, int]]:
    visits: dict[str, list[Scope]] = defaultdict(list)
    treatments: dict[str, list[Change]] = defaultdict(list)
    coverage: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for row in rows(folder / "endoscopies.csv", ("key", "day", "site", "text")):
        visits[row["key"]].append(Scope(int(row["day"]), row["site"], row["text"]))
    for row in rows(folder / "changes.csv", ("key", "day", "field", "value")):
        update = Change(int(row["day"]), row["field"], float(row["value"]))
        treatments[row["key"]].append(update)
    for row in rows(folder / "dispensing.csv", ("key", "start", "stop")):
        coverage[row["key"]].append((int(row["start"]), int(row["stop"])))
    patients = []
    keys: set[str] = set() if registered is None else registered
    counts: Counter[str] = Counter()
    for row in rows(folder / "encounters.csv", REQUIRED):
        key = row["key"]
        if not key or key in keys:
            raise ValueError("Require one unique key per index encounter and patient")
        keys.add(key)
        layer = row["layer"]
        if expected_layer is not None and layer != expected_layer:
            raise ValueError(f"Unexpected layer in {expected_layer} input")
        counts[layer + ".screened"] += 1
        item = screen(row, visits.pop(key, []), treatments.pop(key, []), coverage.pop(key, []), study)
        if isinstance(item, str):
            counts[layer + "." + item] += 1
        else:
            patients.append(item)
            counts[layer + ".included"] += 1
    if visits or treatments or coverage:
        raise ValueError("Unlinked rows in clinical input")
    linked = folder / "linkage_counts.json"
    if linked.is_file():
        audit = json.loads(linked.read_text())
        raw, selected = audit["coded_admissions"], audit["selected_indices"]
        if type(raw) is not int or type(selected) is not int or not 0 < selected <= raw:
            raise ValueError("Invalid linkage counts")
        if counts["public.screened"] != selected:
            raise ValueError("Cohort differs from the linked admission register")
        if raw > selected:
            counts["public.not_selected_in_review"] = raw - selected
            counts["public.screened"] = raw
    if expected_layer is not None and not patients:
        raise ValueError(f"No eligible subjects in {expected_layer} input")
    return patients, dict(counts)
