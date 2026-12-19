import math
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

from .abstraction import LABS, checked
from .records import Row, rows, table_path


def available(folder: Path, table: str) -> bool:
    return table_path(folder / (table + ".csv")).is_file()


def source_folder(root: Path, domain: str) -> Path:
    project, version, probe = {
        "hosp": ("mimiciv", "3.1", "patients"),
        "note": ("mimic-iv-note", "2.2", "discharge"),
    }[domain]
    options = (root, root / domain, root / version / domain, root / project / version / domain)
    matches = [folder for folder in options if available(folder, probe)]
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one {domain} directory containing {probe}.csv or its gzip equivalent"
        )
    return matches[0]


@dataclass(frozen=True)
class Window:
    admission: str
    start: datetime
    before: datetime

    @classmethod
    def reviewed(cls, hadm_id: str, admitted: datetime, day: date, clock: str) -> "Window":
        cutoff = datetime.fromisoformat(clock) if clock else datetime.combine(day, datetime.min.time())
        if cutoff.date() != day or cutoff.tzinfo is not None:
            raise ValueError("Index time must be a local timestamp on the reviewed index date")
        if clock and cutoff < admitted:
            raise ValueError("Index timestamp precedes admission")
        return cls(hadm_id, admitted, cutoff)


@dataclass(frozen=True)
class TestDefinition:
    feature: str
    label: str
    units: Mapping[str, float]


COUNTS = {"k/ul": 1.0, "10^3/ul": 1.0, "10^9/l": 1.0}
DENSITY = {"g/dl": 10.0, "g/l": 1.0}
BLOOD = {
    "51222": TestDefinition("haemoglobin", "Hemoglobin", DENSITY),
    "50862": TestDefinition("albumin", "Albumin", DENSITY),
    "50889": TestDefinition("crp", "C-Reactive Protein", {"mg/l": 1.0, "mg/dl": 10.0}),
    "51301": TestDefinition("wbc", "White Blood Cells", COUNTS),
    "51265": TestDefinition("platelets", "Platelet Count", COUNTS),
    "50912": TestDefinition("creatinine", "Creatinine", {"mg/dl": 1.0, "umol/l": 1.0 / 88.4}),
}


def unit(value: str) -> str:
    return value.casefold().replace("μ", "u").replace("µ", "u").replace(" ", "")


def assays(hosp: Path, review: Path | None) -> dict[str, TestDefinition]:
    if review is not None and available(review, "assays"):
        custom = {}
        for row in rows(review / "assays.csv", ("itemid", "field", "unit", "factor")):
            field = row["field"]
            factor = float(row["factor"])
            identifier = row["itemid"]
            if (
                field not in LABS
                or not math.isfinite(factor)
                or factor <= 0
                or not identifier
                or identifier in custom
                or not row["unit"]
            ):
                raise ValueError("Invalid assay crosswalk")
            custom[identifier] = TestDefinition(field, "reviewed", {unit(row["unit"]): factor})
        if not custom:
            raise ValueError("Empty assay crosswalk")
        return custom
    dictionary = {}
    for row in rows(hosp / "d_labitems.csv", ("itemid", "label", "fluid"), restrict={"itemid": BLOOD.keys()}):
        key = row["itemid"]
        expected = BLOOD[key]
        if (
            key in dictionary
            or row["fluid"].casefold() != "blood"
            or row["label"].casefold() != expected.label.casefold()
        ):
            raise ValueError(f"Unexpected d_labitems definition for item {key}")
        dictionary[key] = expected
    if not dictionary:
        raise ValueError("No recognized blood assays in d_labitems")
    return dictionary


@dataclass(frozen=True)
class Measurement:
    subject: str
    field: str
    time: datetime
    value: float


def lab_observations(
    hosp: Path, windows: Mapping[str, Window], definitions: dict[str, TestDefinition]
) -> Iterator[Measurement]:
    fields = ("subject_id", "hadm_id", "charttime", "itemid", "valuenum", "valueuom")
    restrict = {"subject_id": windows.keys(), "itemid": definitions.keys()}
    for row in rows(hosp / "labevents.csv", fields, restrict=restrict):
        subject = row["subject_id"]
        window = windows[subject]
        if row["hadm_id"] != window.admission or not row["charttime"] or not row["valuenum"]:
            continue
        time = datetime.fromisoformat(row["charttime"])
        if time < window.start or time >= window.before:
            continue
        if "storetime" in row:
            if not row["storetime"] or datetime.fromisoformat(row["storetime"]) >= window.before:
                continue
        rule = definitions[row["itemid"]]
        multiplier = rule.units.get(unit(row["valueuom"]))
        if multiplier is None:
            raise ValueError(f"Unmapped laboratory unit for {rule.feature}")
        value = float(row["valuenum"]) * multiplier
        if not math.isfinite(value) or value < 0:
            continue
        yield Measurement(subject, rule.feature, time, value)


def bmi_observations(hosp: Path, windows: Mapping[str, Window]) -> Iterator[Measurement]:
    required = ("subject_id", "chartdate", "result_name", "result_value")
    for row in rows(hosp / "omr.csv", required, restrict={"subject_id": windows.keys()}):
        if row["result_name"].casefold().replace("²", "2") != "bmi (kg/m2)":
            continue
        when = datetime.fromisoformat(row["chartdate"])
        subject = row["subject_id"]
        if when.date() >= windows[subject].before.date():
            continue
        if not row["result_value"]:
            continue
        try:
            value = float(row["result_value"])
        except ValueError:
            continue
        if math.isfinite(value) and value > 0:
            yield Measurement(subject, "bmi", when, value)


def baseline_values(hosp: Path, windows: Mapping[str, Window], review: Path | None = None) -> dict[str, Row]:
    sources = []
    if available(hosp, "labevents") or (review is not None and available(review, "assays")):
        sources.append(lab_observations(hosp, windows, assays(hosp, review)))
    if available(hosp, "omr"):
        sources.append(bmi_observations(hosp, windows))
    result: dict[str, Row] = defaultdict(dict)
    for stream in sources:
        latest: dict[tuple[str, str], tuple[datetime, set[float]]] = {}
        for entry in stream:
            pair = entry.subject, entry.field
            if pair not in latest or latest[pair][0] < entry.time:
                latest[pair] = (entry.time, {entry.value})
            elif latest[pair][0] == entry.time:
                latest[pair][1].add(entry.value)
        for (subject, field), (_, values) in latest.items():
            if len(values) == 1:
                result[subject][field] = str(checked(field, next(iter(values))))
    return result


def supplement_baseline(
    hosp: Path, windows: Mapping[str, Window], review: Path, people: Sequence[Row], keys: dict[str, str]
) -> dict[str, int]:
    measured = baseline_values(hosp, windows, review)
    counts: dict[str, int] = defaultdict(int)
    for item in people:
        subject = keys[item["key"]]
        for field, value in measured.get(subject, {}).items():
            if item[field] in ("", "NA"):
                item[field] = value
                counts[field] += 1
    return dict(counts)


@dataclass(frozen=True, order=True)
class Procedure:
    subject: str
    encounter: str
    day: date
    version: str
    code: str
    title: str


def upper_endoscopy(hosp: Path, subjects: set[str]) -> list[Procedure]:
    candidates: dict[tuple[str, str], str] = {}
    for row in rows(hosp / "d_icd_procedures.csv", ("icd_code", "icd_version", "long_title")):
        title = row["long_title"].casefold()
        version = row["icd_version"]
        code = row["icd_code"].replace(".", "").upper()
        legacy = version == "9" and code in {"4513", "4516", "4443", "4530"}
        modern = version == "10" and (
            code in {"0DJ08ZZ", "0DB98ZX"}
            or (
                ("of duodenum" in title or title.startswith("repair duodenum,"))
                and "via natural or artificial opening endoscopic" in title
            )
        )
        if legacy or modern:
            candidates[(version, code)] = row["long_title"]
    if not candidates:
        raise ValueError("Review the procedure dictionary before linking")
    events = set()
    required = ("subject_id", "hadm_id", "chartdate", "icd_version", "icd_code")
    for row in rows(hosp / "procedures_icd.csv", required, restrict={"subject_id": subjects}):
        code = row["icd_code"].replace(".", "").upper()
        version = row["icd_version"]
        if (version, code) not in candidates or not row["chartdate"]:
            continue
        events.add(
            Procedure(
                row["subject_id"],
                row["hadm_id"],
                date.fromisoformat(row["chartdate"]),
                version,
                code,
                candidates[version, code],
            )
        )
    return sorted(events)
