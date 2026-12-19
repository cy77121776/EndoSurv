import csv
import json
import os
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

from .abstraction import duodenal
from .mimic_tables import Window, available, source_folder, supplement_baseline, upper_endoscopy
from .records import REQUIRED, Row, rows


@dataclass(frozen=True)
class Admission:
    subject: str
    encounter: str
    codes: tuple[str, ...]
    admitted: datetime
    discharged: datetime
    death: date | None


@dataclass(frozen=True)
class Anchor:
    age: int
    year: int
    group: str
    gender: str
    death: date | None

    def age_at(self, when: date) -> int:
        return self.age + when.year - self.year

    def era(self, when: date) -> str | None:
        low, high = [int(x.strip()) for x in self.group.split("-")]
        start = low + when.year - self.year
        stop = high + when.year - self.year
        if 2008 <= start <= stop <= 2016:
            return "2008-2016"
        if 2017 <= start <= stop <= 2022:
            return "2017-2022"
        return None


def local_day(value: str) -> date:
    return datetime.fromisoformat(value).date()


def diagnoses(hosp: Path) -> dict[tuple[str, str], tuple[str, ...]]:
    grouped: dict[tuple[str, str], set[str]] = defaultdict(set)
    for row in rows(hosp / "diagnoses_icd.csv", ("subject_id", "hadm_id", "icd_code", "icd_version")):
        code = row["icd_code"].upper()
        if not duodenal(code):
            continue
        expected = "9" if code.startswith("532") else "10"
        if row["icd_version"] != expected:
            raise ValueError("Inconsistent diagnosis vocabulary")
        grouped[row["subject_id"], row["hadm_id"]].add(code)
    return {key: tuple(sorted(value)) for key, value in grouped.items()}


def admissions(hosp: Path) -> dict[tuple[str, str], Admission]:
    codes = diagnoses(hosp)
    found = {}
    for row in rows(hosp / "admissions.csv", ("subject_id", "hadm_id", "admittime", "dischtime")):
        pair = row["subject_id"], row["hadm_id"]
        if pair not in codes:
            continue
        if pair in found:
            raise ValueError("Duplicate admission")
        first = datetime.fromisoformat(row["admittime"])
        last = datetime.fromisoformat(row["dischtime"])
        if last < first:
            raise ValueError("Discharge before admission")
        death = local_day(row["deathtime"]) if row.get("deathtime") else None
        found[pair] = Admission(*pair, codes[pair], first, last, death)
    if codes.keys() - found.keys():
        raise ValueError("Unlinked diagnosis encounters")
    return found


def anchors(hosp: Path, selected: set[str]) -> dict[str, Anchor]:
    names = ("subject_id", "gender", "anchor_age", "anchor_year", "anchor_year_group", "dod")
    found = {}
    for row in rows(hosp / "patients.csv", names):
        key = row["subject_id"]
        if key not in selected:
            continue
        if key in found or row["gender"] not in ("F", "M"):
            raise ValueError("Ambiguous patient record")
        death = local_day(row["dod"]) if row["dod"] else None
        found[key] = Anchor(
            int(row["anchor_age"]), int(row["anchor_year"]), row["anchor_year_group"], row["gender"], death
        )
    if selected - found.keys():
        raise ValueError("Unlinked patient records")
    return found


@dataclass(frozen=True)
class Index:
    key: str
    admission: Admission
    day: date
    patient: Anchor
    window: Window


DERIVED = {"age", "female", "death", "codes", "layer", "centre"}
REVIEW_FIELDS = tuple(name for name in REQUIRED if name not in DERIVED)
INDEX_HEADER = ("decision", "subject_id", "hadm_id", "index_date", "index_time", *REVIEW_FIELDS)
PROCEDURE_HEADER = (
    "decision",
    "note_table",
    "subject_id",
    "note_id",
    "hadm_id",
    "procedure_date",
    "site",
    "start",
    "stop",
    "source",
)
LONGITUDINAL = {"changes": ("key", "day", "field", "value"), "dispensing": ("key", "start", "stop")}


def accepted(row: Row) -> bool:
    if "decision" not in row:
        return True
    if row["decision"] not in ("include", "exclude"):
        raise ValueError("Review each candidate and mark include or exclude before linking")
    return row["decision"] == "include"


def prior_diagnosis(screened: dict[tuple[str, str], Admission]) -> set[tuple[str, str]]:
    first: dict[str, datetime] = {}
    for episode in screened.values():
        key = episode.subject
        first[key] = min(first.get(key, episode.discharged), episode.discharged)
    return {pair for pair, episode in screened.items() if first[episode.subject] < episode.admitted}


def indices(hosp: Path, review: Path) -> tuple[dict[str, Index], list[Row], int]:
    screened = admissions(hosp)
    persons = anchors(hosp, {s for s, _ in screened})
    selected: dict[str, Index] = {}
    unique = set()
    results = []
    needed = REVIEW_FIELDS
    adjudicated: set[tuple[str, str]] = set()
    for item in rows(review / "index_review.csv", (*needed, "subject_id", "hadm_id", "index_date")):
        if "decision" in item:
            pair = item["subject_id"], item["hadm_id"]
            if pair in adjudicated or pair not in screened:
                raise ValueError("Duplicate or unmatched index review")
            adjudicated.add(pair)
        if not accepted(item):
            continue
        subject = item["subject_id"]
        key = item["key"]
        if key in unique or not key or subject in selected:
            raise ValueError("Ambiguous index review")
        admission = screened.get((subject, item["hadm_id"]))
        if admission is None:
            raise ValueError("Index review lacks matching ulcer diagnosis")
        origin = local_day(item["index_date"])
        if not admission.admitted.date() <= origin <= admission.discharged.date():
            raise ValueError("Index outside reviewed admission")
        patient = persons[subject]
        era = patient.era(origin)
        if era and item["era"] and item["era"] != era:
            raise ValueError("Calendar era conflicts with anchor group")
        if not era and not item["era"]:
            raise ValueError("Calendar era needs adjudication")
        window = Window.reviewed(admission.encounter, admission.admitted, origin, item.get("index_time", ""))
        if item.get("index_time") and window.before > admission.discharged:
            raise ValueError("Index timestamp follows discharge")
        selected[subject] = Index(key, admission, origin, patient, window)
        if patient.death and admission.death and patient.death != admission.death:
            raise ValueError("Death dates disagree between admissions and patients")
        death = admission.death or patient.death
        if item.get("decision") and not item["presentation"]:
            raise ValueError("Review presenting symptoms before including an admission")
        if not item["last"]:
            raise ValueError("Last observed follow-up must be reviewed independently of discharge")
        if int(item["last"]) < 0:
            raise ValueError("Last observed follow-up cannot precede index")
        unique.add(key)
        derived_fields = {name: item[name] for name in needed}
        derived_fields.update(
            layer="public",
            centre="public",
            era=era or item["era"],
            age=str(patient.age_at(origin)),
            female=str(int(patient.gender == "F")),
            codes="|".join(admission.codes),
            death="" if death is None else str((death - origin).days),
        )
        results.append(derived_fields)
    if adjudicated and adjudicated != set(screened):
        raise ValueError("Incomplete admission review across the coded candidate pool")
    if not selected:
        raise ValueError("No index encounters approved for linkage")
    return selected, results, len(screened)


@dataclass(frozen=True)
class Span:
    subject: str
    procedure: date
    site: str
    start: int
    stop: int
    encounter: str
    table: str
    source: str


def read_spans(review: Path, selected: dict[str, Index]) -> dict[str, list[Span]]:
    result: dict[str, list[Span]] = defaultdict(list)
    fields = ("subject_id", "note_id", "hadm_id", "procedure_date", "site", "start", "stop")
    seen = set()
    for row in rows(review / "procedure_review.csv", fields):
        if not accepted(row):
            continue
        table = row.get("note_table", "discharge")
        if table not in ("discharge", "radiology"):
            raise ValueError("Unknown note table")
        source = row.get("source", "")
        if "decision" in row and not source:
            raise ValueError("Document the source of the procedure date")
        if source not in ("", "procedures_icd", "reviewed_record"):
            raise ValueError("Unknown procedure source")
        if table == "radiology" and source != "procedures_icd":
            raise ValueError("An imaging report alone cannot establish an endoscopy")
        subject = row["subject_id"]
        if subject not in selected:
            raise ValueError("Unreviewed subject in procedure manifest")
        start, stop = int(row["start"]), int(row["stop"])
        if start < 0 or start >= stop or not row["site"]:
            raise ValueError("Invalid lesion span")
        day = local_day(row["procedure_date"])
        index = selected[subject]
        if day < index.day:
            raise ValueError("Unexpected pre-index procedure")
        if day == index.day and row["hadm_id"] != index.admission.encounter:
            raise ValueError("Index note belongs to another admission")
        if not row["note_id"] or not row["hadm_id"]:
            raise ValueError("Procedure requires an attributable note and admission")
        token = (table, row["note_id"], start, stop)
        if token in seen:
            raise ValueError("The same excerpt cannot establish multiple procedure dates")
        seen.add(token)
        result[row["note_id"]].append(
            Span(subject, day, row["site"], start, stop, row["hadm_id"], table, source)
        )
    return result


def excerpts(hosp: Path, note: Path, review: Path, selected: dict[str, Index]) -> list[Row]:
    pending = read_spans(review, selected)
    subjects = set(selected)
    required = any(span.source == "procedures_icd" for spans in pending.values() for span in spans)
    coded = set()
    check_dates = required or available(hosp, "procedures_icd")
    if check_dates:
        coded = {(proc.subject, proc.encounter, proc.day) for proc in upper_endoscopy(hosp, subjects)}
    output = []
    for table in sorted({s.table for group in pending.values() for s in group}):
        fields = ("subject_id", "hadm_id", "note_id", "text")
        identifiers = {n for n, spans in pending.items() if any(s.table == table for s in spans)}
        matched = set()
        for row in rows(note / (table + ".csv"), fields, restrict={"note_id": identifiers}):
            note_id = row["note_id"]
            if note_id in matched:
                raise ValueError("Duplicate note identifier")
            matched.add(note_id)
            for span in pending[note_id]:
                if span.table != table:
                    continue
                if span.subject != row["subject_id"] or span.encounter != row["hadm_id"]:
                    raise ValueError("Incorrect note linkage")
                if span.source != "reviewed_record" and check_dates:
                    if (span.subject, span.encounter, span.procedure) not in coded:
                        raise ValueError("No matching procedure on the reviewed date")
                if row.get("charttime") and span.procedure > local_day(row["charttime"]):
                    raise ValueError("Procedure occurs after its documenting note")
                if len(row["text"]) < span.stop:
                    raise ValueError("Review offsets outside text")
                text = row["text"][span.start : span.stop].strip()
                if not text:
                    raise ValueError("Empty procedure excerpt")
                index = selected[span.subject]
                output.append(
                    {
                        "key": index.key,
                        "site": span.site,
                        "day": str((span.procedure - index.day).days),
                        "text": text,
                    }
                )
        if identifiers != matched:
            raise ValueError("Missing reviewed notes")
    return output


def export_table(path: Path, fields: tuple[str, ...], data: list[Row]) -> None:
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(data)


def link_public(hosp: Path, note: Path, review: Path, output: Path) -> dict[str, int]:
    if output.exists():
        raise FileExistsError("Use an unused restricted directory")
    hosp = source_folder(hosp, "hosp")
    note = source_folder(note, "note")
    selected, people, coded = indices(hosp, review)
    findings = excerpts(hosp, note, review, selected)
    keys = {index.key: subject for subject, index in selected.items()}
    windows = {subject: index.window for subject, index in selected.items()}
    if {row["key"] for row in findings if row["day"] == "0"} != set(keys):
        raise ValueError("Each selected admission needs a reviewed index procedure")
    filled = supplement_baseline(hosp, windows, review, people, keys)
    totals = {
        "coded_admissions": coded,
        "selected_indices": len(people),
        "linked_excerpts": len(findings),
        "supplemented_baseline": filled,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        staging = Path(scratch) / "linked"
        staging.mkdir(mode=0o700)
        export_table(staging / "encounters.csv", REQUIRED, people)
        export_table(staging / "endoscopies.csv", ("key", "day", "site", "text"), findings)
        for name, fields in LONGITUDINAL.items():
            source = review / f"{name}.csv"
            records = list(rows(source, fields))
            if any(item["key"] not in keys for item in records):
                raise ValueError("Treatment history contains non-selected records")
            export_table(staging / source.name, fields, records)
        (staging / "linkage_counts.json").write_text(json.dumps(totals, indent=2, sort_keys=True) + "\n")
        os.rename(staging, output)
    return {"reviewed": len(people), "endoscopies": len(findings)}
