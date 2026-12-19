import os
import re
import tempfile
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from .link import (
    INDEX_HEADER,
    LONGITUDINAL,
    PROCEDURE_HEADER,
    Admission,
    Index,
    admissions,
    anchors,
    export_table,
    local_day,
    prior_diagnosis,
)
from .mimic_tables import Procedure, Window, available, baseline_values, source_folder, upper_endoscopy
from .records import Row, rows

MENTION = re.compile(
    r"\b(?:egd|esophagogastroduodenoscop\w*|gastroscop\w*|duoden\w*|sakita[\s-]*miwa|ulcer(?:ation|s)?|re-?epitheliali[sz]ation|s[12] scar|crater(?:s|ed)?)\b",
    re.I,
)


@dataclass(frozen=True)
class Screening:
    encounters: dict[tuple[str, str], Admission]
    people: dict[str, Index]
    dates: dict[tuple[str, str], set[date]]
    events: list[Procedure]


def screen_tables(hosp: Path) -> Screening:
    coded = admissions(hosp)
    subjects = {s for s, _ in coded}
    persons = anchors(hosp, subjects)
    procedures = upper_endoscopy(hosp, subjects)
    dates: dict[tuple[str, str], set[date]] = defaultdict(set)
    for proc in procedures:
        dates[proc.subject, proc.encounter].add(proc.day)
    direct = {}
    for pair, admission in sorted(coded.items(), key=lambda pair: pair[1].admitted):
        days = dates.get(pair, set())
        if len(days) != 1:
            continue
        origin = next(iter(days))
        if not admission.admitted.date() <= origin <= admission.discharged.date():
            continue
        person = persons[admission.subject]
        if person.age_at(origin) < 18 or admission.subject in direct:
            continue
        window = Window.reviewed(admission.encounter, admission.admitted, origin, "")
        direct[admission.subject] = Index("", admission, origin, person, window)
    return Screening(coded, direct, dates, procedures)


def inventory_hosp(root: Path) -> dict[str, int]:
    hosp = source_folder(root, "hosp")
    found = screen_tables(hosp)
    windows = {subject: entry.window for subject, entry in found.people.items()}
    assigned: Counter[str] = Counter()
    measured = baseline_values(hosp, windows)
    for values in measured.values():
        assigned.update(values.keys())
    summary = {
        "coded_encounters": len(found.encounters),
        "coded_subjects": len({s for s, _ in found.encounters}),
        "encounters_with_candidate_procedure": sum(pair in found.dates for pair in found.encounters),
        "single_date_adult_subjects": len(windows),
        "procedures_for_coded_subjects": len(found.events),
        "subjects_with_baseline_measurements": len(measured),
    }
    summary.update({"available_" + key: value for key, value in sorted(assigned.items())})
    return summary


def offset_lines(text: str) -> Iterator[tuple[int, int]]:
    for match in re.finditer(r"[^\r\n]+", text):
        part = match.group()
        if MENTION.search(part):
            yield match.start(), match.end()


def note_candidates(note: Path, screen: Screening) -> tuple[list[Row], set[tuple[str, str]]]:
    subjects = {s for s, _ in screen.encounters}
    candidates = []
    matched = set()
    for table in ("discharge", "radiology"):
        if table == "radiology" and not available(note, table):
            continue
        fields = ("subject_id", "note_id", "hadm_id", "text", "charttime")
        for row in rows(note / (table + ".csv"), fields, restrict={"subject_id": subjects}):
            pair = row["subject_id"], row["hadm_id"]
            if not pair[1]:
                continue
            if table == "discharge" and pair in screen.encounters:
                matched.add(pair)
            possible = screen.dates.get(pair, set())
            if table == "radiology" and not possible:
                continue
            documented = local_day(row["charttime"])
            valid = [day for day in possible if day <= documented]
            when = valid[0].isoformat() if len(valid) == 1 else ""
            for start, stop in offset_lines(row["text"]):
                candidates.append(
                    {
                        "decision": "pending",
                        "note_table": table,
                        "subject_id": pair[0],
                        "hadm_id": pair[1],
                        "note_id": row["note_id"],
                        "procedure_date": when,
                        "site": "",
                        "start": str(start),
                        "stop": str(stop),
                        "source": "procedures_icd" if valid else "",
                    }
                )
    return candidates, matched


def review_tables(root: Path, notes: Path, destination: Path) -> dict[str, int]:
    if destination.exists():
        raise FileExistsError("Use a new directory for the review register")
    hosp = source_folder(root, "hosp")
    note = source_folder(notes, "note")
    candidates = screen_tables(hosp)
    notes_index, matched = note_candidates(note, candidates)
    history = prior_diagnosis(candidates.encounters)
    choices = []
    for number, pair in enumerate(sorted(candidates.encounters), start=1):
        subject, encounter = pair
        picked = candidates.people.get(subject)
        row = {
            "decision": "pending",
            "subject_id": subject,
            "hadm_id": encounter,
            "key": f"study-{number:07d}",
        }
        if pair in history:
            row["prior_ulcer"] = "1"
        if picked and picked.admission.encounter == encounter:
            row["index_date"] = picked.day.isoformat()
            row["era"] = picked.patient.era(picked.day) or ""
        choices.append(row)
    procedures = [
        {
            "subject_id": x.subject,
            "hadm_id": x.encounter,
            "chartdate": x.day.isoformat(),
            "icd_version": x.version,
            "icd_code": x.code,
            "long_title": x.title,
        }
        for x in candidates.events
    ]
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as scratch:
        stage = Path(scratch) / "screened"
        stage.mkdir(mode=0o700)
        export_table(stage / "index_review.csv", INDEX_HEADER, choices)
        export_table(stage / "procedure_review.csv", PROCEDURE_HEADER, notes_index)
        export_table(
            stage / "procedure_candidates.csv",
            ("subject_id", "hadm_id", "chartdate", "icd_version", "icd_code", "long_title"),
            procedures,
        )
        for name, header in LONGITUDINAL.items():
            export_table(stage / f"{name}.csv", header, [])
        os.rename(stage, destination)
    return {
        "diagnosis_encounters": len(choices),
        "discharge_matched": len(matched),
        "candidate_spans": len(notes_index),
        "coded_procedures": len(procedures),
        "without_discharge": len(choices) - len(matched),
    }
