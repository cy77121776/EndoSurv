import math
import re
from collections.abc import Iterable

ENDOSCOPY = (
    "stage",
    "diameter",
    "multiple",
    "location",
    "deformity",
    "metaplasia",
    "stigmata",
    "folds",
    "hp",
)
LABS = ("haemoglobin", "albumin", "crp", "wbc", "platelets", "creatinine")
CLINICAL = (
    "age",
    "female",
    "bmi",
    "smoking",
    "alcohol",
    "nsaid",
    "prior_ulcer",
    "diabetes",
    "ckd",
    "cvd",
    "liver",
    *LABS,
)
TREATMENT = ("intensive", "pdc", "eradication", "cessation", "discontinuation")
FEATURES = ENDOSCOPY + CLINICAL + TREATMENT
ORDERED = ("diameter", "stage", "multiple", "deformity", "metaplasia")
NOMINAL = {"hp": 3, "location": 5, "smoking": 3, "stigmata": 3}
LEVELS = {**NOMINAL, "stage": 4, "deformity": 3, "metaplasia": 3}
CONTINUOUS = ("age", "diameter", "bmi", "pdc", *LABS)
STAGES = ("H2", "H1", "A2", "A1")
WALLS = ("anterior", "posterior", "inferior", "superior", "multiple")
SMOKING = ("never", "former", "current")
HP = ("negative", "positive", "not_tested")


def checked(name: str, value: float) -> float:
    if math.isnan(value):
        return value
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"Out of range {name}")
    if name not in CONTINUOUS and value not in range(LEVELS.get(name, 2)):
        raise ValueError(f"Unexpected level for {name}")
    if name == "pdc" and value > 1:
        raise ValueError("PDC exceeds one")
    if name in ("diameter", "bmi") and value == 0:
        raise ValueError(f"Zero {name}")
    return value


def normalize(note: str) -> str:
    cleaned = note.lower().replace("–", "-").replace("−", "-")
    return re.sub(r"\s+", " ", cleaned).strip()


def asserted(note: str, expression: str) -> bool:
    for match in re.finditer(expression, normalize(note)):
        prefix = match.string[: match.start()]
        clause = re.split(r"[.;:]|\b(?:but|however|except)\b", prefix)[-1]
        if re.search(
            r"\b(?:no|never|denies|denied|without|negative for|absent|ruled out|no evidence of)\b(?:\s+[\w,/-]+){0,6}\s*$",
            clause,
        ):
            continue
        suffix = match.string[match.end() :]
        if not re.match(r"\s*(?::|is|was)?\s*(?:absent|denied|negative|ruled out)\b", suffix):
            return True
    return False


def symptomatic(note: str) -> bool:
    return asserted(
        note, r"\b(?:(?:abdominal|epigastric|abd)\s+(?:pain|discomfort|ache)|dyspepsi(?:a|c)|indigestion)\b"
    )


def crater(note: str) -> bool:
    return asserted(
        note,
        r"\b(?:(?:active|open|recurrent|new|residual|persistent|cratered)\s+(?:duodenal\s+|bulbar\s+)?ulcers?|(?:duodenal\s+|ulcer\s+)?crater(?:s|ed)?|duodenal ulcer\s+(?:stage\s+)?[ah][12])\b",
    )


def healed(note: str) -> bool:
    scar = asserted(note, r"\b(?:s[12]|healed (?:duodenal )?ulcer|ulcer scar)\b")
    closure = asserted(note, r"\bcomplete (?:mucosal )?re-?epitheli(?:ali)?[sz]ation\b")
    absence = re.search(r"\b(?:no|without) (?:a )?(?:residual )?(?:ulcer )?crater\b", normalize(note))
    return (scar or (closure and absence is not None)) and not crater(note)


def duodenal(code: str) -> bool:
    return any(
        re.fullmatch(r"(?:532\d{1,2}|K26\d)", part.upper().replace(".", ""))
        for part in re.split(r"[,;|\s]+", code.strip())
    )


def unique_level(text: str, patterns: Iterable[str]) -> float:
    matches = [index for index, pattern in enumerate(patterns) if re.search(pattern, text)]
    return float(matches[0]) if len(matches) == 1 else math.nan


def dimensions(text: str) -> float:
    values = []
    for match in re.finditer(r"(?<![\d.])(\d+(?:\.\d+)?)\s*(mm|cm)\b", text):
        amount = float(match[1]) * (10 if match[2] == "cm" else 1)
        if amount > 0:
            values.append(amount)
    return max(values, default=math.nan)


def locations(text: str) -> float:
    found = [i for i, term in enumerate(WALLS[:-1]) if re.search(rf"\b{term}\b", text)]
    if len(found) > 1 or "multiple walls" in text or "other wall" in text:
        return 4.0
    return float(found[0]) if found else math.nan


def polarity(text: str, expression: str) -> float:
    if asserted(text, expression):
        return 1.0
    if re.search(expression, text):
        return 0.0
    return math.nan


def extract(note: str) -> dict[str, float]:
    text = normalize(note)
    grade = re.search(r"(?:gastric )?metaplasia(?: grade)?\s*[:=]?\s*([012])\b", text)
    hp = r"(?:h\.?\s*pylori|helicobacter pylori)\s*(?:status)?\s*[:=]?\s*"
    deformity = r"(?:bulbar|bulb) deformity"
    multiple = polarity(text, r"\b(?:multiple|two|three|several) (?:duodenal )?ulcers?\b")
    if "single ulcer" in text or "single duodenal ulcer" in text:
        multiple = 0.0
    return {
        "stage": unique_level(text, (rf"\b{level.lower()}\b" for level in STAGES)),
        "diameter": dimensions(text),
        "multiple": multiple,
        "location": locations(text),
        "deformity": unique_level(
            text,
            (
                rf"no {deformity}|{deformity}:? (?:none|absent)",
                rf"mild {deformity}|{deformity}:? mild",
                rf"severe {deformity}|{deformity}:? severe",
            ),
        ),
        "metaplasia": float(grade[1]) if grade else math.nan,
        "stigmata": unique_level(
            text,
            (
                r"clean[- ]base|forrest iii\b",
                r"flat (?:pigmented )?spot|forrest iic\b",
                r"adherent clot|forrest iib\b",
            ),
        ),
        "folds": polarity(text, r"\bfold convergence\b"),
        "hp": unique_level(
            text,
            (
                hp + r"(?:negative|not detected)",
                hp + r"(?:positive|detected)",
                hp + r"(?:not tested|untested)",
            ),
        ),
    }
