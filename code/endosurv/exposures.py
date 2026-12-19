import math
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

from .abstraction import TREATMENT, checked


@dataclass(frozen=True, order=True)
class Change:
    day: int
    field: str
    value: float

    def __post_init__(self) -> None:
        if self.field not in TREATMENT[1:] or math.isnan(self.value):
            raise ValueError("Unknown or missing time-dependent exposure")
        checked(self.field, self.value)


def coverage(intervals: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in sorted(intervals):
        if start >= end:
            raise ValueError("Coverage interval must be nonempty")
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def pdc_history(intervals: list[tuple[int, int]], last_day: int, window: int) -> Iterator[Change]:
    if window <= 0:
        raise ValueError("PDC window must be positive")
    merged = coverage(intervals)
    previous = None
    for right in range(0, last_day + 1, window):
        left = right - window
        days = sum(max(0, min(right, end) - max(left, start)) for start, end in merged)
        if previous != days:
            yield Change(right, "pdc", days / window)
            previous = days


def schedule(changes: Iterable[Change]) -> tuple[Change, ...]:
    by_date: dict[int, dict[str, float]] = defaultdict(dict)
    for item in changes:
        on_day = by_date[item.day]
        old = on_day.setdefault(item.field, item.value)
        if old != item.value:
            raise ValueError("Contradictory treatment updates")
    return tuple(Change(d, f, v) for d in sorted(by_date) for f, v in sorted(by_date[d].items()))


def at_origin(values: dict[str, float], changes: tuple[Change, ...], origin: int) -> dict[str, float]:
    current = values.copy()
    for item in changes:
        if item.day > origin:
            break
        current[item.field] = item.value
    return current


@dataclass(frozen=True)
class Interval:
    subject: int
    start: float
    stop: float
    epoch: int
    exposures: tuple[float, ...]
    status: int


def split_rows(
    subject: int,
    duration: float,
    status: int,
    initial: dict[str, float],
    updates: tuple[Change, ...],
    breaks: list[float],
    month: float,
) -> Iterator[Interval]:
    if duration <= 0:
        raise ValueError("Nonpositive observation time")
    effects: dict[float, list[Change]] = defaultdict(list)
    for update in updates:
        t = update.day / month
        if 0 < t < duration:
            effects[t].append(update)
    interior = {b for b in breaks if 0 < b < duration}
    current = initial.copy()
    left = 0.0
    epoch = 0
    for right in sorted({*effects, *interior, duration}):
        values = tuple(current[field] for field in TREATMENT if field in current)
        yield Interval(subject, left, right, epoch, values, status if right == duration else 0)
        for update in effects.get(right, ()):
            if update.field in current:
                current[update.field] = update.value
        if right in interior:
            epoch += 1
        left = right
