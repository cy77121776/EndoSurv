import math
from collections import defaultdict
from collections.abc import Iterator, Sequence

import numpy as np

from .records import Course


def buckets(cohort: Sequence[Course], seed: int) -> list[list[int]]:
    strata: dict[tuple[str, str], list[int]] = defaultdict(list)
    keys = set()
    for i, patient in enumerate(cohort):
        if patient.layer != "public":
            raise ValueError("Validation data cannot enter model selection")
        if patient.key in keys:
            raise ValueError("Repeated subject at split time")
        keys.add(patient.key)
        strata[(patient.era, patient.state)].append(i)
    rng = np.random.default_rng(seed)
    groups = []
    for tag in sorted(strata):
        indices = sorted(strata[tag], key=lambda i: cohort[i].key)
        rng.shuffle(indices)
        groups.append(indices)
    return groups


def split(cohort: Sequence[Course], fraction: float, seed: int) -> tuple[list[Course], list[Course]]:
    if not 0 < fraction < 1 or len(cohort) < 2:
        raise ValueError("Invalid development split")
    groups = buckets(cohort, seed)
    counts = [math.floor(fraction * len(group)) for group in groups]
    total = math.floor(fraction * len(cohort))
    remainder = total - sum(counts)
    ranked = sorted(range(len(groups)), key=lambda j: counts[j] - fraction * len(groups[j]))
    for j in ranked[:remainder]:
        counts[j] += 1
    development: list[Course] = []
    holdout: list[Course] = []
    for group, count in zip(groups, counts, strict=True):
        development.extend(cohort[i] for i in group[:count])
        holdout.extend(cohort[i] for i in group[count:])
    return development, holdout


def folds(cohort: Sequence[Course], count: int, seed: int) -> Iterator[tuple[list[Course], list[Course]]]:
    if not 2 <= count <= len(cohort):
        raise ValueError("Infeasible fold count")
    order = [i for group in buckets(cohort, seed) for i in group]
    for fold in range(count):
        validation = set(order[fold::count])
        train = [p for i, p in enumerate(cohort) if i not in validation]
        test = [p for i, p in enumerate(cohort) if i in validation]
        yield train, test
