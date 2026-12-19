from enum import IntEnum, StrEnum


class Clock(StrEnum):
    HEALING = "healing"
    RECURRENCE = "recurrence"


class Status(IntEnum):
    CENSORED = 0
    EVENT = 1
    DEATH = 2
