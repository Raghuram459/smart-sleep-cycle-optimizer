"""Typed domain models and sleep-science helper utilities."""

from __future__ import annotations

import datetime
from dataclasses import dataclass, field


def target_sleep_for_age(age: int) -> float:
    """Return recommended nightly sleep duration (hours) per NSF guidelines."""
    if age < 13:
        return 9.5
    if age < 18:
        return 9.0
    if age <= 25:
        return 8.0
    if age <= 64:
        return 7.5
    return 7.0


def compute_duration_hrs(
    bedtime: datetime.datetime, waketime: datetime.datetime
) -> float:
    """Compute sleep duration in hours, handling overnight rollovers."""
    if waketime <= bedtime:
        waketime = waketime + datetime.timedelta(days=1)
    return round((waketime - bedtime).total_seconds() / 3600.0, 2)


@dataclass
class UserProfile:
    """Persistent user preferences and baseline sleep characteristics."""

    name: str
    age: int
    city: str = "Vellore"
    avg_latency_mins: int = 15
    id: int = 1
    updated_at: str = ""

    def __post_init__(self) -> None:
        self.name = self.name.strip() or "Student"
        if not 5 <= self.age <= 120:
            raise ValueError("Age must be between 5 and 120.")
        if not 0 <= self.avg_latency_mins <= 180:
            raise ValueError("Average sleep latency must be between 0 and 180 minutes.")
        self.city = self.city.strip() or "Vellore"


@dataclass
class SleepLog:
    """Validated record representing a single night's sleep and lifestyle context."""

    log_date: datetime.date
    bedtime: datetime.datetime
    waketime: datetime.datetime
    mood: int
    duration_hrs: float | None = None
    sleep_latency_mins: int = 15
    caffeine_late: bool = False
    screen_mins: int = 30
    stress_level: int = 3
    exercised: bool = False
    ambient_temp_c: float | None = None
    notes: str = ""
    id: int | None = None
    created_at: str = ""

    def __post_init__(self) -> None:
        if self.waketime <= self.bedtime:
            self.waketime = self.waketime + datetime.timedelta(days=1)
        if self.duration_hrs is None:
            self.duration_hrs = compute_duration_hrs(self.bedtime, self.waketime)
        if not 0.5 <= self.duration_hrs <= 20.0:
            raise ValueError("Sleep duration must be between 0.5 and 20.0 hours.")
        if not 1 <= self.mood <= 5:
            raise ValueError("Mood rating must be between 1 and 5.")
        if not 0 <= self.sleep_latency_mins <= 180:
            raise ValueError("Sleep latency must be between 0 and 180 minutes.")
        if not 0 <= self.screen_mins <= 600:
            raise ValueError("Screen time must be between 0 and 600 minutes.")
        if not 1 <= self.stress_level <= 5:
            raise ValueError("Stress level must be between 1 and 5.")


@dataclass
class WeatherContext:
    """Structured weather snapshot and sleep environment advice."""

    city: str
    temp_c: float | None
    tip: str
    status: str = "ok"


@dataclass
class PredictionResult:
    """ML prediction output with explainability drivers."""

    predicted_mood: float
    recovery_tier: str
    risk_probabilities: dict[str, float]
    drivers: list[str] = field(default_factory=list)


@dataclass
class CycleRecommendation:
    """A single candidate sleep/wake schedule ranked by predicted morning mood."""

    cycles: int
    duration_hrs: float
    bedtime: datetime.datetime
    waketime: datetime.datetime
    predicted_mood: float
    recovery_tier: str
    score: float
    drivers: list[str] = field(default_factory=list)
