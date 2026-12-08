"""Pydantic v2 request and response schemas for the Smart Sleep Cycle API."""

from __future__ import annotations

import datetime
from typing import Any

from pydantic import BaseModel, Field


def parse_flexible_time(value: str) -> datetime.time:
    """Parse HH:MM (24h) or HH:MM AM/PM (12h) time strings."""
    cleaned = value.strip().upper()
    for fmt in ("%H:%M", "%I:%M %p", "%H:%M:%S"):
        try:
            return datetime.datetime.strptime(cleaned, fmt).time()
        except ValueError:
            continue
    raise ValueError(
        f"Invalid time format '{value}'. Use HH:MM (24h) or HH:MM AM/PM."
    )


class ProfileUpdateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=60)
    age: int = Field(..., ge=5, le=120)
    city: str = Field(..., min_length=1, max_length=60)
    avg_latency_mins: int = Field(15, ge=0, le=180)


class ProfileResponse(BaseModel):
    id: int
    name: str
    age: int
    city: str
    avg_latency_mins: int
    target_sleep_hrs: float
    updated_at: str


class WeatherResponse(BaseModel):
    city: str
    temp_c: float | None
    tip: str
    status: str


class LifestyleContext(BaseModel):
    caffeine_late: bool = False
    screen_mins: int = Field(30, ge=0, le=600)
    stress_level: int = Field(3, ge=1, le=5)
    exercised: bool = False
    ambient_temp_c: float | None = Field(None, ge=-20.0, le=55.0)


class SleepNowRequest(LifestyleContext):
    anchor_time: str | None = Field(
        None, description="Optional override time (HH:MM or HH:MM AM/PM). Defaults to now."
    )


class WakeUpRequest(LifestyleContext):
    wake_time: str = Field(..., description="Target wake-up time (HH:MM or HH:MM AM/PM).")


class CycleOptionResponse(BaseModel):
    cycles: int
    duration_hrs: float
    bedtime_iso: str
    waketime_iso: str
    bedtime_display: str
    waketime_display: str
    predicted_mood: float
    recovery_tier: str
    score: float
    drivers: list[str]


class RecommendationResponse(BaseModel):
    mode: str
    anchor_display: str
    weather: WeatherResponse
    recommendations: list[CycleOptionResponse]


class SleepLogCreateRequest(BaseModel):
    log_date: datetime.date = Field(default_factory=datetime.date.today)
    bedtime: str = Field(..., description="Bedtime as HH:MM or HH:MM AM/PM")
    waketime: str = Field(..., description="Wake time as HH:MM or HH:MM AM/PM")
    mood: int = Field(..., ge=1, le=5)
    sleep_latency_mins: int = Field(15, ge=0, le=180)
    caffeine_late: bool = False
    screen_mins: int = Field(30, ge=0, le=600)
    stress_level: int = Field(3, ge=1, le=5)
    exercised: bool = False
    ambient_temp_c: float | None = Field(None, ge=-20.0, le=55.0)
    notes: str = Field("", max_length=500)


class SleepLogResponse(BaseModel):
    id: int
    log_date: str
    bedtime_iso: str
    waketime_iso: str
    bedtime_display: str
    waketime_display: str
    duration_hrs: float
    mood: int
    sleep_latency_mins: int
    caffeine_late: bool
    screen_mins: int
    stress_level: int
    exercised: bool
    ambient_temp_c: float | None
    notes: str


class SimulateRequest(LifestyleContext):
    bedtime: str = Field("23:00", description="Planned bedtime (HH:MM or HH:MM AM/PM)")
    duration_hrs: float = Field(7.5, ge=2.0, le=14.0)
    sleep_latency_mins: int = Field(15, ge=0, le=180)


class SimulateResponse(BaseModel):
    predicted_mood: float
    recovery_tier: str
    risk_probabilities: dict[str, float]
    drivers: list[str]
    waketime_display: str


class HabitScenarioResponse(BaseModel):
    title: str
    change: str
    predicted_mood: float
    mood_delta: float


class HabitCoachResponse(BaseModel):
    baseline_predicted_mood: float
    baseline_recovery_tier: str
    scenarios: list[HabitScenarioResponse]
    personalization_mode: str
    personal_nights: int
    method_note: str


class HealthResponse(BaseModel):
    status: str
    logs_count: int
    ml_ready: bool
    personalization_mode: str


class AnalyticsResponse(BaseModel):
    count: int
    summary: dict[str, Any]
    cluster_distribution: dict[str, int]
    insights: list[str]
    records: list[dict[str, Any]]
