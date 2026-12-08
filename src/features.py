"""Domain-specific feature engineering for sleep-cycle ML models."""

from __future__ import annotations

import datetime
import math
import re

import numpy as np
import pandas as pd

from src.models import target_sleep_for_age

DEFAULT_AMBIENT_TEMP_C = 24.0

FEATURE_COLUMNS: list[str] = [
    "duration_hrs",
    "bed_sin",
    "bed_cos",
    "wake_sin",
    "wake_cos",
    "sleep_latency_mins",
    "caffeine_late",
    "screen_mins",
    "stress_level",
    "exercised",
    "ambient_temp_c",
    "sleep_debt_3d",
    "sleep_debt_7d",
    "circadian_std_7d",
    "note_sentiment",
]

_POSITIVE_WORDS = {
    "refreshed",
    "rested",
    "great",
    "energized",
    "calm",
    "deep",
    "good",
    "alert",
    "happy",
    "peaceful",
    "solid",
    "fresh",
}

_NEGATIVE_WORDS = {
    "tired",
    "groggy",
    "exhausted",
    "anxious",
    "stressed",
    "headache",
    "insomnia",
    "restless",
    "woke",
    "bad",
    "poor",
    "drained",
    "foggy",
}


def time_to_minutes(dt: datetime.datetime) -> float:
    """Convert a datetime's wall-clock time to minutes since midnight [0, 1440)."""
    return dt.hour * 60.0 + dt.minute + dt.second / 60.0


def encode_cyclical_time(minutes_from_midnight: float) -> tuple[float, float]:
    """Encode clock time onto the unit circle so 23:55 and 00:05 are adjacent."""
    angle = 2.0 * math.pi * (minutes_from_midnight % 1440.0) / 1440.0
    return math.sin(angle), math.cos(angle)


def shifted_bedtime_hours(minutes_from_midnight: float) -> float:
    """Shift bedtime into [-12, +12) hours around midnight for variance calculation."""
    hours = (minutes_from_midnight % 1440.0) / 60.0
    return hours - 24.0 if hours >= 12.0 else hours


def score_note_sentiment(notes: str) -> float:
    """Compute a deterministic lexicon polarity score in [-1.0, 1.0]."""
    if not notes or not notes.strip():
        return 0.0
    tokens = re.findall(r"[a-z]+", notes.lower())
    if not tokens:
        return 0.0
    pos = sum(1 for tok in tokens if tok in _POSITIVE_WORDS)
    neg = sum(1 for tok in tokens if tok in _NEGATIVE_WORDS)
    total = pos + neg
    if total == 0:
        return 0.0
    return round((pos - neg) / total, 3)


def compute_sleep_debt_series(durations: pd.Series, target_hrs: float, window: int) -> pd.Series:
    """Compute rolling positive sleep debt (hours below target) over a trailing window."""
    deficit = (target_hrs - durations).clip(lower=0.0)
    return deficit.rolling(window=window, min_periods=1).sum()


def compute_circadian_std_series(bed_shifted: pd.Series, window: int = 7) -> pd.Series:
    """Compute trailing standard deviation of shifted bedtimes in hours."""
    return bed_shifted.rolling(window=window, min_periods=1).std().fillna(0.0)


def circadian_consistency_score(std_hrs: float) -> float:
    """Map bedtime std deviation (hours) to an intuitive 0-100 consistency score."""
    return round(max(0.0, min(100.0, 100.0 * math.exp(-0.45 * std_hrs))), 1)


def build_feature_matrix(df: pd.DataFrame, age: int) -> pd.DataFrame:
    """Transform chronological sleep logs DataFrame into the ordered ML feature matrix."""
    if df.empty:
        return pd.DataFrame(columns=FEATURE_COLUMNS)

    work = df.copy()
    bed_dt = pd.to_datetime(work["bedtime"])
    wake_dt = pd.to_datetime(work["waketime"])

    bed_mins = bed_dt.dt.hour * 60.0 + bed_dt.dt.minute + bed_dt.dt.second / 60.0
    wake_mins = wake_dt.dt.hour * 60.0 + wake_dt.dt.minute + wake_dt.dt.second / 60.0

    bed_angles = 2.0 * np.pi * (bed_mins % 1440.0) / 1440.0
    wake_angles = 2.0 * np.pi * (wake_mins % 1440.0) / 1440.0

    target_hrs = target_sleep_for_age(age)
    durations = work["duration_hrs"].astype(float)

    bed_shifted = bed_mins.map(shifted_bedtime_hours)
    sleep_debt_3d = compute_sleep_debt_series(durations, target_hrs, window=3)
    sleep_debt_7d = compute_sleep_debt_series(durations, target_hrs, window=7)
    circadian_std_7d = compute_circadian_std_series(bed_shifted, window=7)

    features = pd.DataFrame(
        {
            "duration_hrs": durations,
            "bed_sin": np.sin(bed_angles),
            "bed_cos": np.cos(bed_angles),
            "wake_sin": np.sin(wake_angles),
            "wake_cos": np.cos(wake_angles),
            "sleep_latency_mins": work["sleep_latency_mins"].astype(float),
            "caffeine_late": work["caffeine_late"].astype(float),
            "screen_mins": work["screen_mins"].astype(float),
            "stress_level": work["stress_level"].astype(float),
            "exercised": work["exercised"].astype(float),
            "ambient_temp_c": (
                work["ambient_temp_c"]
                .astype(float)
                .fillna(DEFAULT_AMBIENT_TEMP_C)
            ),
            "sleep_debt_3d": sleep_debt_3d,
            "sleep_debt_7d": sleep_debt_7d,
            "circadian_std_7d": circadian_std_7d,
            "note_sentiment": work["notes"].fillna("").map(score_note_sentiment),
        }
    )
    return features[FEATURE_COLUMNS]


def build_single_feature_row(
    *,
    bedtime: datetime.datetime,
    waketime: datetime.datetime,
    duration_hrs: float,
    sleep_latency_mins: int = 15,
    caffeine_late: bool = False,
    screen_mins: int = 30,
    stress_level: int = 3,
    exercised: bool = False,
    ambient_temp_c: float | None = None,
    notes: str = "",
    sleep_debt_3d: float = 0.0,
    sleep_debt_7d: float = 0.0,
    circadian_std_7d: float = 0.5,
) -> pd.DataFrame:
    """Build a single-row feature DataFrame matching FEATURE_COLUMNS for inference."""
    bed_sin, bed_cos = encode_cyclical_time(time_to_minutes(bedtime))
    wake_sin, wake_cos = encode_cyclical_time(time_to_minutes(waketime))
    temp_val = DEFAULT_AMBIENT_TEMP_C if ambient_temp_c is None else float(ambient_temp_c)

    row = {
        "duration_hrs": float(duration_hrs),
        "bed_sin": bed_sin,
        "bed_cos": bed_cos,
        "wake_sin": wake_sin,
        "wake_cos": wake_cos,
        "sleep_latency_mins": float(sleep_latency_mins),
        "caffeine_late": float(int(caffeine_late)),
        "screen_mins": float(screen_mins),
        "stress_level": float(stress_level),
        "exercised": float(int(exercised)),
        "ambient_temp_c": temp_val,
        "sleep_debt_3d": float(sleep_debt_3d),
        "sleep_debt_7d": float(sleep_debt_7d),
        "circadian_std_7d": float(circadian_std_7d),
        "note_sentiment": score_note_sentiment(notes),
    }
    return pd.DataFrame([row], columns=FEATURE_COLUMNS)
