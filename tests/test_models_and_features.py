"""Unit tests for domain models, age targets, and feature engineering."""

from __future__ import annotations

import datetime
import math

import pandas as pd
import pytest

from src.features import (
    FEATURE_COLUMNS,
    build_feature_matrix,
    circadian_consistency_score,
    encode_cyclical_time,
    score_note_sentiment,
)
from src.models import SleepLog, UserProfile, compute_duration_hrs, target_sleep_for_age


def test_target_sleep_covers_all_age_brackets() -> None:
    assert target_sleep_for_age(10) == 9.5
    assert target_sleep_for_age(16) == 9.0
    assert target_sleep_for_age(21) == 8.0
    assert target_sleep_for_age(45) == 7.5  # previously broken in Sem-1 script
    assert target_sleep_for_age(70) == 7.0


def test_overnight_duration_computation() -> None:
    bed = datetime.datetime(2026, 3, 10, 23, 30)
    wake = datetime.datetime(2026, 3, 10, 6, 45)  # same date -> rolls over midnight
    assert compute_duration_hrs(bed, wake) == 7.25


def test_sleep_log_validation_bounds() -> None:
    bed = datetime.datetime(2026, 3, 10, 23, 0)
    wake = datetime.datetime(2026, 3, 11, 6, 30)
    with pytest.raises(ValueError):
        SleepLog(log_date=datetime.date(2026, 3, 10), bedtime=bed, waketime=wake, mood=6)

    with pytest.raises(ValueError):
        UserProfile(name="Alex", age=3)


def test_cyclical_time_encoding_midnight_continuity() -> None:
    s1, c1 = encode_cyclical_time(23 * 60 + 55)  # 23:55
    s2, c2 = encode_cyclical_time(5)            # 00:05
    cosine_sim = s1 * s2 + c1 * c2
    assert math.isclose(cosine_sim, math.cos(2 * math.pi * 10 / 1440), rel_tol=1e-6)
    assert cosine_sim > 0.998


def test_note_sentiment_scoring() -> None:
    assert score_note_sentiment("Felt refreshed and calm") > 0.5
    assert score_note_sentiment("Woke up tired and exhausted") < -0.5
    assert score_note_sentiment("") == 0.0


def test_build_feature_matrix_and_sleep_debt() -> None:
    df = pd.DataFrame(
        [
            {
                "log_date": "2026-03-01",
                "bedtime": "2026-03-01T23:30:00",
                "waketime": "2026-03-02T05:30:00",
                "duration_hrs": 6.0,
                "mood": 3,
                "sleep_latency_mins": 15,
                "caffeine_late": False,
                "screen_mins": 40,
                "stress_level": 3,
                "exercised": False,
                "ambient_temp_c": None,
                "notes": "Tired morning",
            },
            {
                "log_date": "2026-03-02",
                "bedtime": "2026-03-02T23:30:00",
                "waketime": "2026-03-03T06:00:00",
                "duration_hrs": 6.5,
                "mood": 3,
                "sleep_latency_mins": 15,
                "caffeine_late": True,
                "screen_mins": 60,
                "stress_level": 4,
                "exercised": True,
                "ambient_temp_c": 26.0,
                "notes": "Fresh start",
            },
        ]
    )
    feats = build_feature_matrix(df, age=20)  # target = 8.0h
    assert list(feats.columns) == FEATURE_COLUMNS
    # Debt day 1 = 2.0h, day 2 = 1.5h -> cumulative 3.5h
    assert math.isclose(feats["sleep_debt_3d"].iloc[-1], 3.5, rel_tol=1e-5)
    assert circadian_consistency_score(0.0) == 100.0
