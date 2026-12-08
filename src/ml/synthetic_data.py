"""Reproducible physiological synthetic sleep dataset generator for cold-start ML."""

from __future__ import annotations

import datetime
import math

import numpy as np
import pandas as pd

from src.config import DEFAULT_AGE, RANDOM_STATE, SYNTHETIC_SAMPLE_COUNT
from src.models import target_sleep_for_age


def generate_synthetic_sleep_data(
    n_samples: int = SYNTHETIC_SAMPLE_COUNT,
    seed: int = RANDOM_STATE,
    age: int = DEFAULT_AGE,
) -> pd.DataFrame:
    """Generate realistic multi-night sleep records grounded in sleep science.

    Models non-linear sleep duration vs. target need, 90-minute cycle alignment,
    circadian timing, rolling sleep debt, caffeine, screen exposure, stress,
    exercise, and ambient temperature.
    """
    rng = np.random.default_rng(seed)
    target_hrs = target_sleep_for_age(age)
    start_date = datetime.date(2025, 1, 1)

    records: list[dict] = []
    trailing_deficits: list[float] = []

    for idx in range(n_samples):
        log_date = start_date + datetime.timedelta(days=idx)
        is_weekend = log_date.weekday() >= 5

        stress = int(rng.choice([1, 2, 3, 4, 5], p=[0.12, 0.25, 0.30, 0.22, 0.11]))
        exercised = bool(rng.random() < (0.45 if is_weekend else 0.35))
        caffeine_late = bool(rng.random() < (0.28 if stress >= 4 else 0.16))
        screen_mins = int(
            np.clip(rng.normal(55 if is_weekend else 42, 28), 0, 180)
        )
        ambient_temp = round(float(np.clip(rng.normal(24.0, 4.5), 14.0, 35.0)), 1)

        # Bedtime shifts later on weekends or high-screen nights
        base_bed_hour = 23.2 + (0.9 if is_weekend else 0.0) + (screen_mins / 180.0) * 0.8
        bed_hour_float = float(np.clip(rng.normal(base_bed_hour, 0.85), 21.0, 27.5))
        bed_mins_total = int(round(bed_hour_float * 60))
        bed_dt = datetime.datetime.combine(
            log_date, datetime.time(0, 0)
        ) + datetime.timedelta(minutes=bed_mins_total)

        latency = int(
            np.clip(
                10
                + (10 if caffeine_late else 0)
                + screen_mins * 0.08
                + stress * 2.2
                + rng.normal(0, 4),
                5,
                60,
            )
        )

        # Sample sleep duration covering deprivation, optimal, and oversleep regimes
        duration = float(
            np.clip(
                rng.normal(target_hrs - 0.5 - 0.15 * (stress - 3), 1.15),
                4.0,
                10.0,
            )
        )
        duration = round(duration, 2)
        wake_dt = bed_dt + datetime.timedelta(minutes=latency + int(round(duration * 60)))

        # Compute trailing 3-day sleep debt prior to mood evaluation
        recent_debt = sum(trailing_deficits[-3:])
        deficit = max(0.0, target_hrs - duration)
        trailing_deficits.append(deficit)

        # Physiological mood model (1.0 - 5.0 latent score)
        duration_penalty = 0.42 * ((duration - target_hrs) ** 2)
        cycle_alignment = math.cos(2.0 * math.pi * (duration / 1.5))  # +1 at 1.5h multiples
        cycle_bonus = 0.25 * cycle_alignment

        bed_clock_hrs = (bed_dt.hour + bed_dt.minute / 60.0)
        if bed_clock_hrs < 12:
            bed_clock_hrs += 24.0
        circadian_penalty = 0.12 * max(0.0, bed_clock_hrs - 24.0) ** 1.3

        temp_penalty = 0.0
        if ambient_temp > 27.0:
            temp_penalty = 0.09 * (ambient_temp - 27.0)
        elif ambient_temp < 18.0:
            temp_penalty = 0.08 * (18.0 - ambient_temp)

        latent_mood = (
            4.55
            - duration_penalty
            + cycle_bonus
            - circadian_penalty
            - 0.14 * min(recent_debt, 6.0)
            - (0.45 if caffeine_late else 0.0)
            - 0.005 * screen_mins
            - 0.22 * (stress - 2)
            + (0.28 if exercised else 0.0)
            - temp_penalty
            + float(rng.normal(0.0, 0.24))
        )
        mood = int(np.clip(round(latent_mood), 1, 5))

        if mood >= 4:
            note = "Felt refreshed and alert in the morning"
        elif mood == 3:
            note = "Average night, felt okay after waking up"
        else:
            note = "Woke up tired and groggy after restless sleep"

        records.append(
            {
                "log_date": log_date.isoformat(),
                "bedtime": bed_dt.isoformat(),
                "waketime": wake_dt.isoformat(),
                "duration_hrs": duration,
                "mood": mood,
                "sleep_latency_mins": latency,
                "caffeine_late": caffeine_late,
                "screen_mins": screen_mins,
                "stress_level": stress,
                "exercised": exercised,
                "ambient_temp_c": ambient_temp,
                "notes": note,
                "source": "synthetic",
            }
        )

    return pd.DataFrame(records)
