"""Unit tests for pure SQLite SleepRepository."""

from __future__ import annotations

import datetime
from pathlib import Path

from src.database import SleepRepository
from src.models import SleepLog


def test_profile_creation_and_update(tmp_path: Path) -> None:
    repo = SleepRepository(db_path=tmp_path / "test.db")
    profile = repo.get_or_create_profile()
    assert profile.age == 20

    updated = repo.update_profile(
        name="Raghuram", age=19, city="Chennai", avg_latency_mins=12
    )
    assert updated.name == "Raghuram"
    assert updated.avg_latency_mins == 12
    assert repo.get_or_create_profile().city == "Chennai"


def test_sleep_log_crud(tmp_path: Path) -> None:
    repo = SleepRepository(db_path=tmp_path / "test.db")
    log = SleepLog(
        log_date=datetime.date(2026, 3, 15),
        bedtime=datetime.datetime(2026, 3, 15, 23, 0),
        waketime=datetime.datetime(2026, 3, 16, 6, 30),
        mood=4,
        caffeine_late=False,
        screen_mins=20,
        stress_level=2,
        exercised=True,
        ambient_temp_c=23.5,
        notes="Great night",
    )
    saved = repo.add_log(log)
    assert saved.id is not None
    assert repo.count_logs() == 1

    logs = repo.get_logs()
    assert len(logs) == 1
    assert logs[0].duration_hrs == 7.5
    assert logs[0].exercised is True

    df = repo.get_dataframe()
    assert len(df) == 1
    assert df["mood"].iloc[0] == 4

    assert repo.delete_log(saved.id) is True
    assert repo.count_logs() == 0
    assert repo.delete_log(saved.id) is False
