"""Pure SQLite persistence layer for user profiles and sleep logs."""

from __future__ import annotations

import datetime
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import pandas as pd

from src.config import (
    DB_PATH,
    DEFAULT_AGE,
    DEFAULT_CITY,
    DEFAULT_LATENCY_MINS,
    DEFAULT_USER_NAME,
)
from src.models import SleepLog, UserProfile


class SleepRepository:
    """SQLite repository managing user profiles and nightly sleep logs."""

    def __init__(self, db_path: Path | str = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    name TEXT NOT NULL,
                    age INTEGER NOT NULL,
                    city TEXT NOT NULL,
                    avg_latency_mins INTEGER NOT NULL DEFAULT 15,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sleep_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    log_date TEXT NOT NULL,
                    bedtime TEXT NOT NULL,
                    waketime TEXT NOT NULL,
                    duration_hrs REAL NOT NULL,
                    mood INTEGER NOT NULL,
                    sleep_latency_mins INTEGER NOT NULL DEFAULT 15,
                    caffeine_late INTEGER NOT NULL DEFAULT 0,
                    screen_mins INTEGER NOT NULL DEFAULT 30,
                    stress_level INTEGER NOT NULL DEFAULT 3,
                    exercised INTEGER NOT NULL DEFAULT 0,
                    ambient_temp_c REAL,
                    notes TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_sleep_logs_date
                    ON sleep_logs (log_date, id);
                """
            )

    def get_or_create_profile(self) -> UserProfile:
        """Fetch the primary user profile, creating defaults on first run."""
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE id = 1").fetchone()
            if row is not None:
                return UserProfile(
                    id=row["id"],
                    name=row["name"],
                    age=row["age"],
                    city=row["city"],
                    avg_latency_mins=row["avg_latency_mins"],
                    updated_at=row["updated_at"],
                )

            now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
            conn.execute(
                """
                INSERT INTO users (id, name, age, city, avg_latency_mins, updated_at)
                VALUES (1, ?, ?, ?, ?, ?)
                """,
                (DEFAULT_USER_NAME, DEFAULT_AGE, DEFAULT_CITY, DEFAULT_LATENCY_MINS, now_iso),
            )
            return UserProfile(
                id=1,
                name=DEFAULT_USER_NAME,
                age=DEFAULT_AGE,
                city=DEFAULT_CITY,
                avg_latency_mins=DEFAULT_LATENCY_MINS,
                updated_at=now_iso,
            )

    def update_profile(
        self,
        name: str,
        age: int,
        city: str,
        avg_latency_mins: int = DEFAULT_LATENCY_MINS,
    ) -> UserProfile:
        """Validate and persist updated user profile settings."""
        profile = UserProfile(
            id=1,
            name=name,
            age=age,
            city=city,
            avg_latency_mins=avg_latency_mins,
            updated_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        )
        self.get_or_create_profile()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE users
                SET name = ?, age = ?, city = ?, avg_latency_mins = ?, updated_at = ?
                WHERE id = 1
                """,
                (
                    profile.name,
                    profile.age,
                    profile.city,
                    profile.avg_latency_mins,
                    profile.updated_at,
                ),
            )
        return profile

    def add_log(self, log: SleepLog) -> SleepLog:
        """Insert a new sleep log record into SQLite."""
        created_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO sleep_logs (
                    log_date, bedtime, waketime, duration_hrs, mood,
                    sleep_latency_mins, caffeine_late, screen_mins,
                    stress_level, exercised, ambient_temp_c, notes, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    log.log_date.isoformat(),
                    log.bedtime.isoformat(),
                    log.waketime.isoformat(),
                    log.duration_hrs,
                    log.mood,
                    log.sleep_latency_mins,
                    int(log.caffeine_late),
                    log.screen_mins,
                    log.stress_level,
                    int(log.exercised),
                    log.ambient_temp_c,
                    log.notes,
                    created_at,
                ),
            )
            log.id = cursor.lastrowid
            log.created_at = created_at
        return log

    def delete_log(self, log_id: int) -> bool:
        """Delete a sleep log by primary key; return True if a row was removed."""
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM sleep_logs WHERE id = ?", (log_id,))
            return cursor.rowcount > 0

    def get_logs(self, limit: int | None = None) -> list[SleepLog]:
        """Return sleep logs ordered newest first."""
        query = "SELECT * FROM sleep_logs ORDER BY log_date DESC, id DESC"
        params: tuple[int, ...] = ()
        if limit is not None:
            query += " LIMIT ?"
            params = (limit,)

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()

        return [self._row_to_log(row) for row in rows]

    def count_logs(self) -> int:
        """Return total number of recorded sleep logs."""
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM sleep_logs").fetchone()
            return int(row["cnt"]) if row else 0

    def get_dataframe(self) -> pd.DataFrame:
        """Return all logs ordered chronologically as a pandas DataFrame."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM sleep_logs ORDER BY log_date ASC, id ASC"
            ).fetchall()

        if not rows:
            return pd.DataFrame()

        records = [dict(row) for row in rows]
        df = pd.DataFrame(records)
        df["caffeine_late"] = df["caffeine_late"].astype(bool)
        df["exercised"] = df["exercised"].astype(bool)
        return df

    @staticmethod
    def _row_to_log(row: sqlite3.Row) -> SleepLog:
        return SleepLog(
            id=row["id"],
            log_date=datetime.date.fromisoformat(row["log_date"]),
            bedtime=datetime.datetime.fromisoformat(row["bedtime"]),
            waketime=datetime.datetime.fromisoformat(row["waketime"]),
            duration_hrs=float(row["duration_hrs"]),
            mood=int(row["mood"]),
            sleep_latency_mins=int(row["sleep_latency_mins"]),
            caffeine_late=bool(row["caffeine_late"]),
            screen_mins=int(row["screen_mins"]),
            stress_level=int(row["stress_level"]),
            exercised=bool(row["exercised"]),
            ambient_temp_c=(
                float(row["ambient_temp_c"])
                if row["ambient_temp_c"] is not None
                else None
            ),
            notes=row["notes"],
            created_at=row["created_at"],
        )
