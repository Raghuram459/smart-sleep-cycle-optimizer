"""Centralized configuration and filesystem paths."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "sleep_tracker.db"
MODELS_DIR = BASE_DIR / "models"
STATIC_DIR = BASE_DIR / "static"

DEFAULT_USER_NAME = "Student"
DEFAULT_AGE = 20
DEFAULT_CITY = "Vellore"
DEFAULT_LATENCY_MINS = 15

CYCLE_DURATION_MINS = 90
CANDIDATE_CYCLES = (6, 5, 4, 3)

MIN_PERSONAL_NIGHTS_FOR_WEIGHTING = 14
PERSONAL_SAMPLE_WEIGHT = 5.0
SYNTHETIC_SAMPLE_COUNT = 400
RANDOM_STATE = 42
