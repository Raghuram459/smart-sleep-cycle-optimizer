"""Tests for synthetic data generation, ML training, persistence, and recommendations."""

from __future__ import annotations

import datetime
from pathlib import Path

from src.database import SleepRepository
from src.ml.recommender import SleepMLService
from src.ml.synthetic_data import generate_synthetic_sleep_data
from src.ml.trainer import load_bundle, save_bundle, train_models


def test_synthetic_generator_bounds() -> None:
    df = generate_synthetic_sleep_data(n_samples=120, seed=42, age=20)
    assert len(df) == 120
    assert df["mood"].between(1, 5).all()
    assert df["duration_hrs"].between(4.0, 10.0).all()
    assert (df["source"] == "synthetic").all()


def test_ml_training_cv_and_persistence(tmp_path: Path) -> None:
    bundle = train_models(n_synthetic=220, age=20)
    selected = bundle.metrics["selected_regressor"]
    r2 = bundle.metrics["regression_benchmarks"][selected]["r2"]
    silhouette = bundle.metrics["clustering"]["silhouette_score"]

    assert r2 > 0.45
    assert silhouette > 0.1
    assert len(bundle.cluster_labels_map) == 3

    save_bundle(bundle, models_dir=tmp_path)
    loaded = load_bundle(models_dir=tmp_path)
    assert loaded is not None
    assert loaded.regressor_name == bundle.regressor_name


def test_recommender_ranking_and_analytics(tmp_path: Path) -> None:
    repo = SleepRepository(db_path=tmp_path / "sleep.db")
    profile = repo.get_or_create_profile()
    ml = SleepMLService(models_dir=tmp_path / "models")

    anchor = datetime.datetime(2026, 3, 20, 23, 0)
    recs = ml.recommend_schedules(
        mode="sleep_now",
        anchor_time=anchor,
        repo=repo,
        profile=profile,
        screen_mins=20,
        stress_level=2,
        exercised=True,
    )
    assert len(recs) == 4
    assert recs[0].score >= recs[-1].score
    assert 1.0 <= recs[0].predicted_mood <= 5.0

    analytics = ml.analyze_history(repo, profile)
    assert analytics["count"] == 0
