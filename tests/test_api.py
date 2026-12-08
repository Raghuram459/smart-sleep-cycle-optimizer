"""End-to-end FastAPI TestClient integration tests."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app import create_app
from src.models import WeatherContext


def _build_test_client(tmp_path: Path, monkeypatch) -> TestClient:
    monkeypatch.setattr(
        "src.api.routes.get_weather_context",
        lambda city="Vellore": WeatherContext(
            city=city, temp_c=24.0, tip="Pleasant 24°C night.", status="ok"
        ),
    )
    app = create_app(
        db_path=tmp_path / "api_test.db",
        models_dir=tmp_path / "models",
    )
    return TestClient(app)


def test_health_and_profile_endpoints(tmp_path: Path, monkeypatch) -> None:
    client = _build_test_client(tmp_path, monkeypatch)

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["ml_ready"] is True

    upd = client.put(
        "/api/profile",
        json={"name": "Aarav", "age": 20, "city": "Vellore", "avg_latency_mins": 12},
    )
    assert upd.status_code == 200
    assert upd.json()["target_sleep_hrs"] == 8.0


def test_recommendations_and_simulation(tmp_path: Path, monkeypatch) -> None:
    client = _build_test_client(tmp_path, monkeypatch)

    sleep_now = client.post(
        "/api/recommend/sleep-now",
        json={"anchor_time": "23:00", "screen_mins": 15, "exercised": True},
    )
    assert sleep_now.status_code == 200
    assert len(sleep_now.json()["recommendations"]) == 4

    wake_up = client.post(
        "/api/recommend/wake-up",
        json={"wake_time": "06:30 AM", "caffeine_late": True},
    )
    assert wake_up.status_code == 200
    assert wake_up.json()["mode"] == "wake_up"

    sim = client.post(
        "/api/ml/simulate",
        json={"bedtime": "23:00", "duration_hrs": 7.5, "stress_level": 2},
    )
    assert sim.status_code == 200
    assert 1.0 <= sim.json()["predicted_mood"] <= 5.0


def test_logs_crud_analytics_and_validation(tmp_path: Path, monkeypatch) -> None:
    client = _build_test_client(tmp_path, monkeypatch)

    bad = client.post(
        "/api/logs",
        json={"bedtime": "invalid", "waketime": "06:30", "mood": 4},
    )
    assert bad.status_code == 422

    created = client.post(
        "/api/logs",
        json={
            "log_date": "2026-03-18",
            "bedtime": "23:15",
            "waketime": "06:45",
            "mood": 5,
            "exercised": True,
            "notes": "Felt refreshed and alert",
        },
    )
    assert created.status_code == 201
    log_id = created.json()["id"]

    analytics = client.get("/api/analytics")
    assert analytics.status_code == 200
    body = analytics.json()
    assert body["count"] == 1
    assert body["records"][0]["archetype"] in {
        "Optimal & Rested",
        "Sleep-Deprived",
        "Irregular / High Strain",
    }

    deleted = client.delete(f"/api/logs/{log_id}")
    assert deleted.status_code == 200
    assert client.get("/api/logs").json() == []


def test_habit_coach_and_personalized_retraining(tmp_path: Path, monkeypatch) -> None:
    client = _build_test_client(tmp_path, monkeypatch)
    plan = {
        "bedtime": "23:00",
        "duration_hrs": 7.0,
        "sleep_latency_mins": 30,
        "screen_mins": 60,
        "stress_level": 4,
        "caffeine_late": True,
    }

    comparison = client.post("/api/ml/coach", json=plan)
    assert comparison.status_code == 200
    coach = comparison.json()
    assert 1.0 <= coach["baseline_predicted_mood"] <= 5.0
    assert coach["personal_nights"] == 0
    assert len(coach["scenarios"]) >= 4
    deltas = [scenario["mood_delta"] for scenario in coach["scenarios"]]
    assert deltas == sorted(deltas, reverse=True)
    assert "not proven cause and effect" in coach["method_note"]

    logged = client.post(
        "/api/logs",
        json={
            "log_date": "2026-12-08",
            "bedtime": "23:00",
            "waketime": "06:30",
            "mood": 4,
            "sleep_latency_mins": 20,
            "screen_mins": 45,
            "stress_level": 3,
        },
    )
    assert logged.status_code == 201

    retrained = client.post("/api/ml/retrain")
    assert retrained.status_code == 200
    metrics = retrained.json()
    assert metrics["user_samples"] == 1
    assert metrics["total_training_samples"] == 401

    personalized = client.post("/api/ml/coach", json=plan)
    assert personalized.status_code == 200
    assert personalized.json()["personal_nights"] == 1
    assert "Hybrid Bootstrap" in personalized.json()["personalization_mode"]
