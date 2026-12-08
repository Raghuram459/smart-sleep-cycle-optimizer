"""FastAPI REST endpoints for planning, logging, analytics, and ML inference."""

from __future__ import annotations

import datetime
from typing import Any

from fastapi import APIRouter, HTTPException, Request, status

from src.api.schemas import (
    AnalyticsResponse,
    CycleOptionResponse,
    HabitCoachResponse,
    HealthResponse,
    ProfileResponse,
    ProfileUpdateRequest,
    RecommendationResponse,
    SimulateRequest,
    SimulateResponse,
    SleepLogCreateRequest,
    SleepLogResponse,
    SleepNowRequest,
    WakeUpRequest,
    WeatherResponse,
    parse_flexible_time,
)
from src.database import SleepRepository
from src.ml.recommender import SleepMLService
from src.models import SleepLog, compute_duration_hrs, target_sleep_for_age
from src.weather import get_weather_context

router = APIRouter(prefix="/api", tags=["Sleep Optimizer API"])


def _get_repo(request: Request) -> SleepRepository:
    return request.app.state.repo


def _get_ml(request: Request) -> SleepMLService:
    return request.app.state.ml_service


def _log_to_response(log: SleepLog) -> SleepLogResponse:
    return SleepLogResponse(
        id=log.id or 0,
        log_date=log.log_date.isoformat(),
        bedtime_iso=log.bedtime.isoformat(),
        waketime_iso=log.waketime.isoformat(),
        bedtime_display=log.bedtime.strftime("%I:%M %p"),
        waketime_display=log.waketime.strftime("%I:%M %p"),
        duration_hrs=float(log.duration_hrs or 0.0),
        mood=log.mood,
        sleep_latency_mins=log.sleep_latency_mins,
        caffeine_late=log.caffeine_late,
        screen_mins=log.screen_mins,
        stress_level=log.stress_level,
        exercised=log.exercised,
        ambient_temp_c=log.ambient_temp_c,
        notes=log.notes,
    )


@router.get("/health", response_model=HealthResponse)
def health_check(request: Request) -> HealthResponse:
    repo = _get_repo(request)
    ml = _get_ml(request)
    metrics = ml.get_metrics(repo)
    return HealthResponse(
        status="ok",
        logs_count=repo.count_logs(),
        ml_ready=True,
        personalization_mode=str(metrics.get("personalization_mode", "Ready")),
    )


@router.get("/profile", response_model=ProfileResponse)
def get_profile(request: Request) -> ProfileResponse:
    profile = _get_repo(request).get_or_create_profile()
    return ProfileResponse(
        id=profile.id,
        name=profile.name,
        age=profile.age,
        city=profile.city,
        avg_latency_mins=profile.avg_latency_mins,
        target_sleep_hrs=target_sleep_for_age(profile.age),
        updated_at=profile.updated_at,
    )


@router.put("/profile", response_model=ProfileResponse)
def update_profile(payload: ProfileUpdateRequest, request: Request) -> ProfileResponse:
    repo = _get_repo(request)
    try:
        profile = repo.update_profile(
            name=payload.name,
            age=payload.age,
            city=payload.city,
            avg_latency_mins=payload.avg_latency_mins,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=422, detail=str(exc)
        ) from exc

    return ProfileResponse(
        id=profile.id,
        name=profile.name,
        age=profile.age,
        city=profile.city,
        avg_latency_mins=profile.avg_latency_mins,
        target_sleep_hrs=target_sleep_for_age(profile.age),
        updated_at=profile.updated_at,
    )


@router.get("/weather", response_model=WeatherResponse)
def fetch_weather(request: Request, city: str | None = None) -> WeatherResponse:
    profile = _get_repo(request).get_or_create_profile()
    weather = get_weather_context(city or profile.city)
    return WeatherResponse(
        city=weather.city,
        temp_c=weather.temp_c,
        tip=weather.tip,
        status=weather.status,
    )


def _format_recommendations(
    recs: list[Any],
) -> list[CycleOptionResponse]:
    return [
        CycleOptionResponse(
            cycles=r.cycles,
            duration_hrs=r.duration_hrs,
            bedtime_iso=r.bedtime.isoformat(),
            waketime_iso=r.waketime.isoformat(),
            bedtime_display=r.bedtime.strftime("%I:%M %p"),
            waketime_display=r.waketime.strftime("%I:%M %p"),
            predicted_mood=r.predicted_mood,
            recovery_tier=r.recovery_tier,
            score=r.score,
            drivers=r.drivers,
        )
        for r in recs
    ]


@router.post("/recommend/sleep-now", response_model=RecommendationResponse)
def recommend_sleep_now(
    payload: SleepNowRequest, request: Request
) -> RecommendationResponse:
    repo = _get_repo(request)
    ml = _get_ml(request)
    profile = repo.get_or_create_profile()

    if payload.anchor_time:
        try:
            parsed = parse_flexible_time(payload.anchor_time)
            anchor = datetime.datetime.combine(datetime.date.today(), parsed)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
            ) from exc
    else:
        anchor = datetime.datetime.now().replace(second=0, microsecond=0)

    weather = get_weather_context(profile.city)
    effective_temp = (
        payload.ambient_temp_c if payload.ambient_temp_c is not None else weather.temp_c
    )

    recs = ml.recommend_schedules(
        mode="sleep_now",
        anchor_time=anchor,
        repo=repo,
        profile=profile,
        caffeine_late=payload.caffeine_late,
        screen_mins=payload.screen_mins,
        stress_level=payload.stress_level,
        exercised=payload.exercised,
        ambient_temp_c=effective_temp,
    )

    return RecommendationResponse(
        mode="sleep_now",
        anchor_display=anchor.strftime("%I:%M %p"),
        weather=WeatherResponse(
            city=weather.city,
            temp_c=weather.temp_c,
            tip=weather.tip,
            status=weather.status,
        ),
        recommendations=_format_recommendations(recs),
    )


@router.post("/recommend/wake-up", response_model=RecommendationResponse)
def recommend_wake_up(
    payload: WakeUpRequest, request: Request
) -> RecommendationResponse:
    repo = _get_repo(request)
    ml = _get_ml(request)
    profile = repo.get_or_create_profile()

    try:
        wake_t = parse_flexible_time(payload.wake_time)
    except ValueError as exc:
        raise HTTPException(
            status_code=422, detail=str(exc)
        ) from exc

    tomorrow = datetime.date.today() + datetime.timedelta(days=1)
    anchor = datetime.datetime.combine(tomorrow, wake_t)

    weather = get_weather_context(profile.city)
    effective_temp = (
        payload.ambient_temp_c if payload.ambient_temp_c is not None else weather.temp_c
    )

    recs = ml.recommend_schedules(
        mode="wake_up",
        anchor_time=anchor,
        repo=repo,
        profile=profile,
        caffeine_late=payload.caffeine_late,
        screen_mins=payload.screen_mins,
        stress_level=payload.stress_level,
        exercised=payload.exercised,
        ambient_temp_c=effective_temp,
    )

    return RecommendationResponse(
        mode="wake_up",
        anchor_display=anchor.strftime("%I:%M %p"),
        weather=WeatherResponse(
            city=weather.city,
            temp_c=weather.temp_c,
            tip=weather.tip,
            status=weather.status,
        ),
        recommendations=_format_recommendations(recs),
    )


@router.get("/logs", response_model=list[SleepLogResponse])
def list_logs(request: Request, limit: int | None = None) -> list[SleepLogResponse]:
    logs = _get_repo(request).get_logs(limit=limit)
    return [_log_to_response(log) for log in logs]


@router.post("/logs", response_model=SleepLogResponse, status_code=status.HTTP_201_CREATED)
def create_log(payload: SleepLogCreateRequest, request: Request) -> SleepLogResponse:
    repo = _get_repo(request)
    try:
        bed_t = parse_flexible_time(payload.bedtime)
        wake_t = parse_flexible_time(payload.waketime)
        bed_dt = datetime.datetime.combine(payload.log_date, bed_t)
        wake_dt = datetime.datetime.combine(payload.log_date, wake_t)
        duration_hrs = compute_duration_hrs(bed_dt, wake_dt)

        log = SleepLog(
            log_date=payload.log_date,
            bedtime=bed_dt,
            waketime=wake_dt,
            duration_hrs=duration_hrs,
            mood=payload.mood,
            sleep_latency_mins=payload.sleep_latency_mins,
            caffeine_late=payload.caffeine_late,
            screen_mins=payload.screen_mins,
            stress_level=payload.stress_level,
            exercised=payload.exercised,
            ambient_temp_c=payload.ambient_temp_c,
            notes=payload.notes.strip(),
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=422, detail=str(exc)
        ) from exc

    saved = repo.add_log(log)
    return _log_to_response(saved)


@router.delete("/logs/{log_id}")
def remove_log(log_id: int, request: Request) -> dict[str, bool]:
    deleted = _get_repo(request).delete_log(log_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Sleep log {log_id} not found.",
        )
    return {"deleted": True}


@router.get("/analytics", response_model=AnalyticsResponse)
def get_analytics(request: Request) -> AnalyticsResponse:
    repo = _get_repo(request)
    ml = _get_ml(request)
    profile = repo.get_or_create_profile()
    data = ml.analyze_history(repo, profile)
    return AnalyticsResponse(**data)


@router.post("/ml/simulate", response_model=SimulateResponse)
def simulate_sleep(payload: SimulateRequest, request: Request) -> SimulateResponse:
    repo = _get_repo(request)
    ml = _get_ml(request)
    profile = repo.get_or_create_profile()

    try:
        bed_t = parse_flexible_time(payload.bedtime)
    except ValueError as exc:
        raise HTTPException(
            status_code=422, detail=str(exc)
        ) from exc

    bed_dt = datetime.datetime.combine(datetime.date.today(), bed_t)
    wake_dt = bed_dt + datetime.timedelta(
        minutes=payload.sleep_latency_mins + int(round(payload.duration_hrs * 60))
    )

    result = ml.predict_night(
        repo=repo,
        profile=profile,
        bedtime=bed_dt,
        waketime=wake_dt,
        duration_hrs=payload.duration_hrs,
        sleep_latency_mins=payload.sleep_latency_mins,
        caffeine_late=payload.caffeine_late,
        screen_mins=payload.screen_mins,
        stress_level=payload.stress_level,
        exercised=payload.exercised,
        ambient_temp_c=payload.ambient_temp_c,
    )

    return SimulateResponse(
        predicted_mood=result.predicted_mood,
        recovery_tier=result.recovery_tier,
        risk_probabilities=result.risk_probabilities,
        drivers=result.drivers,
        waketime_display=wake_dt.strftime("%I:%M %p"),
    )


@router.post("/ml/coach", response_model=HabitCoachResponse)
def compare_habit_changes(
    payload: SimulateRequest, request: Request
) -> HabitCoachResponse:
    """Compare small one-at-a-time changes against the current sleep plan."""
    repo = _get_repo(request)
    ml = _get_ml(request)
    profile = repo.get_or_create_profile()

    try:
        bed_t = parse_flexible_time(payload.bedtime)
    except ValueError as exc:
        raise HTTPException(
            status_code=422, detail=str(exc)
        ) from exc

    bedtime = datetime.datetime.combine(datetime.date.today(), bed_t)
    result = ml.compare_habit_changes(
        repo=repo,
        profile=profile,
        bedtime=bedtime,
        duration_hrs=payload.duration_hrs,
        sleep_latency_mins=payload.sleep_latency_mins,
        caffeine_late=payload.caffeine_late,
        screen_mins=payload.screen_mins,
        stress_level=payload.stress_level,
        exercised=payload.exercised,
        ambient_temp_c=payload.ambient_temp_c,
    )
    return HabitCoachResponse(**result)


@router.get("/ml/metrics")
def get_ml_metrics(request: Request) -> dict[str, Any]:
    return _get_ml(request).get_metrics(_get_repo(request))


@router.post("/ml/retrain")
def retrain_ml_models(request: Request) -> dict[str, Any]:
    return _get_ml(request).retrain(_get_repo(request))
