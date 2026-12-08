"""ML inference, cycle ranking, sleep analytics, and explainability service."""

from __future__ import annotations

import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import CANDIDATE_CYCLES, CYCLE_DURATION_MINS, MODELS_DIR
from src.database import SleepRepository
from src.features import (
    build_feature_matrix,
    build_single_feature_row,
    circadian_consistency_score,
    compute_circadian_std_series,
    compute_sleep_debt_series,
    score_note_sentiment,
    shifted_bedtime_hours,
    time_to_minutes,
)
from src.ml.trainer import (
    ANOMALY_FEATURES,
    CLUSTER_FEATURES,
    PREDICTION_FEATURES,
    SleepMLBundle,
    load_bundle,
    mood_to_recovery_tier,
    train_and_save_from_repo,
)
from src.models import (
    CycleRecommendation,
    PredictionResult,
    UserProfile,
    target_sleep_for_age,
)


class SleepMLService:
    """Facade wrapping trained scikit-learn pipelines for inference and analytics."""

    def __init__(self, models_dir: Path = MODELS_DIR) -> None:
        self.models_dir = Path(models_dir)
        self._bundle: SleepMLBundle | None = load_bundle(self.models_dir)

    def ensure_ready(self, repo: SleepRepository) -> SleepMLBundle:
        """Load cached ML models or train bootstrap models on first run."""
        if self._bundle is None:
            self._bundle = train_and_save_from_repo(repo, models_dir=self.models_dir)
        return self._bundle

    def retrain(self, repo: SleepRepository) -> dict[str, Any]:
        """Force full model retraining incorporating the latest SQLite logs."""
        self._bundle = train_and_save_from_repo(repo, models_dir=self.models_dir)
        return self.get_metrics(repo)

    def get_metrics(self, repo: SleepRepository) -> dict[str, Any]:
        """Return cross-validation benchmarks, cluster info, and feature importances."""
        bundle = self.ensure_ready(repo)
        return {
            **bundle.metrics,
            "feature_importances": bundle.feature_importances,
        }

    def _trailing_context(
        self, repo: SleepRepository, age: int
    ) -> tuple[float, float, float]:
        """Compute current trailing 3d sleep debt, 7d sleep debt, and bedtime std."""
        df = repo.get_dataframe()
        if df.empty:
            return 0.0, 0.0, 0.4

        target = target_sleep_for_age(age)
        durations = df["duration_hrs"].astype(float)
        debt_3d = float(compute_sleep_debt_series(durations, target, window=3).iloc[-1])
        debt_7d = float(compute_sleep_debt_series(durations, target, window=7).iloc[-1])

        bed_dt = pd.to_datetime(df["bedtime"])
        bed_mins = bed_dt.dt.hour * 60.0 + bed_dt.dt.minute
        bed_shifted = bed_mins.map(shifted_bedtime_hours)
        std_7d = float(compute_circadian_std_series(bed_shifted, window=7).iloc[-1])
        return round(debt_3d, 2), round(debt_7d, 2), round(std_7d, 2)

    @staticmethod
    def _explain_drivers(
        *,
        duration_hrs: float,
        target_hrs: float,
        caffeine_late: bool,
        screen_mins: int,
        stress_level: int,
        exercised: bool,
        ambient_temp_c: float | None,
        sleep_debt_3d: float,
    ) -> list[str]:
        """Generate concise, grounded explanations for predicted sleep recovery."""
        drivers: list[str] = []
        diff = duration_hrs - target_hrs
        if abs(diff) <= 0.6:
            drivers.append(f"Duration ({duration_hrs:.1f}h) aligns well with your {target_hrs:.1f}h target.")
        elif diff < -0.6:
            drivers.append(f"Duration ({duration_hrs:.1f}h) is {abs(diff):.1f}h short of target.")
        else:
            drivers.append(f"Duration ({duration_hrs:.1f}h) exceeds target by {diff:.1f}h.")

        if caffeine_late:
            drivers.append("Late caffeine reduces deep sleep recovery.")
        if screen_mins >= 60:
            drivers.append(f"High pre-bed screen time ({screen_mins}m) delays melatonin onset.")
        if stress_level >= 4:
            drivers.append("Elevated stress increases risk of fragmented cycles.")
        if exercised:
            drivers.append("Daily exercise supports deeper slow-wave sleep.")
        if sleep_debt_3d >= 2.0:
            drivers.append(f"Carrying {sleep_debt_3d:.1f}h recent 3-day sleep debt.")
        if ambient_temp_c is not None and (ambient_temp_c > 28 or ambient_temp_c < 18):
            drivers.append(f"Ambient temp ({ambient_temp_c:.0f}°C) is outside optimal 18–26°C range.")
        return drivers[:4]

    def predict_night(
        self,
        *,
        repo: SleepRepository,
        profile: UserProfile,
        bedtime: datetime.datetime,
        waketime: datetime.datetime,
        duration_hrs: float,
        sleep_latency_mins: int | None = None,
        caffeine_late: bool = False,
        screen_mins: int = 30,
        stress_level: int = 3,
        exercised: bool = False,
        ambient_temp_c: float | None = None,
    ) -> PredictionResult:
        """Predict morning mood and recovery risk tier for a planned sleep session."""
        bundle = self.ensure_ready(repo)
        latency = (
            profile.avg_latency_mins
            if sleep_latency_mins is None
            else sleep_latency_mins
        )
        debt_3d, debt_7d, std_7d = self._trailing_context(repo, profile.age)

        feat_df = build_single_feature_row(
            bedtime=bedtime,
            waketime=waketime,
            duration_hrs=duration_hrs,
            sleep_latency_mins=latency,
            caffeine_late=caffeine_late,
            screen_mins=screen_mins,
            stress_level=stress_level,
            exercised=exercised,
            ambient_temp_c=ambient_temp_c,
            sleep_debt_3d=debt_3d,
            sleep_debt_7d=debt_7d,
            circadian_std_7d=std_7d,
        )[PREDICTION_FEATURES]

        raw_mood = float(bundle.mood_regressor.predict(feat_df)[0])
        predicted_mood = round(max(1.0, min(5.0, raw_mood)), 2)

        proba_values = bundle.risk_classifier.predict_proba(feat_df)[0]
        classes = bundle.risk_classifier.classes_
        risk_probs = {
            str(cls): round(float(prob), 3) for cls, prob in zip(classes, proba_values)
        }
        recovery_tier = mood_to_recovery_tier(predicted_mood)

        drivers = self._explain_drivers(
            duration_hrs=duration_hrs,
            target_hrs=target_sleep_for_age(profile.age),
            caffeine_late=caffeine_late,
            screen_mins=screen_mins,
            stress_level=stress_level,
            exercised=exercised,
            ambient_temp_c=ambient_temp_c,
            sleep_debt_3d=debt_3d,
        )
        return PredictionResult(
            predicted_mood=predicted_mood,
            recovery_tier=recovery_tier,
            risk_probabilities=risk_probs,
            drivers=drivers,
        )

    def compare_habit_changes(
        self,
        *,
        repo: SleepRepository,
        profile: UserProfile,
        bedtime: datetime.datetime,
        duration_hrs: float,
        sleep_latency_mins: int,
        caffeine_late: bool,
        screen_mins: int,
        stress_level: int,
        exercised: bool,
        ambient_temp_c: float | None,
    ) -> dict[str, Any]:
        """Rank one-at-a-time sleep habit scenarios by predicted mood change."""
        target_hrs = target_sleep_for_age(profile.age)
        bundle = self.ensure_ready(repo)

        def predict_scenario(
            *,
            duration: float = duration_hrs,
            latency: int = sleep_latency_mins,
            caffeine: bool = caffeine_late,
            screen: int = screen_mins,
            stress: int = stress_level,
        ) -> float:
            waketime = bedtime + datetime.timedelta(
                minutes=latency + int(round(duration * 60))
            )
            result = self.predict_night(
                repo=repo,
                profile=profile,
                bedtime=bedtime,
                waketime=waketime,
                duration_hrs=duration,
                sleep_latency_mins=latency,
                caffeine_late=caffeine,
                screen_mins=screen,
                stress_level=stress,
                exercised=exercised,
                ambient_temp_c=ambient_temp_c,
            )
            return result.predicted_mood

        baseline = predict_scenario()
        scenarios: list[dict[str, Any]] = []

        def add_scenario(
            title: str,
            change: str,
            **updated_inputs: Any,
        ) -> None:
            predicted_mood = predict_scenario(**updated_inputs)
            scenarios.append(
                {
                    "title": title,
                    "change": change,
                    "predicted_mood": predicted_mood,
                    "mood_delta": round(predicted_mood - baseline, 2),
                }
            )

        if duration_hrs < target_hrs:
            extra_sleep = round(min(0.5, target_hrs - duration_hrs), 2)
            if extra_sleep >= 0.15:
                add_scenario(
                    "Extend sleep",
                    f"Compare {duration_hrs + extra_sleep:.2f} hours with the current {duration_hrs:.2f} hours.",
                    duration=round(duration_hrs + extra_sleep, 2),
                )

        if screen_mins >= 20:
            reduced_screen = max(0, screen_mins - 30)
            add_scenario(
                "Reduce pre-bed screen time",
                f"Compare {reduced_screen} minutes with the current {screen_mins} minutes.",
                screen=reduced_screen,
            )

        if caffeine_late:
            add_scenario(
                "Remove late caffeine",
                "Compare the plan with late caffeine switched off.",
                caffeine=False,
            )

        if stress_level > 1:
            add_scenario(
                "Lower the stress input",
                f"Compare stress level {stress_level - 1} with the current level {stress_level}.",
                stress=stress_level - 1,
            )

        if sleep_latency_mins >= 10:
            reduced_latency = max(0, sleep_latency_mins - 10)
            add_scenario(
                "Shorten sleep-onset latency",
                f"Compare {reduced_latency} minutes to fall asleep with {sleep_latency_mins} minutes.",
                latency=reduced_latency,
            )

        scenarios.sort(key=lambda item: item["mood_delta"], reverse=True)
        metrics = bundle.metrics
        return {
            "baseline_predicted_mood": baseline,
            "baseline_recovery_tier": mood_to_recovery_tier(baseline),
            "scenarios": scenarios,
            "personalization_mode": metrics.get("personalization_mode", "Unknown"),
            "personal_nights": int(metrics.get("user_samples", 0)),
            "method_note": (
                "One modeled input changes at a time. These model comparisons show "
                "associations in the training data, not proven cause and effect."
            ),
        }

    def recommend_schedules(
        self,
        *,
        mode: str,
        anchor_time: datetime.datetime,
        repo: SleepRepository,
        profile: UserProfile,
        caffeine_late: bool = False,
        screen_mins: int = 30,
        stress_level: int = 3,
        exercised: bool = False,
        ambient_temp_c: float | None = None,
    ) -> list[CycleRecommendation]:
        """Generate and ML-rank 90-minute sleep cycle options for sleep_now or wake_up."""
        latency_delta = datetime.timedelta(minutes=profile.avg_latency_mins)
        target_hrs = target_sleep_for_age(profile.age)
        recommendations: list[CycleRecommendation] = []

        for cycles in CANDIDATE_CYCLES:
            duration_hrs = round((cycles * CYCLE_DURATION_MINS) / 60.0, 2)
            sleep_span = datetime.timedelta(minutes=cycles * CYCLE_DURATION_MINS)

            if mode == "sleep_now":
                bedtime = anchor_time
                waketime = anchor_time + latency_delta + sleep_span
            else:
                waketime = anchor_time
                bedtime = anchor_time - latency_delta - sleep_span

            pred = self.predict_night(
                repo=repo,
                profile=profile,
                bedtime=bedtime,
                waketime=waketime,
                duration_hrs=duration_hrs,
                sleep_latency_mins=profile.avg_latency_mins,
                caffeine_late=caffeine_late,
                screen_mins=screen_mins,
                stress_level=stress_level,
                exercised=exercised,
                ambient_temp_c=ambient_temp_c,
            )

            # Composite ranking blends predicted mood and closeness to age target
            age_alignment_bonus = max(0.0, 1.0 - abs(duration_hrs - target_hrs) * 0.2)
            composite = round(pred.predicted_mood + 0.35 * age_alignment_bonus, 3)

            recommendations.append(
                CycleRecommendation(
                    cycles=cycles,
                    duration_hrs=duration_hrs,
                    bedtime=bedtime,
                    waketime=waketime,
                    predicted_mood=pred.predicted_mood,
                    recovery_tier=pred.recovery_tier,
                    score=composite,
                    drivers=pred.drivers,
                )
            )

        recommendations.sort(key=lambda r: r.score, reverse=True)
        return recommendations

    def analyze_history(
        self, repo: SleepRepository, profile: UserProfile
    ) -> dict[str, Any]:
        """Compute analytics, rolling sleep debt, KMeans archetypes, and IsolationForest flags."""
        df = repo.get_dataframe()
        if df.empty:
            return {
                "count": 0,
                "summary": {
                    "avg_duration": 0.0,
                    "avg_mood": 0.0,
                    "target_duration": target_sleep_for_age(profile.age),
                    "sleep_debt_7d": 0.0,
                    "circadian_consistency": 100.0,
                    "anomaly_count": 0,
                },
                "cluster_distribution": {},
                "insights": [
                    "No sleep logs recorded yet. Log your first night to unlock personal pattern clustering and sleep-debt tracking!"
                ],
                "records": [],
            }

        bundle = self.ensure_ready(repo)
        X_all = build_feature_matrix(df, age=profile.age)

        cluster_ids = bundle.cluster_pipeline.predict(X_all[CLUSTER_FEATURES])
        anomaly_flags = bundle.anomaly_pipeline.predict(X_all[ANOMALY_FEATURES])

        records: list[dict[str, Any]] = []
        cluster_counts: dict[str, int] = {}
        anomaly_count = 0

        for idx, row in df.iterrows():
            cid = int(cluster_ids[idx])
            archetype = bundle.cluster_labels_map.get(cid, f"Cluster {cid}")
            cluster_counts[archetype] = cluster_counts.get(archetype, 0) + 1

            is_anomaly = bool(anomaly_flags[idx] == -1)
            if is_anomaly:
                anomaly_count += 1

            bed_dt = datetime.datetime.fromisoformat(str(row["bedtime"]))
            wake_dt = datetime.datetime.fromisoformat(str(row["waketime"]))
            records.append(
                {
                    "id": int(row["id"]),
                    "log_date": str(row["log_date"]),
                    "bedtime": bed_dt.isoformat(),
                    "waketime": wake_dt.isoformat(),
                    "bedtime_display": bed_dt.strftime("%I:%M %p"),
                    "waketime_display": wake_dt.strftime("%I:%M %p"),
                    "bedtime_hour": round(time_to_minutes(bed_dt) / 60.0, 2),
                    "duration_hrs": float(row["duration_hrs"]),
                    "mood": int(row["mood"]),
                    "sleep_latency_mins": int(row["sleep_latency_mins"]),
                    "caffeine_late": bool(row["caffeine_late"]),
                    "screen_mins": int(row["screen_mins"]),
                    "stress_level": int(row["stress_level"]),
                    "exercised": bool(row["exercised"]),
                    "ambient_temp_c": (
                        float(row["ambient_temp_c"])
                        if pd.notna(row["ambient_temp_c"])
                        else None
                    ),
                    "notes": str(row["notes"]),
                    "note_sentiment": score_note_sentiment(str(row["notes"])),
                    "sleep_debt_7d": round(float(X_all.loc[idx, "sleep_debt_7d"]), 2),
                    "archetype": archetype,
                    "is_anomaly": is_anomaly,
                }
            )

        avg_duration = round(float(df["duration_hrs"].mean()), 2)
        avg_mood = round(float(df["mood"].mean()), 2)
        latest_debt_7d = round(float(X_all["sleep_debt_7d"].iloc[-1]), 2)
        latest_std_7d = float(X_all["circadian_std_7d"].iloc[-1])
        consistency = circadian_consistency_score(latest_std_7d)
        target = target_sleep_for_age(profile.age)

        insights: list[str] = []
        if latest_debt_7d > 4.0:
            insights.append(
                f"You have accumulated {latest_debt_7d:.1f} hrs of 7-day sleep debt. Aim for an extra 45–60 min tonight."
            )
        elif avg_duration >= target - 0.5:
            insights.append(
                f"Great consistency: your average {avg_duration:.1f}h sleep aligns with your {target:.1f}h age target."
            )
        if consistency < 65.0:
            insights.append(
                f"Circadian consistency is {consistency}/100 — anchoring bedtime within +/- 30 mins will boost REM efficiency."
            )
        if df["screen_mins"].mean() > 50:
            insights.append(
                "Average pre-bed screen exposure exceeds 50 mins; trimming screens by 20 mins improves predicted morning mood."
            )
        if anomaly_count > 0:
            insights.append(
                f"IsolationForest flagged {anomaly_count} atypical night(s) for review."
            )
        if not insights:
            insights.append("Sleep rhythm and recovery metrics look balanced across recent logs.")

        return {
            "count": len(records),
            "summary": {
                "avg_duration": avg_duration,
                "avg_mood": avg_mood,
                "target_duration": target,
                "sleep_debt_7d": latest_debt_7d,
                "circadian_consistency": consistency,
                "anomaly_count": anomaly_count,
            },
            "cluster_distribution": cluster_counts,
            "insights": insights,
            "records": list(reversed(records)),
        }
