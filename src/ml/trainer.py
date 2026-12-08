"""ML model training, cross-validation benchmarking, clustering, and persistence."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score, root_mean_squared_error, silhouette_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    DEFAULT_AGE,
    MIN_PERSONAL_NIGHTS_FOR_WEIGHTING,
    MODELS_DIR,
    PERSONAL_SAMPLE_WEIGHT,
    RANDOM_STATE,
    SYNTHETIC_SAMPLE_COUNT,
)
from src.database import SleepRepository
from src.features import FEATURE_COLUMNS, build_feature_matrix
from src.ml.synthetic_data import generate_synthetic_sleep_data

# Pre-sleep and physiological features used for predictive models (excludes post-wake note sentiment to avoid leakage).
PREDICTION_FEATURES: list[str] = [
    col for col in FEATURE_COLUMNS if col != "note_sentiment"
]

CLUSTER_FEATURES: list[str] = [
    "duration_hrs",
    "sleep_latency_mins",
    "screen_mins",
    "stress_level",
    "sleep_debt_3d",
    "circadian_std_7d",
]

ANOMALY_FEATURES: list[str] = [
    "duration_hrs",
    "bed_sin",
    "bed_cos",
    "sleep_latency_mins",
    "screen_mins",
    "stress_level",
    "sleep_debt_7d",
]

BUNDLE_FILENAME = "sleep_ml_bundle.joblib"
METRICS_FILENAME = "metrics.json"


def mood_to_recovery_tier(mood: float | int) -> str:
    """Map numeric mood rating (1-5) into a recovery risk category."""
    if mood <= 2:
        return "High Risk"
    if mood <= 3.4:
        return "Moderate"
    return "Optimal"


@dataclass
class SleepMLBundle:
    """Container holding all trained scikit-learn pipelines and metadata."""

    mood_regressor: Pipeline
    regressor_name: str
    risk_classifier: Pipeline
    cluster_pipeline: Pipeline
    cluster_labels_map: dict[int, str]
    anomaly_pipeline: Pipeline
    feature_importances: dict[str, float]
    metrics: dict[str, Any]


def _prepare_training_frame(
    user_df: pd.DataFrame,
    age: int,
    n_synthetic: int = SYNTHETIC_SAMPLE_COUNT,
) -> tuple[pd.DataFrame, np.ndarray, int]:
    """Combine synthetic cold-start data with user logs and compute sample weights."""
    synth_df = generate_synthetic_sleep_data(n_samples=n_synthetic, age=age)
    user_count = len(user_df)

    if user_df.empty:
        combined = synth_df.copy()
        weights = np.ones(len(combined), dtype=float)
        return combined, weights, 0

    user_tagged = user_df.copy()
    user_tagged["source"] = "user"
    combined = pd.concat([synth_df, user_tagged], ignore_index=True)

    user_weight = (
        PERSONAL_SAMPLE_WEIGHT
        if user_count >= MIN_PERSONAL_NIGHTS_FOR_WEIGHTING
        else 2.0
    )
    weights = np.where(combined["source"] == "user", user_weight, 1.0)
    return combined, weights, user_count


def _label_kmeans_clusters(
    cluster_pipe: Pipeline, X_cluster: pd.DataFrame, cluster_ids: np.ndarray
) -> dict[int, str]:
    """Assign human-readable sleep archetype names based on cluster centroid stats."""
    work = X_cluster.copy()
    work["cluster"] = cluster_ids
    summary = work.groupby("cluster").mean()

    remaining = set(summary.index.tolist())
    labels: dict[int, str] = {}

    # 1. Best rest: highest duration minus stress penalty
    health_score = summary["duration_hrs"] - 0.5 * summary["stress_level"] - 0.01 * summary["screen_mins"]
    optimal_id = int(health_score.idxmax())
    labels[optimal_id] = "Optimal & Rested"
    remaining.remove(optimal_id)

    # 2. Highest sleep debt / shortest sleep
    if remaining:
        debt_sub = summary.loc[list(remaining)]
        deprived_id = int((debt_sub["sleep_debt_3d"] - debt_sub["duration_hrs"]).idxmax())
        labels[deprived_id] = "Sleep-Deprived"
        remaining.remove(deprived_id)

    # 3. Remaining cluster: irregular schedule / high screen or stress strain
    for cid in remaining:
        labels[int(cid)] = "Irregular / High Strain"

    return labels


def train_models(
    user_df: pd.DataFrame | None = None,
    age: int = DEFAULT_AGE,
    n_synthetic: int = SYNTHETIC_SAMPLE_COUNT,
) -> SleepMLBundle:
    """Train, cross-validate, and package all sleep ML pipelines."""
    user_df = user_df if user_df is not None else pd.DataFrame()
    combined_df, sample_weights, user_count = _prepare_training_frame(
        user_df=user_df, age=age, n_synthetic=n_synthetic
    )

    X_all = build_feature_matrix(combined_df, age=age)
    X_pred = X_all[PREDICTION_FEATURES]
    y_mood = combined_df["mood"].astype(float).to_numpy()
    y_tier = np.array([mood_to_recovery_tier(m) for m in y_mood])

    # 1. Benchmark Ridge vs RandomForestRegressor via 5-Fold CV
    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    candidates: dict[str, Pipeline] = {
        "Ridge": Pipeline(
            [("scaler", StandardScaler()), ("model", Ridge(alpha=1.0))]
        ),
        "RandomForestRegressor": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=160,
                        max_depth=9,
                        min_samples_leaf=3,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }

    regression_benchmarks: dict[str, dict[str, float]] = {}
    best_name = ""
    best_mae = float("inf")

    for name, pipe in candidates.items():
        preds = cross_val_predict(pipe, X_pred, y_mood, cv=kf)
        mae = float(mean_absolute_error(y_mood, preds))
        rmse = float(root_mean_squared_error(y_mood, preds))
        r2 = float(r2_score(y_mood, preds))
        regression_benchmarks[name] = {
            "mae": round(mae, 3),
            "rmse": round(rmse, 3),
            "r2": round(r2, 3),
        }
        if mae < best_mae:
            best_mae = mae
            best_name = name

    best_regressor = candidates[best_name]
    best_regressor.fit(X_pred, y_mood, model__sample_weight=sample_weights)

    # Extract feature importances (from RF for interpretability even if Ridge won)
    rf_for_imp = (
        best_regressor
        if best_name == "RandomForestRegressor"
        else candidates["RandomForestRegressor"].fit(
            X_pred, y_mood, model__sample_weight=sample_weights
        )
    )
    raw_imp = rf_for_imp.named_steps["model"].feature_importances_
    feature_importances = {
        feat: round(float(val), 4)
        for feat, val in sorted(
            zip(PREDICTION_FEATURES, raw_imp), key=lambda x: x[1], reverse=True
        )
    }

    # 2. Recovery Risk Classifier (Stratified 5-Fold CV)
    risk_classifier = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=160,
                    max_depth=9,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cls_preds = cross_val_predict(risk_classifier, X_pred, y_tier, cv=skf)
    cls_acc = float(accuracy_score(y_tier, cls_preds))
    cls_f1 = float(f1_score(y_tier, cls_preds, average="macro"))
    risk_classifier.fit(X_pred, y_tier, model__sample_weight=sample_weights)

    # 3. KMeans Sleep Archetype Clustering
    X_cluster = X_all[CLUSTER_FEATURES]
    cluster_pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("kmeans", KMeans(n_clusters=3, random_state=RANDOM_STATE, n_init=10)),
        ]
    )
    cluster_ids = cluster_pipeline.fit_predict(X_cluster)
    scaled_cluster = cluster_pipeline.named_steps["scaler"].transform(X_cluster)
    sil_score = float(silhouette_score(scaled_cluster, cluster_ids))
    cluster_labels_map = _label_kmeans_clusters(cluster_pipeline, X_cluster, cluster_ids)

    # 4. IsolationForest Anomaly Detector
    X_anom = X_all[ANOMALY_FEATURES]
    anomaly_pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("iso", IsolationForest(contamination=0.07, random_state=RANDOM_STATE)),
        ]
    )
    anomaly_pipeline.fit(X_anom)

    personalization_mode = (
        "Personalized (5x Weighted)"
        if user_count >= MIN_PERSONAL_NIGHTS_FOR_WEIGHTING
        else (
            f"Hybrid Bootstrap ({user_count}/{MIN_PERSONAL_NIGHTS_FOR_WEIGHTING} personal nights)"
            if user_count > 0
            else "Synthetic Cold-Start Bootstrap"
        )
    )

    metrics = {
        "total_training_samples": int(len(combined_df)),
        "synthetic_samples": int(n_synthetic),
        "user_samples": int(user_count),
        "personalization_mode": personalization_mode,
        "selected_regressor": best_name,
        "regression_benchmarks": regression_benchmarks,
        "classifier": {
            "model": "RandomForestClassifier",
            "accuracy": round(cls_acc, 3),
            "f1_macro": round(cls_f1, 3),
        },
        "clustering": {
            "model": "KMeans(k=3)",
            "silhouette_score": round(sil_score, 3),
            "archetypes": cluster_labels_map,
        },
        "anomaly_detector": {
            "model": "IsolationForest",
            "contamination": 0.07,
        },
    }

    return SleepMLBundle(
        mood_regressor=best_regressor,
        regressor_name=best_name,
        risk_classifier=risk_classifier,
        cluster_pipeline=cluster_pipeline,
        cluster_labels_map=cluster_labels_map,
        anomaly_pipeline=anomaly_pipeline,
        feature_importances=feature_importances,
        metrics=metrics,
    )


def save_bundle(bundle: SleepMLBundle, models_dir: Path = MODELS_DIR) -> Path:
    """Persist trained SleepMLBundle and human-readable metrics JSON."""
    models_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = models_dir / BUNDLE_FILENAME
    metrics_path = models_dir / METRICS_FILENAME

    joblib.dump(bundle, bundle_path)
    metrics_payload = {
        **bundle.metrics,
        "feature_importances": bundle.feature_importances,
    }
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    return bundle_path


def load_bundle(models_dir: Path = MODELS_DIR) -> SleepMLBundle | None:
    """Load persisted SleepMLBundle from disk if available."""
    bundle_path = models_dir / BUNDLE_FILENAME
    if not bundle_path.exists():
        return None
    return joblib.load(bundle_path)


def train_and_save_from_repo(
    repo: SleepRepository,
    models_dir: Path = MODELS_DIR,
    n_synthetic: int = SYNTHETIC_SAMPLE_COUNT,
) -> SleepMLBundle:
    """Train models using the repository's user profile and sleep logs, then save."""
    profile = repo.get_or_create_profile()
    user_df = repo.get_dataframe()
    bundle = train_models(user_df=user_df, age=profile.age, n_synthetic=n_synthetic)
    save_bundle(bundle, models_dir=models_dir)
    return bundle


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and verify Sleep ML models.")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run a synthetic training verification check and print evaluation metrics.",
    )
    args = parser.parse_args()

    bundle = train_models()
    if args.verify:
        print(json.dumps({**bundle.metrics, "feature_importances": bundle.feature_importances}, indent=2))
    else:
        path = save_bundle(bundle)
        print(f"Saved ML bundle to {path}")


if __name__ == "__main__":
    main()
