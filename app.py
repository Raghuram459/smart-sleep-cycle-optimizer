"""FastAPI application entry point serving REST endpoints and HTML/CSS/JS UI."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.api.routes import router as api_router
from src.config import DB_PATH, MODELS_DIR, STATIC_DIR
from src.database import SleepRepository
from src.ml.recommender import SleepMLService


def create_app(
    db_path: Path | str = DB_PATH,
    models_dir: Path | str = MODELS_DIR,
    static_dir: Path | str = STATIC_DIR,
) -> FastAPI:
    """Create and configure the FastAPI app with isolated dependencies."""
    application = FastAPI(
        title="stillwell — Personal Sleep Studio",
        description=(
            "A student AIML project for sleep journaling and pattern exploration. "
            "It uses SQLite, cyclical feature engineering, scikit-learn models, "
            "and one-variable-at-a-time counterfactual sleep-plan comparisons."
        ),
        version="2.0.0",
    )

    repo = SleepRepository(db_path=db_path)
    repo.get_or_create_profile()
    ml_service = SleepMLService(models_dir=Path(models_dir))

    application.state.repo = repo
    application.state.ml_service = ml_service
    application.include_router(api_router)

    static_path = Path(static_dir)
    if static_path.exists():
        application.mount("/static", StaticFiles(directory=static_path), name="static")

        @application.get("/", include_in_schema=False)
        def serve_index() -> FileResponse:
            return FileResponse(static_path / "index.html")

    return application


app = create_app()
