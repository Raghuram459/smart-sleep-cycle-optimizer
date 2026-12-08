# Smart Sleep Cycle Optimizer
# stillwell

**Smart Sleep Cycle Optimizer** is a student-built AIML project for recording sleep, exploring patterns, and trying simple sleep-plan scenarios. It uses FastAPI, SQLite, scikit-learn, and a small HTML/CSS/JavaScript dashboard.

The app is a learning prototype. Its mood estimates are not medical advice, and comparisons from the model do not prove that a habit causes a particular outcome.

## What the app does

- Stores a profile and nightly sleep logs in a local SQLite database.
- Ranks candidate sleep windows and estimates a planned night's morning mood and recovery tier.
- Compares one-at-a-time changes in the **Habit Coach**, such as less screen time or more sleep, against the current plan.
- Summarizes logged sleep duration, mood, recent sleep debt, and bedtime regularity.
- Groups logged nights with KMeans and flags unusual nights with Isolation Forest.
- Shows model evaluation metrics and feature importance in the ML studio.

## How the ML pipeline works

- On a fresh install, the trainer generates 400 reproducible synthetic nights so the app has a starting dataset.
- It compares Ridge regression with a Random Forest regressor using five-fold cross-validation, then uses the lower-MAE model to estimate mood.
- A Random Forest classifier estimates a recovery tier. KMeans and Isolation Forest provide pattern groups and unusual-night flags.
- When models are retrained, recorded nights are included. Personal nights receive 2x weight before there are 14 logs and 5x weight from 14 logs onward.
- The Habit Coach changes one modeled input at a time and sorts the resulting mood estimates. Treat these as model comparisons, not causal effects.
- Journal sentiment uses a small word list; it is rule-based text scoring, not a trained language model.

## Project layout

```text
app.py                  FastAPI app and static dashboard route
start_app.bat           Windows launcher
src/
  api/                  Request models and API routes
  ml/                   Synthetic data, training, and predictions
  database.py           SQLite profile and sleep-log storage
  features.py           Sleep feature engineering
  models.py             Domain models and age-based targets
  weather.py            Optional weather context
static/
  index.html            Dashboard layout
  styles.css            Dashboard styles
  app.js                Dashboard interactions and API calls
tests/                  API, database, feature, and ML checks
requirements.txt        Runtime dependencies
requirements-dev.txt    Test dependencies
```

## Run on Windows

Use Python 3.10 or newer. From PowerShell in the project folder:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Then double-click `start_app.bat`, or run:

```powershell
.\start_app.bat
```

The launcher starts the local server and opens the dashboard at [http://127.0.0.1:8000/](http://127.0.0.1:8000/). Keep the server window open while using the app; press `Ctrl+C` there to stop it.

Do not open `static/index.html` directly. FastAPI serves the dashboard's CSS, JavaScript, and `/api/*` endpoints.

The interactive API reference is at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

## Run checks

Install the development dependencies once:

```powershell
python -m pip install -r requirements-dev.txt
```

Run the test suite and the standalone ML training report:

```powershell
python -m pytest -q
python -m src.ml.trainer --verify
```

## Local files and GitHub

Sleep logs and profile settings are stored in `data/sleep_tracker.db`. Trained model bundles and their metrics are written under `models/`. These files are local app data and are ignored by Git; the app creates a new database and trains a cold-start model when needed. Keep the database on your computer if you want to retain your sleep history between runs.

For an interview demo, show how a sleep log flows into the history and analytics, then compare a plan in the Habit Coach. In the ML studio, explain the synthetic cold-start data, cross-validation, model choices, and the limits of the estimates.

