"""
Diabetes 30-Day Readmission Predictor — Flask backend.
Sarah Yasser (221001902)

Loads the pipeline + companion artifacts at startup and exposes:
  GET  /         -> form
  POST /predict  -> form + result card

The artifact filenames are namespaced with `sarah_readmit_*` so the project
can sit next to other ML projects in the same workspace without colliding.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, render_template, request


PROJECT_DIR = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Artifacts loaded once at import time
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Artifacts:
    """Bundle of everything the saved notebook produced."""
    pipeline: object
    feature_order: list
    threshold: float
    options: dict
    defaults: dict
    numeric_features: list
    categorical_features: list
    metrics: dict
    rows: int


def _load_artifacts(folder: Path) -> Artifacts:
    pipeline = joblib.load(folder / "sarah_readmit_model.pkl")
    feature_order = joblib.load(folder / "sarah_readmit_features.pkl")
    threshold = float(joblib.load(folder / "sarah_readmit_threshold.pkl"))
    raw_meta = json.loads((folder / "sarah_readmit_metadata.json").read_text(encoding="utf-8"))
    return Artifacts(
        pipeline=pipeline,
        feature_order=list(feature_order),
        threshold=threshold,
        options=raw_meta["options"],
        defaults=raw_meta["defaults"],
        numeric_features=list(raw_meta["numeric_features"]),
        categorical_features=list(raw_meta["categorical_features"]),
        metrics=raw_meta["metrics"],
        rows=raw_meta["rows"],
    )


ART = _load_artifacts(PROJECT_DIR)


# Defaults shown in the form when a user hasn't picked anything yet. These are
# typed by hand from the most-frequent category of the cleaned dataset, so the
# form pre-fills to a "median patient" rather than to "Unknown" for everything.
PRESET_CATEGORICAL = {
    "race": "Caucasian",
    "gender": "Female",
    "admission_type_id": "1",
    "discharge_disposition_id": "1",
    "admission_source_id": "7",
    "max_glu_serum": "Unknown",
    "A1Cresult": "Unknown",
    "insulin": "No",
    "change": "No",
    "diabetesMed": "Yes",
    "medical_specialty": "Unknown",
    "payer_code": "Unknown",
}


# ---------------------------------------------------------------------------
# Form -> model row
# ---------------------------------------------------------------------------

def coerce_numeric(form, column: str) -> float:
    """Coerce form[column] to float, falling back to the column default."""
    raw = form.get(column, "")
    if raw == "" or raw is None:
        return float(ART.defaults.get(column, 0))
    try:
        return float(raw)
    except (TypeError, ValueError):
        return float(ART.defaults.get(column, 0))


def coerce_categorical(form, column: str) -> str:
    """Pick a categorical value, validated against the model's allowed list."""
    raw = form.get(column)
    allowed = ART.options[column]
    if raw and raw in allowed:
        return raw
    preset = PRESET_CATEGORICAL.get(column)
    return preset if preset in allowed else allowed[0]


def form_to_row(form) -> pd.DataFrame:
    """Translate request.form into a one-row dataframe in the right column order."""
    row = {}
    for col in ART.numeric_features:
        row[col] = coerce_numeric(form, col)
    for col in ART.categorical_features:
        row[col] = coerce_categorical(form, col)
    return pd.DataFrame([row])[ART.feature_order]


# ---------------------------------------------------------------------------
# Flask wiring
# ---------------------------------------------------------------------------

app = Flask(__name__)


def _base_context(**extra):
    base = dict(
        options=ART.options,
        defaults=ART.defaults,
        metrics=ART.metrics,
        rows=ART.rows,
        threshold=round(ART.threshold * 100, 1),
        categorical_defaults=PRESET_CATEGORICAL,
        numeric_features=ART.numeric_features,
        categorical_features=ART.categorical_features,
    )
    base.update(extra)
    return base


@app.route("/")
def home():
    return render_template("index.html", **_base_context())


@app.route("/predict", methods=["POST"])
def predict():
    form = request.form
    try:
        frame = form_to_row(form)
        probability = float(ART.pipeline.predict_proba(frame)[0, 1])
        is_readmit = probability >= ART.threshold

        result_label = (
            "Higher <30-Day Readmission Risk" if is_readmit
            else "Lower <30-Day Readmission Risk"
        )

        return render_template(
            "index.html",
            **_base_context(
                prediction=result_label,
                probability=round(probability * 100, 1),
                risk="high" if is_readmit else "low",
                form_data=form,
            ),
        )
    except Exception as exc:  # surfaced in the UI's error card
        return render_template(
            "index.html",
            **_base_context(error=str(exc), form_data=form),
        )


if __name__ == "__main__":
    app.run(debug=True, port=5000)
