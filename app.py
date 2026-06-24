from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", BASE_DIR / "pipeline_calories_burnt_final.joblib"))
DATA_PATH = BASE_DIR / "calories_burnt_prediction.csv"

MODEL_INPUT_COLUMNS = [
    "Gender",
    "Age",
    "Height",
    "Weight",
    "Duration",
    "Heart_Rate",
    "Body_Temp",
]

SELECTED_COLUMNS = [
    "Duration",
    "Heart_Rate",
    "Body_Temp",
    "Age",
    "Weight",
    "Gender",
]

PREDICTION_UNIT = "calorias"

NUMERIC_FIELDS = [
    {
        "name": "Age",
        "label": "Age",
        "unit": "anios",
        "min": 1,
        "max": 120,
        "step": 1,
        "help": "Edad de la persona.",
    },
    {
        "name": "Weight",
        "label": "Weight",
        "unit": "kg",
        "min": 20,
        "max": 250,
        "step": 0.1,
        "help": "Peso corporal.",
    },
    {
        "name": "Duration",
        "label": "Duration",
        "unit": "min",
        "min": 0,
        "max": 300,
        "step": 0.1,
        "help": "Duracion de la actividad fisica.",
    },
    {
        "name": "Heart_Rate",
        "label": "Heart_Rate",
        "unit": "bpm",
        "min": 40,
        "max": 220,
        "step": 0.1,
        "help": "Frecuencia cardiaca durante la actividad.",
    },
    {
        "name": "Body_Temp",
        "label": "Body_Temp",
        "unit": "C",
        "min": 35,
        "max": 43,
        "step": 0.1,
        "help": "Temperatura corporal registrada.",
    },
]

GENDER_OPTIONS = [
    {"value": "female", "label": "female"},
    {"value": "male", "label": "male"},
]

GENDER_MAP = {"female": 0.0, "male": 1.0}


class InputError(ValueError):
    pass


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"No se encontro el modelo: {MODEL_PATH}")
    return joblib.load(MODEL_PATH)


model = load_model()
app = Flask(__name__)


def load_defaults() -> dict[str, Any]:
    defaults: dict[str, Any] = {
        "Gender": "female",
        "Age": 39,
        "Height": 174.0,
        "Weight": 74.0,
        "Duration": 16.0,
        "Heart_Rate": 95.0,
        "Body_Temp": 40.2,
    }

    if DATA_PATH.exists():
        data = pd.read_csv(DATA_PATH)
        for field in NUMERIC_FIELDS:
            if field["name"] == "Age":
                defaults[field["name"]] = int(round(float(data[field["name"]].median())))
            else:
                defaults[field["name"]] = round(float(data[field["name"]].median()), 2)
        defaults["Height"] = round(float(data["Height"].median()), 2)
        defaults["Gender"] = str(data["Gender"].mode().iloc[0])

    return defaults


DEFAULT_VALUES = load_defaults()


def model_name() -> str:
    if hasattr(model, "named_steps") and "modelo" in model.named_steps:
        final_model = model.named_steps["modelo"]
        if hasattr(final_model, "regressor"):
            return type(final_model.regressor).__name__
        return type(final_model).__name__
    return type(model).__name__


def parse_float(payload: dict[str, Any], field_name: str) -> float:
    raw_value = payload.get(field_name)
    if raw_value is None or raw_value == "":
        raise InputError(f"Falta el campo requerido: {field_name}")

    try:
        value = float(raw_value)
    except (TypeError, ValueError) as exc:
        raise InputError(f"El campo {field_name} debe ser numerico") from exc

    if value < 0:
        raise InputError(f"El campo {field_name} no puede ser negativo")

    return value


def parse_int(payload: dict[str, Any], field_name: str) -> int:
    raw_value = payload.get(field_name)
    if raw_value is None or raw_value == "":
        raise InputError(f"Falta el campo requerido: {field_name}")

    try:
        value = float(raw_value)
    except (TypeError, ValueError) as exc:
        raise InputError(f"El campo {field_name} debe ser numerico") from exc

    if value < 0:
        raise InputError(f"El campo {field_name} no puede ser negativo")
    if not value.is_integer():
        raise InputError(f"El campo {field_name} debe ser un numero entero")

    return int(value)


def parse_gender(payload: dict[str, Any]) -> tuple[str, float]:
    raw_value = payload.get("Gender")
    if raw_value is None or raw_value == "":
        raise InputError("Falta el campo requerido: Gender")

    text_value = str(raw_value).strip().lower()
    if text_value in GENDER_MAP:
        return text_value, GENDER_MAP[text_value]

    try:
        numeric_value = float(text_value)
    except ValueError as exc:
        raise InputError("Gender debe ser female, male, 0 o 1") from exc

    if numeric_value == 0.0:
        return "female", 0.0
    if numeric_value == 1.0:
        return "male", 1.0

    raise InputError("Gender debe ser female, male, 0 o 1")


def build_features(payload: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    gender_label, gender_value = parse_gender(payload)

    values = {
        "Gender": gender_value,
        "Age": parse_int(payload, "Age"),
        "Height": float(payload.get("Height", DEFAULT_VALUES["Height"]) or DEFAULT_VALUES["Height"]),
        "Weight": parse_float(payload, "Weight"),
        "Duration": parse_float(payload, "Duration"),
        "Heart_Rate": parse_float(payload, "Heart_Rate"),
        "Body_Temp": parse_float(payload, "Body_Temp"),
    }

    display_values = {
        "Gender": gender_label,
        "Age": values["Age"],
        "Weight": values["Weight"],
        "Duration": values["Duration"],
        "Heart_Rate": values["Heart_Rate"],
        "Body_Temp": values["Body_Temp"],
    }

    return pd.DataFrame([values], columns=MODEL_INPUT_COLUMNS), display_values


def predict_one(payload: dict[str, Any]) -> tuple[float, dict[str, Any]]:
    features, display_values = build_features(payload)
    prediction = float(model.predict(features)[0])
    return prediction, display_values


@app.get("/")
def index():
    return render_template(
        "index.html",
        fields=NUMERIC_FIELDS,
        gender_options=GENDER_OPTIONS,
        values=DEFAULT_VALUES,
        prediction=None,
        prediction_unit=PREDICTION_UNIT,
        error=None,
        model_name=model_name(),
        selected_columns=SELECTED_COLUMNS,
    )


@app.post("/")
def predict_form():
    form_payload = dict(request.form)
    try:
        prediction, values = predict_one(form_payload)
        return render_template(
            "index.html",
            fields=NUMERIC_FIELDS,
            gender_options=GENDER_OPTIONS,
            values=values,
            prediction=round(prediction, 4),
            prediction_unit=PREDICTION_UNIT,
            error=None,
            model_name=model_name(),
            selected_columns=SELECTED_COLUMNS,
        )
    except InputError as exc:
        return render_template(
            "index.html",
            fields=NUMERIC_FIELDS,
            gender_options=GENDER_OPTIONS,
            values=form_payload,
            prediction=None,
            prediction_unit=PREDICTION_UNIT,
            error=str(exc),
            model_name=model_name(),
            selected_columns=SELECTED_COLUMNS,
        ), 400


@app.post("/predict")
def predict_api():
    payload = request.get_json(silent=True)
    if payload is None:
        return jsonify({"error": "Envia un JSON valido"}), 400

    try:
        if isinstance(payload, list):
            predictions = [predict_one(item)[0] for item in payload]
            return jsonify({"predictions": predictions, "unit": PREDICTION_UNIT})

        if not isinstance(payload, dict):
            raise InputError("El JSON debe ser un objeto o una lista de objetos")

        prediction, values = predict_one(payload)
        return jsonify(
            {
                "prediction": prediction,
                "prediction_text": f"{prediction:.4f} {PREDICTION_UNIT}",
                "unit": PREDICTION_UNIT,
                "input": values,
            }
        )
    except InputError as exc:
        return jsonify({"error": str(exc)}), 400


@app.get("/health")
def health():
    return jsonify(
        {
            "status": "ok",
            "model_file": MODEL_PATH.name,
            "model_type": model_name(),
            "selected_columns": SELECTED_COLUMNS,
            "prediction_unit": PREDICTION_UNIT,
        }
    )


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    host = os.getenv("HOST", "0.0.0.0")
    debug = os.getenv("FLASK_DEBUG", "0") == "1"
    app.run(host=host, port=port, debug=debug)
