"""Préparation et prédiction partagées : entraînement, API et SHAP."""
import json

import joblib
import pandas as pd

from .config import MODELS
from .features.features import add_features

MODEL_PATH = MODELS / "churn.joblib"
THRESHOLD_PATH = MODELS / "threshold.json"


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Modèle absent : lancez d'abord `python main.py`")
    return joblib.load(MODEL_PATH)


def load_threshold():
    if not THRESHOLD_PATH.exists():
        return 0.5
    return json.loads(THRESHOLD_PATH.read_text())["threshold"]


def prepare(client):
    """Transforme un client (dict brut) comme les données d'entraînement."""
    row = dict(client)
    row["SeniorCitizen"] = {0: "No", 1: "Yes"}.get(row["SeniorCitizen"], row["SeniorCitizen"])
    if row.get("TotalCharges") is None:
        row["TotalCharges"] = row["tenure"] * row["MonthlyCharges"]
    return add_features(pd.DataFrame([row]))


def predict_proba(model, client):
    X = prepare(client)[list(model.feature_names_in_)]
    return float(model.predict_proba(X)[0, 1])