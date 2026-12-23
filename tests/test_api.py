import pytest
from fastapi.testclient import TestClient

from api.main import app

CLIENT = {
    "gender": "Female", "SeniorCitizen": "No", "Partner": "No", "Dependents": "No",
    "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
    "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 75.0,
}


@pytest.fixture(scope="module")
def api(model):
    with TestClient(app) as client:
        yield client


def test_health(api):
    assert api.get("/health").json() == {"status": "ok", "model_loaded": True}


@pytest.mark.parametrize("route", ["/predict", "/explain", "/prioritize"])
def test_routes(api, route):
    response = api.post(route, json=CLIENT)
    assert response.status_code == 200
    assert 0 <= response.json()["probabilite"] <= 1


@pytest.mark.parametrize("change", [
    {"tenure": -1}, {"Contract": "Weekly"}, {"InternetService": "No"}, {"inconnu": 1}])
def test_entrees_invalides(api, change):
    assert api.post("/predict", json={**CLIENT, **change}).status_code == 422