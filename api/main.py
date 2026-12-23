import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from api.schemas import Client, Prediction
from src.explainability.shap_analysis import ChurnExplainer
from src.inference import load_model, load_threshold, predict_proba, prepare
from src.retention.prioritize import expected_gain, priority_level

logger = logging.getLogger("api")


@asynccontextmanager
async def lifespan(app):
    try:
        app.state.model = load_model()
        app.state.explainer = ChurnExplainer(app.state.model)
    except Exception:
        logger.exception("Chargement du modèle impossible")
        app.state.model = None
    app.state.threshold = load_threshold()
    yield


app = FastAPI(title="Telecom Retention Intelligence", lifespan=lifespan)


@app.exception_handler(Exception)
async def unexpected_error(request, exc):
    logger.exception("Erreur inattendue")
    return JSONResponse(status_code=500, content={"detail": "Erreur interne"})


def get_model(request: Request):
    if request.app.state.model is None:
        raise HTTPException(503, "Modèle indisponible : lancez `python main.py`")
    return request.app.state.model


@app.get("/health")
def health(request: Request):
    ok = request.app.state.model is not None
    return {"status": "ok" if ok else "degraded", "model_loaded": ok}


@app.post("/predict", response_model=Prediction)
def predict(client: Client, request: Request, model=Depends(get_model)):
    proba = predict_proba(model, client.model_dump())
    seuil = request.app.state.threshold
    return Prediction(probabilite=round(proba, 4), seuil=seuil, a_risque=proba >= seuil)



@app.post("/explain")
def explain(client: Client, request: Request, model=Depends(get_model)):
    data = client.model_dump()
    result = request.app.state.explainer.explain_one(prepare(data))
    result["probabilite"] = round(predict_proba(model, data), 4)
    return result


@app.post("/prioritize")
def prioritize(client: Client, model=Depends(get_model)):
    proba = predict_proba(model, client.model_dump())
    gain = expected_gain(proba, client.MonthlyCharges)
    return {"probabilite": round(proba, 4), "gain_estime": round(gain, 2),
            "priorite": priority_level(gain)}