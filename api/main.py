import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from api.schemas import Client, Prediction
from src.inference import load_model, load_threshold, predict_proba

logger = logging.getLogger("api")


@asynccontextmanager
async def lifespan(app):
    try:
        app.state.model = load_model()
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