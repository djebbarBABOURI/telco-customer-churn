import json
import joblib
import numpy as np
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import cross_val_predict
from ..config import MODELS
from ..features.split import get_split
from ..inference import THRESHOLD_PATH

COST_FN, COST_FP = 500, 100


def cost(y, proba, t):
    _, fp, fn, _ = confusion_matrix(y, proba >= t).ravel()
    return fn * COST_FN + fp * COST_FP


def run():
    Xtr, Xte, ytr, yte = get_split()
    model = joblib.load(MODELS / "churn.joblib")
    oof = cross_val_predict(model, Xtr, ytr, cv=5, method="predict_proba")[:, 1]
    best = min(np.arange(0.05, 0.96, 0.01), key=lambda t: cost(ytr, oof, t))
    THRESHOLD_PATH.write_text(json.dumps({"threshold": round(float(best), 2)}))
    proba = model.predict_proba(Xte)[:, 1]
    print(f"Seuil retenu : {best:.2f}")
    print("Coût test au seuil 0.50 :", cost(yte, proba, 0.5))
    print(f"Coût test au seuil {best:.2f} :", cost(yte, proba, best))


if __name__ == "__main__":
    run()