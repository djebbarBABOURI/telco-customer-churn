import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import (PrecisionRecallDisplay, RocCurveDisplay, average_precision_score,
                             classification_report, roc_auc_score)
from ..config import MODELS, OUT, save_fig
from ..features.split import get_split
import json

def run():
    _, Xte, _, yte = get_split()
    model = joblib.load(MODELS / "churn.joblib")
    proba = model.predict_proba(Xte)[:, 1]
    print("AUC :", round(roc_auc_score(yte, proba), 3))
    print("Précision moyenne :", round(average_precision_score(yte, proba), 3))
    (OUT / "metrics_test.json").write_text(json.dumps({
        "roc_auc": float(roc_auc_score(yte, proba)),
        "average_precision": float(average_precision_score(yte, proba))}))
    print(classification_report(yte, proba >= 0.5))
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5))
    RocCurveDisplay.from_predictions(yte, proba, ax=a)
    PrecisionRecallDisplay.from_predictions(yte, proba, ax=b)
    save_fig("roc_pr")


if __name__ == "__main__":
    run()