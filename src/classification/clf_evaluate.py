import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import (PrecisionRecallDisplay, RocCurveDisplay, average_precision_score,
                             classification_report, roc_auc_score)
from ..config import MODELS, save_fig
from ..features.split import get_split


def run():
    _, Xte, _, yte = get_split()
    model = joblib.load(MODELS / "churn.joblib")
    proba = model.predict_proba(Xte)[:, 1]
    print("AUC :", round(roc_auc_score(yte, proba), 3))
    print("Précision moyenne :", round(average_precision_score(yte, proba), 3))
    print(classification_report(yte, proba >= 0.5))
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5))
    RocCurveDisplay.from_predictions(yte, proba, ax=a)
    PrecisionRecallDisplay.from_predictions(yte, proba, ax=b)
    save_fig("roc_pr")


if __name__ == "__main__":
    run()