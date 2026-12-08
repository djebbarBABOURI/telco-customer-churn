import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score
from ..config import MODELS, OUT, save_fig
from .reg_compare import get_split, make_pipeline


def run():
    Xtr, Xte, ytr, yte = get_split()
    best = pd.read_csv(OUT / "scores_regression.csv", index_col=0).index[0]
    model = make_pipeline(best).fit(Xtr, ytr)
    pred = model.predict(Xte)
    print(best, "R2 :", round(r2_score(yte, pred), 3), "MAE :", round(mean_absolute_error(yte, pred), 2))
    joblib.dump(model, MODELS / "charges.joblib")
    plt.scatter(yte, pred, s=8)
    plt.axline((50, 50), slope=1, color="red")
    plt.xlabel("Réel")
    plt.ylabel("Prédit")
    save_fig("regression")


if __name__ == "__main__":
    run()