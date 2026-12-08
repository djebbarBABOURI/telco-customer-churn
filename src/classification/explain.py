import joblib
import pandas as pd
from sklearn.inspection import permutation_importance
from ..config import MODELS, OUT, RS, save_fig
from ..features.split import get_split


def run():
    _, Xte, _, yte = get_split()
    model = joblib.load(MODELS / "churn.joblib")
    r = permutation_importance(model, Xte, yte, scoring="roc_auc", n_repeats=10, random_state=RS)
    imp = pd.Series(r.importances_mean, index=Xte.columns).sort_values(ascending=False)
    imp.to_csv(OUT / "importances.csv")
    print(imp.head(8).round(4))
    imp.head(10)[::-1].plot.barh()
    save_fig("importances")


if __name__ == "__main__":
    run()