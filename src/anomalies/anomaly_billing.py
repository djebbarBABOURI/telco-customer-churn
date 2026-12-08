import pandas as pd
from sklearn.model_selection import cross_val_predict
from ..data.cleaning import load_clean
from ..config import OUT
from ..regression.reg_compare import get_data, make_pipeline


def run():
    X, y = get_data()
    best = pd.read_csv(OUT / "scores_regression.csv", index_col=0).index[0]
    expected = cross_val_predict(make_pipeline(best), X, y, cv=5)
    res = load_clean()[["customerID", "MonthlyCharges"]].assign(attendu=expected.round(2))
    res["ecart"] = res["MonthlyCharges"] - res["attendu"]
    seuil = 3 * res["ecart"].std()
    suspects = res[res["ecart"].abs() > seuil].sort_values("ecart", key=abs, ascending=False)
    suspects.to_csv(OUT / "anomalies_facturation.csv", index=False)
    print(len(suspects), f"écarts supérieurs à {seuil:.2f}")


if __name__ == "__main__":
    run()