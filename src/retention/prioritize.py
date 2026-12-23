import joblib
from sklearn.model_selection import cross_val_predict
from src.data.cleaning import load_clean
from src.config import MODELS, OUT
from src.features.split import get_xy

SUCCES, COUT_OFFRE = 0.30, 50
GAIN_HAUTE_PRIORITE = 150

def expected_gain(proba, monthly):
    return proba * SUCCES * monthly * 12 - COUT_OFFRE



def priority_level(gain):
    if gain >= GAIN_HAUTE_PRIORITE:
        return "haute"
    return "moyenne" if gain > 0 else "faible"

def run():
    X, y = get_xy()
    model = joblib.load(MODELS / "churn.joblib")
    # hors échantillon : aucun client n'est noté par un modèle qui l'a vu
    proba = cross_val_predict(model, X, y, cv=5, method="predict_proba")[:, 1]
    df = load_clean()
    res = df[["customerID", "Contract", "MonthlyCharges"]].assign(proba=proba.round(3))
    res["gain"] = expected_gain(res["proba"], res["MonthlyCharges"]).round(2)
    res["priorite"] = res["gain"].map(priority_level)
    # tous les clients : distribution des risques du tableau de bord
    res.assign(churn=df["Churn"]).to_csv(OUT / "scores_clients.csv", index=False)
    res = res[(df["Churn"] == 0) & (res["gain"] > 0)].sort_values("gain", ascending=False)
    res.to_csv(OUT / "clients_prioritaires.csv", index=False)
    print(len(res), "clients actifs rentables à contacter")


if __name__ == "__main__":
    run()