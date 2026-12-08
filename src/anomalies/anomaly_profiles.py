from sklearn.ensemble import IsolationForest
from ..data.cleaning import load_clean
from ..config import OUT, RS
from ..features.features import add_features


def run():
    df = add_features(load_clean())
    cols = ["tenure", "MonthlyCharges", "TotalCharges", "nb_services"]
    model = IsolationForest(contamination=0.02, random_state=RS)
    atypiques = df[model.fit_predict(df[cols]) == -1]
    atypiques[["customerID"] + cols].to_csv(OUT / "profils_atypiques.csv", index=False)
    print(len(atypiques), "profils atypiques à examiner")


if __name__ == "__main__":
    run()