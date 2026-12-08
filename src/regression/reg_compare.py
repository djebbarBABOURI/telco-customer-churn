import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from ..data.cleaning import load_clean
from ..config import OUT, RS, SERVICES
from ..features.preprocessing import build_preprocessor

FEATURES = SERVICES + ["InternetService", "Contract", "PaymentMethod", "tenure"]
MODELS_REG = {
    "baseline": DummyRegressor(),
    "ridge": Ridge(),
    "random_forest": RandomForestRegressor(min_samples_leaf=3, random_state=RS),
    "gradient_boosting": GradientBoostingRegressor(random_state=RS),
}


def get_data():
    df = load_clean()
    return df[FEATURES], df["MonthlyCharges"]


def get_split():
    X, y = get_data()
    return train_test_split(X, y, test_size=0.2, random_state=RS)


def make_pipeline(name):
    return Pipeline([("prep", build_preprocessor()), ("model", MODELS_REG[name])])


def run():
    Xtr, _, ytr, _ = get_split()
    cv = KFold(5, shuffle=True, random_state=RS)
    rows = {}
    for name in MODELS_REG:
        r = cross_validate(make_pipeline(name), Xtr, ytr, cv=cv,
                           scoring=["r2", "neg_mean_absolute_error"])
        rows[name] = {"r2": r["test_r2"].mean(), "mae": -r["test_neg_mean_absolute_error"].mean()}
    res = pd.DataFrame(rows).T.sort_values("mae")
    res.to_csv(OUT / "scores_regression.csv")
    print(res.round(3))


if __name__ == "__main__":
    run()