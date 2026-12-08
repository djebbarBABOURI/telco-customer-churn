import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from ..config import OUT, RS
from ..features.preprocessing import build_preprocessor
from ..features.split import get_split

MODELS_CLF = {
    "baseline": DummyClassifier(strategy="prior"),
    "logistic": LogisticRegression(max_iter=2000),
    "knn": KNeighborsClassifier(31),
    "random_forest": RandomForestClassifier(min_samples_leaf=5, random_state=RS),
    "gradient_boosting": GradientBoostingClassifier(random_state=RS),
}


def make_pipeline(name):
    return Pipeline([("prep", build_preprocessor()), ("model", MODELS_CLF[name])])


def run():
    Xtr, _, ytr, _ = get_split()
    cv = StratifiedKFold(5, shuffle=True, random_state=RS)
    rows = {}
    for name in MODELS_CLF:
        r = cross_validate(make_pipeline(name), Xtr, ytr, cv=cv,
                           scoring=["roc_auc", "average_precision"])
        rows[name] = {"roc_auc": r["test_roc_auc"].mean(),
                      "avg_precision": r["test_average_precision"].mean()}
    res = pd.DataFrame(rows).T.sort_values("roc_auc", ascending=False)
    res.to_csv(OUT / "scores_classification.csv")
    print(res.round(3))


if __name__ == "__main__":
    run()