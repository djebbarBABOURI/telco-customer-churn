import joblib
import pandas as pd
from sklearn.model_selection import GridSearchCV
from .clf_compare import make_pipeline
from ..config import MODELS, OUT
from ..features.split import get_split

GRIDS = {
    "logistic": {"model__C": [0.01, 0.1, 1, 10]},
    "knn": {"model__n_neighbors": [15, 31, 61]},
    "random_forest": {"model__max_depth": [6, 10, None]},
    "gradient_boosting": {"model__learning_rate": [0.03, 0.1], "model__max_depth": [2, 3]},
}


def run():
    Xtr, _, ytr, _ = get_split()
    best = pd.read_csv(OUT / "scores_classification.csv", index_col=0).index[0]
    search = GridSearchCV(make_pipeline(best), GRIDS[best], cv=5, scoring="roc_auc").fit(Xtr, ytr)
    print(best, search.best_params_, round(search.best_score_, 3))
    joblib.dump(search.best_estimator_, MODELS / "churn.joblib")


if __name__ == "__main__":
    run()