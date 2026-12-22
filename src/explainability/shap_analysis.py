"""Explications SHAP du modèle de churn, au niveau des variables métier."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from ..config import OUT, RS, save_fig
from ..features.split import get_split
from ..inference import load_model


def _explainer(estimator, background):
    if hasattr(estimator, "coef_"):
        return shap.LinearExplainer(estimator, background)
    if hasattr(estimator, "estimators_"):
        return shap.TreeExplainer(estimator)
    raise TypeError(f"SHAP non pris en charge pour {type(estimator).__name__}")


class ChurnExplainer:
    def __init__(self, model):
        self.prep = model.named_steps["prep"]
        self.columns = list(model.feature_names_in_)
        self.encoded = list(self.prep.get_feature_names_out())
        Xtr = get_split()[0]
        background = self.prep.transform(Xtr.sample(200, random_state=RS))
        self.explainer = _explainer(model.named_steps["model"], background)

    def _source(self, encoded_name):
        """'cat__Contract_One year' -> 'Contract'."""
        name = encoded_name.split("__", 1)[1]
        return next(c for c in sorted(self.columns, key=len, reverse=True)
                    if name == c or name.startswith(c + "_"))

    def encoded_values(self, X):
        """Valeurs SHAP des colonnes encodées et valeur de base."""
        Z = self.prep.transform(X[self.columns])
        values = np.asarray(self.explainer.shap_values(Z))
        base = np.ravel(self.explainer.expected_value)
        if values.ndim == 3:  # random forest : une sortie par classe
            values = values[..., 1]
        return Z, values, float(base[-1])

    def values(self, X):
        """Valeurs SHAP regroupées par variable d'origine."""
        _, values, base = self.encoded_values(X)
        sources = [self._source(n) for n in self.encoded]
        grouped = pd.DataFrame(values, columns=sources, index=X.index)
        return grouped.T.groupby(level=0).sum().T[self.columns], base

    def explain_one(self, X, top=8):
        values, base = self.values(X)
        row = values.iloc[0]
        order = row.abs().sort_values(ascending=False).head(top).index
        factors = [{"variable": c,
                    "valeur": X.iloc[0][c].item() if hasattr(X.iloc[0][c], "item") else X.iloc[0][c],
                    "contribution": round(float(row[c]), 4),
                    "effet": "hausse" if row[c] > 0 else "baisse"}
                   for c in order]
        return {"valeur_base": round(base, 4), "facteurs": factors}

    def waterfall(self, X):
        """Figure waterfall d'un client."""
        values, base = self.values(X)
        explanation = shap.Explanation(
            values=values.iloc[0].to_numpy(), base_values=base,
            data=X[self.columns].iloc[0].to_numpy(dtype=object),
            feature_names=self.columns)
        plt.figure()
        shap.plots.waterfall(explanation, max_display=10, show=False)
        return plt.gcf()


def run():
    model = load_model()
    explainer = ChurnExplainer(model)
    Xte = get_split()[1]

    values, _ = explainer.values(Xte)
    importance = values.abs().mean().sort_values(ascending=False)
    importance.to_csv(OUT / "shap_importance.csv", header=["mean_abs_shap"])
    plt.figure()
    importance.head(12)[::-1].plot.barh()
    plt.xlabel("Moyenne des |valeurs SHAP| (log-cotes)")
    save_fig("shap_global")

    Z, encoded, _ = explainer.encoded_values(Xte)
    shap.summary_plot(encoded, Z, feature_names=explainer.encoded, show=False, max_display=15)
    save_fig("shap_summary")

    riskiest = int(np.argmax(model.predict_proba(Xte)[:, 1]))
    explainer.waterfall(Xte.iloc[[riskiest]])
    save_fig("shap_waterfall")
    print(importance.head(8).round(3))


if __name__ == "__main__":
    run()