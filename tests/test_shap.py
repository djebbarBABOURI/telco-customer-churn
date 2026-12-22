import numpy as np

from src.explainability.shap_analysis import ChurnExplainer
from src.features.split import get_split


def test_shap_coherent_avec_le_pipeline(model):
    X = get_split()[1].head(20)
    values, base = ChurnExplainer(model).values(X)
    assert list(values.columns) == list(model.feature_names_in_)
    logit = base + values.sum(axis=1).to_numpy()
    np.testing.assert_allclose(1 / (1 + np.exp(-logit)),
                               model.predict_proba(X)[:, 1], atol=1e-4)