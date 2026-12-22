import pytest

from src.inference import MODEL_PATH, load_model


@pytest.fixture(scope="session")
def model():
    # models/ n'est pas versionné : on entraîne si besoin (cas de la CI)
    if not MODEL_PATH.exists():
        from src.classification import clf_compare, clf_tune
        clf_compare.run()
        clf_tune.run()
    return load_model()