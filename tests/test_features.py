import pandas as pd
from src.config import SERVICES
from src.features.features import add_features


def test_add_features():
    row = {s: "No" for s in SERVICES}
    row.update(PhoneService="Yes", TechSupport="Yes", tenure=3, PaymentMethod="Mailed check")
    out = add_features(pd.DataFrame([row])).iloc[0]
    assert out["nb_services"] == 2
    assert out["nouveau_client"] == "Yes"
    assert out["paiement_auto"] == "No"