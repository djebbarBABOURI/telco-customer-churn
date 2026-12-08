from src.regression.reg_compare import FEATURES
from src.features.split import get_split


def test_no_leakage():
    Xtr, Xte, _, _ = get_split()
    assert not {"Churn", "customerID"} & set(Xtr.columns)
    assert not set(Xtr.index) & set(Xte.index)
    assert not {"Churn", "TotalCharges", "MonthlyCharges"} & set(FEATURES)