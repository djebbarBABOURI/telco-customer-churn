from src.data.cleaning import load_clean


def test_clean():
    df = load_clean()
    assert len(df) == 7043
    assert df["customerID"].is_unique
    assert df["TotalCharges"].isna().sum() == 0
    assert set(df["Churn"]) == {0, 1}