from src.data.cleaning import load_clean
from src.config import SERVICES


def build_baskets():
    df = load_clean()
    baskets = (df[SERVICES] == "Yes")
    for col in ["InternetService", "Contract", "PaymentMethod"]:
        for value in df[col].unique():
            baskets[f"{col}={value}"] = df[col] == value
    baskets["Churn"] = df["Churn"] == 1
    return baskets