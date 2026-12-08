import pandas as pd
from .data import load_raw


def clean(df):
    df = df.drop_duplicates(subset="customerID").copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df.loc[df["tenure"] == 0, "TotalCharges"] = 0
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    df["Churn"] = df["Churn"].map({"No": 0, "Yes": 1})
    return df.reset_index(drop=True)


def load_clean():
    return clean(load_raw())


if __name__ == "__main__":
    print(load_clean().isna().sum().sum(), "valeur(s) manquante(s)")