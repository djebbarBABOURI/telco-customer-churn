from ..config import SERVICES


def add_features(df):
    df = df.copy()
    df["nb_services"] = (df[SERVICES] == "Yes").sum(axis=1)
    df["paiement_auto"] = df["PaymentMethod"].str.contains("automatic").map({True: "Yes", False: "No"})
    df["nouveau_client"] = (df["tenure"] <= 12).map({True: "Yes", False: "No"})
    return df