from sklearn.model_selection import train_test_split
from ..data.cleaning import load_clean
from ..config import RS
from .features import add_features


def get_xy():
    df = add_features(load_clean())
    return df.drop(columns=["customerID", "Churn"]), df["Churn"]


def get_split():
    X, y = get_xy()
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=RS)