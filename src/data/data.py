import pandas as pd
from ..config import RAW


def load_raw(path=RAW):
    return pd.read_csv(path)


if __name__ == "__main__":
    df = load_raw()
    print(df.shape)
    print(df.dtypes)