import seaborn as sns
from ..data.cleaning import load_clean
from ..config import save_fig


def run():
    df = load_clean()
    print(df["Churn"].value_counts(normalize=True).round(3))
    sns.countplot(data=df, x="Churn")
    save_fig("churn_distribution")


if __name__ == "__main__":
    run()