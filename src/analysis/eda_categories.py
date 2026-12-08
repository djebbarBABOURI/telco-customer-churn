import matplotlib.pyplot as plt
import seaborn as sns
from ..data.cleaning import load_clean
from ..config import save_fig


def run():
    df = load_clean()
    cols = ["Contract", "InternetService", "PaymentMethod", "TechSupport"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for col, ax in zip(cols, axes.flat):
        rates = df.groupby(col)["Churn"].mean().sort_values()
        print(rates.round(3), "\n")
        sns.barplot(x=rates.values, y=rates.index, ax=ax)
        ax.set_title(f"Taux de churn par {col}")
    plt.tight_layout()
    save_fig("churn_categories")


if __name__ == "__main__":
    run()