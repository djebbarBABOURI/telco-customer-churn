import matplotlib.pyplot as plt
import seaborn as sns
from ..data.cleaning import load_clean
from ..config import save_fig

NUM = ["tenure", "MonthlyCharges", "TotalCharges"]


def run():
    df = load_clean()
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    for col, ax in zip(NUM, axes):
        sns.histplot(data=df, x=col, hue="Churn", ax=ax, stat="density", common_norm=False)
    save_fig("numeriques")
    sns.heatmap(df[NUM + ["Churn"]].corr(), annot=True, cmap="coolwarm")
    save_fig("correlations")


if __name__ == "__main__":
    run()