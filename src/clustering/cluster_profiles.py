import pandas as pd
import seaborn as sns
from sklearn.cluster import AgglomerativeClustering, KMeans
from src.clustering.cluster_select import COLS, get_matrix
from src.config import OUT, RS, save_fig


def run():
    df, X = get_matrix()
    best = pd.read_csv(OUT / "scores_clustering.csv").iloc[0]
    k = int(best["k"])
    algo = KMeans(k, n_init=10, random_state=RS) if best["algo"] == "kmeans" else AgglomerativeClustering(k)
    df["segment"] = algo.fit_predict(X)
    profil = df.groupby("segment")[COLS + ["Churn"]].mean()
    profil["clients"] = df["segment"].value_counts()
    profil.to_csv(OUT / "profils_segments.csv")
    df[["customerID", "segment"]].to_csv(OUT / "segments.csv", index=False)
    print(profil.round(2))
    sns.scatterplot(data=df, x="tenure", y="MonthlyCharges", hue="segment", palette="tab10", s=10)
    save_fig("segments")


if __name__ == "__main__":
    run()