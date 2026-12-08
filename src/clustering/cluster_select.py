import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler
from src.data.cleaning import load_clean
from src.config import OUT, RS
from src.features.features import add_features

COLS = ["tenure", "MonthlyCharges", "nb_services"]


def get_matrix():
    df = add_features(load_clean())
    return df, StandardScaler().fit_transform(df[COLS])


def run():
    _, X = get_matrix()
    rows = []
    for k in range(2, 7):
        for name, algo in [("kmeans", KMeans(k, n_init=10, random_state=RS)),
                           ("agglo", AgglomerativeClustering(k))]:
            labels = algo.fit_predict(X)
            rows.append({"algo": name, "k": k, "silhouette": silhouette_score(X, labels),
                         "davies_bouldin": davies_bouldin_score(X, labels)})
    res = pd.DataFrame(rows).sort_values("silhouette", ascending=False)
    res.to_csv(OUT / "scores_clustering.csv", index=False)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    run()