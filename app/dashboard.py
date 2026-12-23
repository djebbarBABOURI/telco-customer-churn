import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import OUT  # noqa: E402
from src.retention.prioritize import COUT_OFFRE  # noqa: E402


def read_csv(name, **kwargs):
    path = OUT / name
    if not path.exists():
        st.error("Résultats absents. Lancez d'abord : python main.py")
        st.stop()
    return pd.read_csv(path, **kwargs)


def overview():
    st.title("Vue d'ensemble")
    clients = read_csv("scores_clients.csv")
    a, b, c = st.columns(3)
    a.metric("Clients", f"{len(clients):,}")
    b.metric("Churn observé", f"{clients['churn'].mean():.1%}")
    c.metric("Score moyen", f"{clients['proba'].mean():.1%}")
    st.subheader("Distribution des scores de risque")
    bins = pd.cut(clients["proba"], [i / 10 for i in range(11)], include_lowest=True)
    counts = bins.value_counts(sort=False)
    counts.index = [f"{i * 10}-{(i + 1) * 10} %" for i in range(10)]
    st.bar_chart(counts, x_label="Score", y_label="Clients", sort=False)


def prioritisation():
    st.title("Priorisation : qui contacter ?")
    clients = read_csv("clients_prioritaires.csv")
    maximum = len(clients) * COUT_OFFRE
    budget = st.slider("Budget", 0, maximum, min(10000, maximum), COUT_OFFRE)
    selection = clients.head(budget // COUT_OFFRE)
    a, b = st.columns(2)
    a.metric("Clients à contacter", len(selection))
    b.metric("Gain net estimé sur un an", f"{selection['gain'].sum():,.0f}")
    st.dataframe(selection, hide_index=True)
    st.download_button("Télécharger la liste", selection.to_csv(index=False), "a_contacter.csv")
    st.caption("Gain fondé sur des hypothèses : l'effet réel des offres n'est pas mesuré.")


def evaluation():
    st.title("Évaluation des modèles")
    st.subheader("Validation croisée")
    st.dataframe(read_csv("scores_classification.csv", index_col=0))
    metrics = OUT / "metrics_test.json"
    if metrics.exists():
        m = json.loads(metrics.read_text())
        a, b = st.columns(2)
        a.metric("ROC-AUC (test)", f"{m['roc_auc']:.3f}")
        b.metric("Précision moyenne (test)", f"{m['average_precision']:.3f}")
    if (OUT / "roc_pr.png").exists():
        st.image(str(OUT / "roc_pr.png"))


PAGES = {"Vue d'ensemble": overview, "Priorisation": prioritisation, "Évaluation": evaluation}

PAGES[st.sidebar.radio("Page", list(PAGES))]()