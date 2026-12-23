import json
import sys
from pathlib import Path
import os
import pandas as pd
import streamlit as st
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import OUT  # noqa: E402
from src.retention.prioritize import COUT_OFFRE  # noqa: E402


API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")


def call_api(route, client):
    try:
        response = requests.post(f"{API_URL}{route}", json=client, timeout=30)
    except requests.RequestException:
        st.error(f"API injoignable ({API_URL}). Lancez : uvicorn api.main:app")
        st.stop()
    if not response.ok:
        st.error(f"Erreur {response.status_code} : {response.json().get('detail')}")
        st.stop()
    return response.json()


def client_form():
    col1, col2, col3 = st.columns(3)
    client = {
        "gender": col1.selectbox("Genre", ["Female", "Male"]),
        "SeniorCitizen": col1.selectbox("Senior", ["No", "Yes"]),
        "Partner": col1.selectbox("En couple", ["No", "Yes"]),
        "Dependents": col1.selectbox("Personnes à charge", ["No", "Yes"]),
        "tenure": col1.number_input("Ancienneté (mois)", 0, 120, 12),
        "Contract": col2.selectbox("Contrat", ["Month-to-month", "One year", "Two year"]),
        "PaperlessBilling": col2.selectbox("Facture dématérialisée", ["Yes", "No"]),
        "PaymentMethod": col2.selectbox("Paiement", [
            "Electronic check", "Mailed check",
            "Bank transfer (automatic)", "Credit card (automatic)"]),
        "MonthlyCharges": col2.number_input("Facture mensuelle", 1.0, 1000.0, 70.0),
        "PhoneService": col2.selectbox("Téléphone", ["Yes", "No"]),
        "InternetService": col3.selectbox("Internet", ["Fiber optic", "DSL", "No"]),
    }
    client["MultipleLines"] = (col3.selectbox("Lignes multiples", ["No", "Yes"])
                               if client["PhoneService"] == "Yes" else "No phone service")
    for name in ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                 "TechSupport", "StreamingTV", "StreamingMovies"]:
        client[name] = (col3.selectbox(name, ["No", "Yes"])
                        if client["InternetService"] != "No" else "No internet service")
    return client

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



def prediction():
    st.title("Prédiction")
    client = client_form()
    if st.button("Analyser ce client", type="primary"):
        st.session_state["client"] = client
        result = call_api("/predict", client)
        priority = call_api("/prioritize", client)
        a, b, c = st.columns(3)
        a.metric("Risque estimé", f"{result['probabilite']:.0%}")
        b.metric("Au-dessus du seuil", "Oui" if result["a_risque"] else "Non")
        c.metric("Priorité", priority["priorite"])
        st.caption(f"Seuil métier : {result['seuil']:.2f}")


def explicabilite():
    st.title("Explicabilité")
    client = st.session_state.get("client")
    if client:
        result = call_api("/explain", client)
        st.metric("Risque estimé du dernier client analysé", f"{result['probabilite']:.0%}")
        factors = pd.DataFrame(result["facteurs"])
        st.bar_chart(factors, x="variable", y="contribution", horizontal=True)
        factors["valeur"] = factors["valeur"].astype(str)
        st.dataframe(factors, hide_index=True)
    else:
        st.info("Analysez d'abord un client sur la page Prédiction.")
    st.subheader("Importance globale")
    for name in ["shap_global", "shap_summary", "shap_waterfall"]:
        if (OUT / f"{name}.png").exists():
            st.image(str(OUT / f"{name}.png"), caption=name)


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


PAGES = {"Vue d'ensemble": overview, "Prédiction": prediction,
         "Explicabilité": explicabilite, "Priorisation": prioritisation,
         "Évaluation": evaluation}

PAGES[st.sidebar.radio("Page", list(PAGES))]()