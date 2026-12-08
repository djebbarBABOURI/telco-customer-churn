import pandas as pd
import streamlit as st
from src.config import OUT
from src.retention.prioritize import COUT_OFFRE

st.title("Rétention client : qui contacter ?")
path = OUT / "clients_prioritaires.csv"
if not path.exists():
    st.error("Lancez d'abord : python main.py")
    st.stop()

clients = pd.read_csv(path)
budget = st.slider("Budget", 0, len(clients) * COUT_OFFRE, min(10000, len(clients) * COUT_OFFRE), COUT_OFFRE)
selection = clients.head(budget // COUT_OFFRE)
a, b = st.columns(2)
a.metric("Clients à contacter", len(selection))
b.metric("Gain net estimé sur un an", f"{selection['gain'].sum():,.0f}")
st.dataframe(selection)
st.download_button("Télécharger la liste", selection.to_csv(index=False), "a_contacter.csv")