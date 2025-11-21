import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import plotly.express as px

st.set_page_config(page_title="Prévision de la Demande", layout="wide", page_icon="📈")

st.markdown("<h1 style='text-align: center; color: darkblue;'>Prévision de la Demande 📊</h1>", unsafe_allow_html=True)
st.markdown("---")

# Section infos
st.header("Informations du Responsable et du Produit")
col1, col2 = st.columns(2)
with col1:
    responsable = st.text_input("Nom du Responsable")
    email = st.text_input("Email")
with col2:
    produit = st.text_input("Nom du Produit")
    description = st.text_area("Description du Produit")

st.markdown("---")

# Section saisie / import
st.header("Saisie des Ventes et Prévisions")
option_input = st.radio("Mode de saisie", ("Saisie manuelle", "Importer CSV"))

df = pd.DataFrame()

if option_input == "Saisie manuelle":
    nb_mois = st.number_input("Nombre de mois historiques", min_value=1, max_value=36, value=12)
    ventes = []
    for i in range(nb_mois):
        ventes.append(st.number_input(f"Mois {i+1}", min_value=0, value=0))
    df = pd.DataFrame({"Mois": np.arange(1, nb_mois+1), "Ventes": ventes})
    st.success("Données saisies avec succès !")
    st.dataframe(df.style.background_gradient(cmap='Blues'))
else:
    fichier = st.file_uploader("Importer un fichier CSV", type=["csv"])
    if fichier:
        df = pd.read_csv(fichier)
        st.success("CSV importé avec succès !")
        st.dataframe(df.style.background_gradient(cmap='Blues'))

horizon = st.number_input("Nombre de mois à prévoir", min_value=1, max_value=12, value=6)

st.markdown("---")

# Génération des prévisions
if st.button("Générer la Prévision"):
    if df.empty:
        st.error("Veuillez entrer ou importer des données avant de générer la prévision.")
    else:
        if "Mois" not in df.columns or "Ventes" not in df.columns:
            st.error("Le CSV doit contenir les colonnes 'Mois' et 'Ventes'.")
        else:
            # Modèle régression linéaire
            X = df["Mois"].values.reshape(-1,1)
            y = df["Ventes"].values
            model = LinearRegression()
            model.fit(X, y)

            # Prévisions mois par mois
            mois_futur = np.arange(df["Mois"].max()+1, df["Mois"].max()+horizon+1).reshape(-1,1)
            previsions = model.predict(mois_futur)

            df_previsions = pd.DataFrame({
                "Mois": np.arange(df["Mois"].max()+1, df["Mois"].max()+horizon+1),
                "Prévision": previsions
            })

            st.subheader("Prévisions pour chaque mois futur")
            st.dataframe(df_previsions.style.format({"Prévision": "{:.2f}"}).background_gradient(cmap='Oranges'))

            # Graphique interactif
            df_plot = pd.DataFrame({
                "Mois": np.concatenate([df["Mois"], df_previsions["Mois"]]),
                "Ventes": np.concatenate([df["Ventes"], df_previsions["Prévision"]]),
                "Type": ["Historique"]*len(df) + ["Prévision"]*len(df_previsions)
            })

            fig = px.line(df_plot, x="Mois", y="Ventes", color="Type", markers=True,
                          title="Évolution des Ventes et Prévisions",
                          color_discrete_map={"Historique":"blue","Prévision":"orange"})
            fig.update_layout(plot_bgcolor='lavender', paper_bgcolor='aliceblue')
            st.plotly_chart(fig, use_container_width=True)
