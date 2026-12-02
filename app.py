import json
import os
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Vóley Club Huaycán - Predicción ML", layout="wide")

st.title("Predicción del Rendimiento Deportivo - Club Huaycán (Ate, 2026)")
st.caption("Arquitectura Serverless: Apps Script + Google Sheets + GitHub Actions + Scikit-Learn")

if not os.path.exists("metricas_actuales.json") or not os.path.exists("dataset_procesado.csv"):
    st.warning("Aún no se encuentran los archivos de métricas en el repositorio.")
    st.stop()

with open("metricas_actuales.json", "r", encoding="utf-8") as f:
    metricas = json.load(f)

df = pd.read_csv("dataset_procesado.csv")

# Barra lateral con KPIs del pipeline
st.sidebar.header("Estado del Pipeline ML")
st.sidebar.metric("Jugadoras en muestra", f"{metricas['total_jugadoras']}")
st.sidebar.metric("Sesiones procesadas", f"{metricas['total_registros']}")
st.sidebar.metric("Calidad de datos", f"{metricas['completitud_pct']:.1f}%")
st.sidebar.markdown("---")
st.sidebar.write("**Ecuación Regresión Lineal:**")
st.sidebar.code(
    f"% Saques = {metricas['intercepto']:.2f}\n"
    f" + ({metricas['coef_saltos']:.4f} × Saltos)\n"
    f" + ({metricas['coef_recepcion']:.4f} × % Recep.)",
    language="text"
)

tab1, tab2, tab3 = st.tabs([
    "1. Estadística Descriptiva (OE1 - OE3)",
    "2. Comparativa de Modelos ML (OE4)",
    "3. Simulador en Vivo"
])

with tab1:
    c1, c2, c3 = st.columns(3)
    c1.metric("Saltos / sesión", f"{metricas['media_saltos']:.2f}", f"DE: ±{metricas['std_saltos']:.2f}")
    c2.metric("% Saques Efectivos", f"{metricas['media_saques_pct']:.2f}%", f"DE: ±{metricas['std_saques_pct']:.2f}%")
    c3.metric("% Recepciones Correctas", f"{metricas['media_recepcion_pct']:.2f}%", f"DE: ±{metricas['std_recepcion_pct']:.2f}%")

    filtro = st.selectbox("Filtrar por jugadora:", ["Todas"] + sorted(df["Código Jugadora"].unique().tolist()))
    vista = df if filtro == "Todas" else df[df["Código Jugadora"] == filtro]
    cols_posibles = [
        "Código Jugadora", "Sesión", "Cantidad de saltos",
        "pct_recepciones_correctas", "pct_saques_efectivos",
        "pct_saques_estimado", "pct_saques_estimado_rf"
    ]
    cols = [c for c in cols_posibles if c in vista.columns]
    st.dataframe(
        vista[cols].rename(columns={
            "pct_recepciones_correctas": "% Recepciones Correctas",
            "pct_saques_efectivos": "% Saques Observado",
            "pct_saques_estimado": "% Estimado (Reg. Lineal)",
            "pct_saques_estimado_rf": "% Estimado (RF + Cuestionario)"
        }).round(2),
        use_container_width=True
    )

with tab2:
    st.subheader("Comparativa: Modelo Base vs. Modelo Ampliado con Cuestionario")
    tabla_comp = pd.DataFrame({
        "Modelo": [
            "Regresión Lineal Múltiple (Solo Cancha)",
            "Random Forest Regressor (Cancha + Cuestionario)"
        ],
        "Variables Predictoras": [
            "2 (Saltos, % Recepciones)",
            "10 (Cancha + 8 ítems del Cuestionario)"
        ],
        "Coeficiente R²": [metricas["r2"], metricas.get("rf_r2", 0)],
        "Error Absoluto (MAE %)": [metricas["mae"], metricas.get("rf_mae", 0)],
        "Error Cuadrático (RMSE %)": [metricas["rmse"], metricas.get("rf_rmse", 0)]
    })
    st.dataframe(tabla_comp, use_container_width=True, hide_index=True)

    if os.path.exists("graficos_resultados.png"):
        st.image("graficos_resultados.png", caption="Análisis de regresión, comparativa de modelos e importancia de variables", use_container_width=True)

with tab3:
    st.subheader("Simulación Exploratoria de Rendimiento")
    col_izq, col_der = st.columns(2)
    with col_izq:
        saltos_sim = st.slider("Cantidad de saltos en la sesión", 15, 100, int(round(metricas["media_saltos"])))
        recep_sim = st.slider("Porcentaje de recepciones correctas (%)", 20.0, 100.0, float(metricas["media_recepcion_pct"]), 0.5)

    with col_der:
        estimacion = float(np.clip(
            metricas["intercepto"] + (metricas["coef_saltos"] * saltos_sim) + (metricas["coef_recepcion"] * recep_sim),
            0.0, 100.0
        ))
        diferencia = estimacion - metricas["media_saques_pct"]
        st.metric("Efectividad de Saque Estimada (Modelo Base)", f"{estimacion:.2f}%", f"{diferencia:+.2f}% respecto al promedio")
