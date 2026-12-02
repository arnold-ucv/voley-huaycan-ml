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
st.sidebar.metric("Calidad de datos", f"{metricas['completitud_pct']:.1f}% completos")
st.sidebar.markdown("---")
st.sidebar.write("**Ecuación de Regresión:**")
st.sidebar.code(
    f"% Saques = {metricas['intercepto']:.2f}\n"
    f" + ({metricas['coef_saltos']:.4f} × Saltos)\n"
    f" + ({metricas['coef_recepcion']:.4f} × % Recep.)",
    language="text"
)

tab1, tab2, tab3 = st.tabs([
    "1. Estadística Descriptiva (OE1 - OE3)",
    "2. Modelo Predictivo y Gráficos (OE4)",
    "3. Simulador en Vivo"
])

with tab1:
    c1, c2, c3 = st.columns(3)
    c1.metric("Saltos / sesión", f"{metricas['media_saltos']:.2f}", f"DE: ±{metricas['std_saltos']:.2f}")
    c2.metric("% Saques Efectivos", f"{metricas['media_saques_pct']:.2f}%", f"DE: ±{metricas['std_saques_pct']:.2f}%")
    c3.metric("% Recepciones Correctas", f"{metricas['media_recepcion_pct']:.2f}%", f"DE: ±{metricas['std_recepcion_pct']:.2f}%")

    filtro = st.selectbox("Filtrar por jugadora:", ["Todas"] + sorted(df["Código Jugadora"].unique().tolist()))
    vista = df if filtro == "Todas" else df[df["Código Jugadora"] == filtro]
    cols = ["Código Jugadora", "Sesión", "Cantidad de saltos", "pct_recepciones_correctas", "pct_saques_efectivos", "pct_saques_estimado"]
    st.dataframe(
        vista[cols].rename(columns={
            "pct_recepciones_correctas": "% Recepciones Correctas",
            "pct_saques_efectivos": "% Saques Observado",
            "pct_saques_estimado": "% Saques Estimado (ML)"
        }).round(2),
        use_container_width=True
    )

with tab2:
    m1, m2, m3 = st.columns(3)
    m1.metric("Coeficiente R²", f"{metricas['r2']:.4f}")
    m2.metric("Error Absoluto Medio (MAE)", f"{metricas['mae']:.2f}%")
    m3.metric("Error Cuadrático (RMSE)", f"{metricas['rmse']:.2f}%")

    if os.path.exists("graficos_resultados.png"):
        st.image("graficos_resultados.png", caption="Gráficos generados automáticamente por GitHub Actions", use_container_width=True)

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
        st.metric("Efectividad de Saque Estimada", f"{estimacion:.2f}%", f"{diferencia:+.2f}% respecto al promedio")
