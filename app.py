
import json
import os
import numpy as np
import pandas as pd
import streamlit as st

# =========================================================
# 1. CONFIGURACIÓN GENERAL
# =========================================================

st.set_page_config(
    page_title="Vóley Club Huaycán - Predicción ML",
    page_icon="🏐",
    layout="wide"
)

st.title("🏐 Predicción del Rendimiento Deportivo")
st.subheader("Club Huaycán - Ate, 2026")

st.caption(
    "Arquitectura Serverless: Apps Script + Google Sheets + "
    "GitHub Actions + Scikit-Learn"
)

# =========================================================
# 2. CARGA Y VALIDACIÓN DE ARCHIVOS
# =========================================================

ARCHIVO_METRICAS = "metricas_actuales.json"
ARCHIVO_DATASET = "dataset_procesado.csv"
ARCHIVO_GRAFICOS = "graficos_resultados.png"

if not os.path.exists(ARCHIVO_METRICAS) or not os.path.exists(ARCHIVO_DATASET):
    st.warning(
        "Aún no se encuentran los archivos de métricas o dataset. "
        "Verifique la ejecución del pipeline de Machine Learning."
    )
    st.stop()

try:
    with open(ARCHIVO_METRICAS, "r", encoding="utf-8") as archivo:
        metricas = json.load(archivo)

    df = pd.read_csv(ARCHIVO_DATASET)

except Exception as error:
    st.error(f"Error al cargar los archivos: {error}")
    st.stop()

if df.empty:
    st.error("El dataset procesado no contiene registros.")
    st.stop()

# =========================================================
# 3. FUNCIONES AUXILIARES
# =========================================================

def obtener_metrica(clave, defecto=0):
    """Obtiene una métrica del JSON de forma segura."""
    valor = metricas.get(clave, defecto)

    if valor is None:
        return defecto

    try:
        return float(valor)
    except (ValueError, TypeError):
        return defecto


def formato_porcentaje(valor):
    return f"{valor:.2f}%"


def formato_error(clave):
    valor = metricas.get(clave)

    if valor is None:
        return "No disponible"

    try:
        return f"{float(valor):.4f}"
    except (ValueError, TypeError):
        return "No disponible"


# =========================================================
# 4. BARRA LATERAL: ESTADO DEL PIPELINE
# =========================================================

st.sidebar.header("⚙️ Estado del Pipeline ML")

st.sidebar.metric(
    "Jugadoras en muestra",
    int(obtener_metrica("total_jugadoras"))
)

st.sidebar.metric(
    "Sesiones procesadas",
    int(obtener_metrica("total_registros"))
)

st.sidebar.metric(
    "Calidad de datos",
    f"{obtener_metrica('completitud_pct'):.1f}%"
)

st.sidebar.markdown("---")

st.sidebar.write("**Ecuación de Regresión Lineal:**")

intercepto = obtener_metrica("intercepto")
coef_saltos = obtener_metrica("coef_saltos")
coef_recepcion = obtener_metrica("coef_recepcion")

st.sidebar.code(
    f"% Saques = {intercepto:.2f}\n"
    f"+ ({coef_saltos:.4f} × Saltos)\n"
    f"+ ({coef_recepcion:.4f} × % Recep.)",
    language="text"
)

st.sidebar.markdown("---")
st.sidebar.caption(
    "Los resultados corresponden al procesamiento de los datos "
    "registrados en Google Sheets."
)

# =========================================================
# 5. PESTAÑAS PRINCIPALES
# =========================================================

tab1, tab2, tab3 = st.tabs([
    "1. Estadística Descriptiva (OE1 - OE3)",
    "2. Comparativa de Modelos ML (OE4)",
    "3. Simulador en Vivo"
])

# =========================================================
# PESTAÑA 1: ESTADÍSTICA DESCRIPTIVA
# =========================================================

with tab1:

    st.header("Análisis descriptivo del rendimiento deportivo")

    # Indicadores principales
    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Saltos por sesión",
        f"{obtener_metrica('media_saltos'):.2f}",
        f"DE: ±{obtener_metrica('std_saltos'):.2f}"
    )

    c2.metric(
        "Saques efectivos",
        formato_porcentaje(obtener_metrica("media_saques_pct")),
        f"DE: ±{obtener_metrica('std_saques_pct'):.2f}%"
    )

    c3.metric(
        "Recepciones correctas",
        formato_porcentaje(obtener_metrica("media_recepcion_pct")),
        f"DE: ±{obtener_metrica('std_recepcion_pct'):.2f}%"
    )

    st.markdown("---")

    # Filtro por jugadora
    if "Código Jugadora" in df.columns:

        jugadoras = sorted(
            df["Código Jugadora"]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

        filtro = st.selectbox(
            "Seleccionar jugadora:",
            ["Todas"] + jugadoras
        )

        if filtro == "Todas":
            vista = df.copy()
        else:
            vista = df[
                df["Código Jugadora"].astype(str) == filtro
            ].copy()

    else:
        st.warning("No se encontró la columna Código Jugadora.")
        vista = df.copy()

    # Tabla de resultados
    st.subheader("Registros de rendimiento por sesión")

    columnas_posibles = [
        "Código Jugadora",
        "Sesión",
        "Cantidad de saltos",
        "pct_recepciones_correctas",
        "pct_saques_efectivos",
        "pct_saques_estimado",
        "pct_saques_estimado_rf"
    ]

    columnas = [
        columna for columna in columnas_posibles
        if columna in vista.columns
    ]

    nombres_columnas = {
        "pct_recepciones_correctas": "% Recepciones Correctas",
        "pct_saques_efectivos": "% Saques Observado",
        "pct_saques_estimado": "% Estimado (Reg. Lineal)",
        "pct_saques_estimado_rf": "% Estimado (Random Forest)"
    }

    if columnas:
        st.dataframe(
            vista[columnas].rename(columns=nombres_columnas).round(2),
            use_container_width=True,
            hide_index=True
        )
    else:
        st.warning("No se encontraron las columnas esperadas en el dataset.")

    st.caption(
        f"Registros visualizados: {len(vista)}"
    )

    # Resumen de datos
    st.subheader("Resumen de los datos procesados")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Total de registros",
            len(df)
        )

    with col2:
        if "Código Jugadora" in df.columns:
            st.metric(
                "Jugadoras identificadas",
                df["Código Jugadora"].nunique()
            )

# =========================================================
# PESTAÑA 2: COMPARATIVA DE MODELOS
# =========================================================

with tab2:

    st.header("Evaluación comparativa de modelos predictivos")

    st.write(
        "Se compara el modelo base de Regresión Lineal Múltiple, "
        "que utiliza variables de rendimiento en cancha, con el modelo "
        "ampliado Random Forest, que incorpora información del cuestionario."
    )

    tabla_comp = pd.DataFrame({
        "Modelo": [
            "Regresión Lineal Múltiple",
            "Random Forest Regressor"
        ],
        "Variables predictoras": [
            "Saltos y % de recepciones",
            "Variables de cancha + 8 ítems del cuestionario"
        ],
        "R²": [
            metricas.get("r2"),
            metricas.get("rf_r2")
        ],
        "MAE (%)": [
            metricas.get("mae"),
            metricas.get("rf_mae")
        ],
        "RMSE (%)": [
            metricas.get("rmse"),
            metricas.get("rf_rmse")
        ]
    })

    st.dataframe(
        tabla_comp,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("---")

    st.subheader("Interpretación de los indicadores")

    col1, col2, col3 = st.columns(3)

    col1.info(
        "**R²:** indica la proporción de variabilidad del rendimiento "
        "explicada por el modelo."
    )

    col2.info(
        "**MAE:** representa el error absoluto medio de las predicciones, "
        "expresado en puntos porcentuales."
    )

    col3.info(
        "**RMSE:** mide el error cuadrático medio y penaliza con mayor "
        "intensidad los errores grandes."
    )

    st.markdown("---")

    st.subheader("Visualización de resultados")

    if os.path.exists(ARCHIVO_GRAFICOS):
        st.image(
            ARCHIVO_GRAFICOS,
            caption=(
                "Análisis de regresión, comparación de predicciones "
                "e importancia de variables."
            ),
            use_container_width=True
        )
    else:
        st.warning("No se encontró el archivo de gráficos.")

    st.caption(
        "Las métricas de evaluación corresponden al conjunto de prueba "
        "separado por jugadora, para reducir el riesgo de fuga de información."
    )

# =========================================================
# PESTAÑA 3: SIMULADOR EN VIVO
# =========================================================

with tab3:

    st.header("Simulación exploratoria del rendimiento")

    st.write(
        "Modifique los valores de las variables de entrada para observar "
        "la estimación de la efectividad del saque mediante el modelo "
        "de Regresión Lineal Múltiple."
    )

    # Valores de referencia
    media_saltos = obtener_metrica("media_saltos", 40)
    media_recepcion = obtener_metrica("media_recepcion_pct", 70)
    media_saques = obtener_metrica("media_saques_pct", 50)

    # Límites dinámicos para el simulador
    if "Cantidad de saltos" in df.columns:
        saltos_validos = pd.to_numeric(
            df["Cantidad de saltos"],
            errors="coerce"
        ).dropna()

        if not saltos_validos.empty:
            minimo_saltos = max(0, int(saltos_validos.min()))
            maximo_saltos = max(
                minimo_saltos + 1,
                int(saltos_validos.max())
            )
        else:
            minimo_saltos, maximo_saltos = 0, 100
    else:
        minimo_saltos, maximo_saltos = 0, 100

    # Mantener el valor inicial dentro del rango
    valor_inicial_saltos = int(
        np.clip(round(media_saltos), minimo_saltos, maximo_saltos)
    )

    col_izq, col_der = st.columns(2)

    with col_izq:

        st.subheader("Variables de entrada")

        saltos_sim = st.slider(
            "Cantidad de saltos en la sesión",
            min_value=minimo_saltos,
            max_value=maximo_saltos,
            value=valor_inicial_saltos
        )

        recep_sim = st.slider(
            "Porcentaje de recepciones correctas",
            min_value=0.0,
            max_value=100.0,
            value=float(np.clip(media_recepcion, 0, 100)),
            step=0.5
        )

    with col_der:

        st.subheader("Resultado de la predicción")

        estimacion = (
            intercepto
            + coef_saltos * saltos_sim
            + coef_recepcion * recep_sim
        )

        estimacion = float(
            np.clip(estimacion, 0.0, 100.0)
        )

        diferencia = estimacion - media_saques

        st.metric(
            "Efectividad de saque estimada",
            f"{estimacion:.2f}%",
            f"{diferencia:+.2f}% respecto al promedio"
        )

        st.progress(
            int(round(estimacion))
        )

        st.write(
            f"**Saltos simulados:** {saltos_sim}"
        )

        st.write(
            f"**Recepciones correctas:** {recep_sim:.1f}%"
        )

    st.markdown("---")

    st.info(
        "Importante: este simulador utiliza la ecuación del modelo de "
        "Regresión Lineal. Es una simulación exploratoria y no representa "
        "una evaluación deportiva individual ni una predicción causal."
    )

# =========================================================
# 6. PIE DE PÁGINA
# =========================================================

st.markdown("---")

st.caption(
    "Sistema de análisis y predicción del rendimiento deportivo "
    "del Club Vóley Huaycán | 2026"
)

