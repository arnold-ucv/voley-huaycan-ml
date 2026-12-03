
import os
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ============================================================
# CONFIGURACIÓN GENERAL
# ============================================================

SHEET_ID = os.environ.get(
    "SHEET_ID",
    "10PidiZyWYDWcH6mKxawEyUUEKX8nbdzPcgfdxsoyZS4"
)

url_obs = (
    f"https://docs.google.com/spreadsheets/d/{SHEET_ID}"
    "/gviz/tq?tqx=out:csv&sheet=Observacion"
)

url_cuest = (
    f"https://docs.google.com/spreadsheets/d/{SHEET_ID}"
    "/gviz/tq?tqx=out:csv&sheet=Cuestionario"
)

RANDOM_STATE = 42
TEST_SIZE = 0.20

# ============================================================
# 1. EXTRACCIÓN Y LIMPIEZA DE DATOS (ETL)
# ============================================================

def cargar_hoja_google(url):

    df_raw = pd.read_csv(url, header=None)

    fila_header = df_raw[
        df_raw.apply(
            lambda r: r.astype(str).str.contains(
                "Código Jugadora",
                regex=False
            ).any(),
            axis=1
        )
    ].index

    if len(fila_header) == 0:
        raise ValueError(
            "No se encontró el encabezado 'Código Jugadora'."
        )

    idx = fila_header[0]

    df = df_raw.iloc[idx + 1:].copy()

    df.columns = (
        df_raw.iloc[idx]
        .astype(str)
        .str.strip()
    )

    df = df.loc[:, ~df.columns.duplicated()]

    df = df[
        df["Código Jugadora"].notna()
    ].copy()

    df["Código Jugadora"] = (
        df["Código Jugadora"]
        .astype(str)
        .str.strip()
    )

    df = df[
        df["Código Jugadora"].str.startswith("J")
    ].copy()

    return df.reset_index(drop=True)


# Cargar las dos fuentes

df_obs = cargar_hoja_google(url_obs)
df_cuest = cargar_hoja_google(url_cuest)

print("OBSERVACIONES:", len(df_obs))
print("CUESTIONARIOS:", len(df_cuest))


# Conversión de variables numéricas

cols_numericas = [
    "Sesión",
    "Cantidad de saltos",
    "Saques realizados",
    "Saques efectivos",
    "Recepciones realizadas",
    "Recepciones correctas"
]

for col in cols_numericas:

    if col not in df_obs.columns:
        raise ValueError(
            f"No existe la columna requerida: {col}"
        )

    limpio = (
        df_obs[col]
        .astype(str)
        .str.strip()
        .str.replace(",", ".", regex=False)
    )

    df_obs[col] = pd.to_numeric(
        limpio,
        errors="coerce"
    )


# Eliminar registros sin datos numéricos esenciales

df_obs = df_obs.dropna(
    subset=cols_numericas
).copy()


# Validar cantidades negativas y resultados inconsistentes

mascara_valida = (
    (df_obs[cols_numericas] >= 0).all(axis=1)
    &
    (
        df_obs["Saques efectivos"]
        <= df_obs["Saques realizados"]
    )
    &
    (
        df_obs["Recepciones correctas"]
        <= df_obs["Recepciones realizadas"]
    )
)

registros_invalidos = int((~mascara_valida).sum())

df_obs = df_obs.loc[mascara_valida].copy()

print("REGISTROS INVÁLIDOS ELIMINADOS:", registros_invalidos)


# Calcular indicadores porcentuales evitando divisiones entre cero

df_obs["pct_saques_efectivos"] = np.where(
    df_obs["Saques realizados"] > 0,
    (
        df_obs["Saques efectivos"]
        / df_obs["Saques realizados"]
    ) * 100,
    np.nan
)

df_obs["pct_recepciones_correctas"] = np.where(
    df_obs["Recepciones realizadas"] > 0,
    (
        df_obs["Recepciones correctas"]
        / df_obs["Recepciones realizadas"]
    ) * 100,
    np.nan
)

df_obs = df_obs.replace(
    [np.inf, -np.inf],
    np.nan
)

# La variable objetivo debe estar disponible

df_obs = df_obs.dropna(
    subset=["pct_saques_efectivos"]
).copy()

# Las recepciones faltantes podrán imputarse dentro del modelo.


# ============================================================
# 2. INTEGRACIÓN Y CODIFICACIÓN DEL CUESTIONARIO
# ============================================================

# Verificar que cada jugadora tenga un solo cuestionario

duplicados_cuest = df_cuest[
    df_cuest.duplicated(
        subset=["Código Jugadora"],
        keep=False
    )
]

if not duplicados_cuest.empty:
    raise ValueError(
        "Existen cuestionarios duplicados por jugadora. "
        "Debe revisarse la fuente antes de continuar."
    )


# Integrar observaciones y cuestionarios

df_completo = pd.merge(
    df_obs,
    df_cuest,
    on="Código Jugadora",
    how="left",
    validate="many_to_one"
)

df_completo = df_completo.reset_index(drop=True)


# Mapas de codificación ordinal

mapas_ordinales = {

    "1.": {
        "6 a 9 años": 1,
        "10 a 13 años": 2,
        "14 a 17 años": 3,
        "18 años o más": 4
    },

    "2.": {
        "Menos de 6 meses": 1,
        "6 meses a 1 año": 2,
        "1 a 2 años": 3,
        "Más de 2 años": 4
    },

    "3.": {
        "1 día": 1,
        "2 días": 2,
        "3 días": 3,
        "4 días o más": 4
    },

    "4.": {
        "Menos de 1 hora": 1,
        "1 hora": 2,
        "1 hora y media": 3,
        "2 horas o más": 4
    },

    "5.": {
        "No": 0,
        "Sí": 1
    },

    "6.": {
        "Nunca": 1,
        "Pocas veces": 2,
        "Algunas veces": 3,
        "Siempre": 4
    },

    "7.": {
        "Nunca": 1,
        "Pocas veces": 2,
        "Algunas veces": 3,
        "Siempre": 4
    },

    "8.": {
        "Bajo": 1,
        "Moderado": 2,
        "Alto": 3,
        "Muy alto": 4
    }
}


nombres_limpios_cuest = {
    "1.": "Edad (escala)",
    "2.": "Experiencia vóley",
    "3.": "Días entrenamiento",
    "4.": "Duración sesión",
    "5.": "Compite",
    "6.": "Frec. práctica saques",
    "7.": "Frec. práctica recep.",
    "8.": "Percepción esfuerzo"
}


# Normalizar respuestas y codificar

def normalizar_texto(valor):

    if pd.isna(valor):
        return np.nan

    return " ".join(
        str(valor).strip().split()
    )


cols_cuest_codificadas = []

for prefijo, mapa in mapas_ordinales.items():

    col_match = [
        c for c in df_completo.columns
        if str(c).strip().startswith(prefijo)
    ]

    if not col_match:
        warnings.warn(
            f"No se encontró la pregunta {prefijo}"
        )
        continue

    col_orig = col_match[0]

    col_nueva = nombres_limpios_cuest[prefijo]

    mapa_normalizado = {
        normalizar_texto(k): v
        for k, v in mapa.items()
    }

    df_completo[col_nueva] = (
        df_completo[col_orig]
        .map(normalizar_texto)
        .map(mapa_normalizado)
    )

    cols_cuest_codificadas.append(col_nueva)


print(
    "VARIABLES DEL CUESTIONARIO CODIFICADAS:",
    len(cols_cuest_codificadas)
)


# ============================================================
# 3. PREPARACIÓN Y DIVISIÓN DE LOS DATOS
# ============================================================

# Modelo base: indicadores deportivos

features_base = [
    "Cantidad de saltos",
    "pct_recepciones_correctas"
]


# Modelo ampliado: indicadores deportivos + cuestionario

features_ampliadas = (
    features_base + cols_cuest_codificadas
)

# Variable objetivo

y = df_completo[
    "pct_saques_efectivos"
].astype(float)

X_base = df_completo[features_base].astype(float)

X_amp = df_completo[features_ampliadas].astype(float)


# Comprobar cantidad de jugadoras

total_jugadoras = (
    df_completo["Código Jugadora"].nunique()
)

if total_jugadoras < 2:
    raise ValueError(
        "Se necesitan al menos dos jugadoras "
        "para realizar la división de datos."
    )


# Separación agrupada por jugadora.
# Ninguna jugadora aparecerá simultáneamente
# en entrenamiento y prueba.

divisor = GroupShuffleSplit(
    n_splits=1,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE
)

train_idx, test_idx = next(
    divisor.split(
        X_base,
        y,
        groups=df_completo["Código Jugadora"]
    )
)


# Aplicar exactamente la misma separación a ambos modelos

Xb_train = X_base.iloc[train_idx]
Xb_test = X_base.iloc[test_idx]

Xa_train = X_amp.iloc[train_idx]
Xa_test = X_amp.iloc[test_idx]

yb_train = y.iloc[train_idx]
yb_test = y.iloc[test_idx]

ya_train = y.iloc[train_idx]
ya_test = y.iloc[test_idx]


# Verificar que no existan jugadoras compartidas

jugadoras_train = set(
    df_completo.iloc[train_idx]["Código Jugadora"]
)

jugadoras_test = set(
    df_completo.iloc[test_idx]["Código Jugadora"]
)

assert jugadoras_train.isdisjoint(jugadoras_test)

if len(test_idx) < 2:
    raise ValueError(
        "El conjunto de prueba tiene menos de dos registros. "
        "Se necesita una muestra mayor para calcular R²."
    )

print("JUGADORAS EN ENTRENAMIENTO:", len(jugadoras_train))
print("JUGADORAS EN PRUEBA:", len(jugadoras_test))
print("REGISTROS DE ENTRENAMIENTO:", len(train_idx))
print("REGISTROS DE PRUEBA:", len(test_idx))


# ============================================================
# 4. ENTRENAMIENTO DE LOS MODELOS DE MACHINE LEARNING
# ============================================================

# Modelo 1: Regresión Lineal Múltiple

modelo_lr = Pipeline([
    (
        "imputador",
        SimpleImputer(strategy="median")
    ),
    (
        "regresion",
        LinearRegression()
    )
])

modelo_lr.fit(
    Xb_train,
    yb_train
)

yb_pred = modelo_lr.predict(Xb_test)


# Modelo 2: Random Forest

modelo_rf = Pipeline([
    (
        "imputador",
        SimpleImputer(strategy="median")
    ),
    (
        "random_forest",
        RandomForestRegressor(
            n_estimators=150,
            max_depth=4,
            random_state=RANDOM_STATE,
            min_samples_leaf=2,
            n_jobs=-1
        )
    )
])

modelo_rf.fit(
    Xa_train,
    ya_train
)

ya_pred = modelo_rf.predict(Xa_test)


# ============================================================
# 5. EVALUACIÓN Y COMPARACIÓN DE MODELOS
# ============================================================

def calcular_metricas(y_real, y_pred):

    return {
        "mae": float(
            mean_absolute_error(y_real, y_pred)
        ),

        "rmse": float(
            np.sqrt(
                mean_squared_error(y_real, y_pred)
            )
        ),

        "r2": float(
            r2_score(y_real, y_pred)
        )
    }


metricas_lr = calcular_metricas(
    yb_test,
    yb_pred
)

metricas_rf = calcular_metricas(
    ya_test,
    ya_pred
)


print("\n========================================")
print("COMPARACIÓN DE MODELOS PREDICTIVOS")
print("========================================")

print("\nREGRESIÓN LINEAL:")
print("MAE:", round(metricas_lr["mae"], 4))
print("RMSE:", round(metricas_lr["rmse"], 4))
print("R²:", round(metricas_lr["r2"], 4))

print("\nRANDOM FOREST:")
print("MAE:", round(metricas_rf["mae"], 4))
print("RMSE:", round(metricas_rf["rmse"], 4))
print("R²:", round(metricas_rf["r2"], 4))


# ============================================================
# 6. REENTRENAMIENTO FINAL Y EXPORTACIÓN DE RESULTADOS
# ============================================================

# Reentrenar ambos modelos con todos los datos disponibles.
# Se conservan las métricas anteriores como evaluación
# independiente sobre el conjunto de prueba.

modelo_lr_final = Pipeline([
    (
        "imputador",
        SimpleImputer(strategy="median")
    ),
    (
        "regresion",
        LinearRegression()
    )
])

modelo_rf_final = Pipeline([
    (
        "imputador",
        SimpleImputer(strategy="median")
    ),
    (
        "random_forest",
        RandomForestRegressor(
            n_estimators=150,
            max_depth=4,
            random_state=RANDOM_STATE,
            min_samples_leaf=2,
            n_jobs=-1
        )
    )
])

modelo_lr_final.fit(X_base, y)
modelo_rf_final.fit(X_amp, y)


# Predicciones sobre todos los registros.
# Son estimaciones del modelo final entrenado con todos los datos.

df_completo["pct_saques_estimado"] = np.clip(
    modelo_lr_final.predict(X_base),
    0,
    100
).round(2)

df_completo["pct_saques_estimado_rf"] = np.clip(
    modelo_rf_final.predict(X_amp),
    0,
    100
).round(2)


# Exportar dataset procesado

df_completo.to_csv(
    "dataset_procesado.csv",
    index=False,
    encoding="utf-8-sig"
)


# Exportar predicciones del conjunto de prueba

predicciones_test = df_completo.iloc[test_idx][
    ["Código Jugadora", "Sesión"]
].copy()

predicciones_test["valor_observado"] = (
    yb_test.to_numpy()
)

predicciones_test["prediccion_lineal"] = (
    yb_pred.round(2)
)

predicciones_test["prediccion_random_forest"] = (
    ya_pred.round(2)
)

predicciones_test.to_csv(
    "predicciones_prueba.csv",
    index=False,
    encoding="utf-8-sig"
)


# Importancia de variables del Random Forest final

rf_final = modelo_rf_final.named_steps[
    "random_forest"
]

importancias = dict(
    zip(
        features_ampliadas,
        [
            round(float(v * 100), 2)
            for v in rf_final.feature_importances_
        ]
    )
)


# Coeficientes del modelo lineal final

lr_final = modelo_lr_final.named_steps[
    "regresion"
]


# Calcular completitud de variables analíticas antes
# de la imputación del modelo.

completitud_pct = round(
    float(
        df_completo[
            features_ampliadas + ["pct_saques_efectivos"]
        ].notna().mean().mean() * 100
    ),
    2
)


# Resumen estadístico y métricas

resumen_json = {

    "total_jugadoras": int(total_jugadoras),

    "total_registros": int(len(df_completo)),

    "registros_entrenamiento": int(len(train_idx)),

    "registros_prueba": int(len(test_idx)),

    "completitud_pct": completitud_pct,

    "media_saltos": round(
        float(df_completo["Cantidad de saltos"].mean()), 2
    ),

    "std_saltos": round(
        float(df_completo["Cantidad de saltos"].std()), 2
    ),

    "media_saques_pct": round(
        float(df_completo["pct_saques_efectivos"].mean()), 2
    ),

    "std_saques_pct": round(
        float(df_completo["pct_saques_efectivos"].std()), 2
    ),

    "media_recepcion_pct": round(
        float(df_completo["pct_recepciones_correctas"].mean()), 2
    ),

    "std_recepcion_pct": round(
        float(df_completo["pct_recepciones_correctas"].std()), 2
    ),

    "r2": round(metricas_lr["r2"], 4),

    "mae": round(metricas_lr["mae"], 2),

    "rmse": round(metricas_lr["rmse"], 2),

    "intercepto": round(
        float(lr_final.intercept_), 4
    ),

    "coeficientes_lineales": {
        nombre: round(float(coef), 4)
        for nombre, coef in zip(
            features_base,
            lr_final.coef_
        )
    },

    "rf_r2": round(metricas_rf["r2"], 4),

    "rf_mae": round(metricas_rf["mae"], 2),

    "rf_rmse": round(metricas_rf["rmse"], 2),

    "importancia_variables": importancias
}


with open(
    "metricas_actuales.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        resumen_json,
        f,
        indent=4,
        ensure_ascii=False
    )


# ============================================================
# 7. GENERACIÓN DE GRÁFICOS
# ============================================================

sns.set_theme(style="whitegrid")

fig, axes = plt.subplots(
    1,
    3,
    figsize=(19, 5)
)


# Gráfico 1: Relación entre saltos y efectividad de saques

sns.regplot(
    data=df_completo,
    x="Cantidad de saltos",
    y="pct_saques_efectivos",
    ax=axes[0],
    color="#1B365D"
)

axes[0].set_title(
    "Saltos por Sesión vs. % Saques"
)

axes[0].set_xlabel(
    "Cantidad de saltos"
)

axes[0].set_ylabel(
    "Saques efectivos (%)"
)


# Gráfico 2: Valores observados vs. predicciones

axes[1].scatter(
    yb_test,
    yb_pred,
    alpha=0.85,
    color="#2C5282",
    edgecolors="k",
    label=f"Regresión Lineal (R²={metricas_lr['r2']:.2f})"
)

axes[1].scatter(
    ya_test,
    ya_pred,
    alpha=0.85,
    color="#2F855A",
    marker="^",
    edgecolors="k",
    label=f"Random Forest (R²={metricas_rf['r2']:.2f})"
)

limite_min = min(
    yb_test.min(),
    yb_pred.min(),
    ya_pred.min()
)

limite_max = max(
    yb_test.max(),
    yb_pred.max(),
    ya_pred.max()
)

axes[1].plot(
    [limite_min, limite_max],
    [limite_min, limite_max],
    "r--",
    lw=1.8,
    label="Ajuste ideal"
)

axes[1].set_title(
    "Observado vs. Estimado (Prueba)"
)

axes[1].set_xlabel(
    "Valor observado (%)"
)

axes[1].set_ylabel(
    "Valor estimado (%)"
)

axes[1].legend(fontsize=8)


# Gráfico 3: Importancia de variables

imp_series = pd.Series(
    importancias
).sort_values(ascending=True)

imp_series.plot(
    kind="barh",
    ax=axes[2],
    color="#2B6CB0
"
)

axes[2].set_title(
    "Importancia de Variables (Random Forest)"
)

axes[2].set_xlabel(
    "Importancia relativa (%)"
)


# Guardar gráficos

plt.tight_layout()

plt.savefig(
    "graficos_resultados.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 8. RESUMEN FINAL DEL PIPELINE
# ============================================================

print("\n========================================")
print("PIPELINE ML EJECUTADO CORRECTAMENTE")
print("========================================")

print("Jugadoras:", total_jugadoras)

print("Registros procesados:", len(df_completo))

print("Variables del cuestionario:", len(cols_cuest_codificadas))

print("Completitud:", completitud_pct, "%")

print("\nARCHIVOS GENERADOS:")

print("1. dataset_procesado.csv")
print("2. predicciones_prueba.csv")
print("3. metricas_actuales.json")
print("4. graficos_resultados.png")

print("\n========================================")
