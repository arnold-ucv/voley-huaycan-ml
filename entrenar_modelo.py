import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Toma el ID desde GitHub Secrets o usa el valor configurado aquí
SHEET_ID = os.environ.get("SHEET_ID", "10PidiZyWYDWcH6mKxawEyUUEKX8nbdzPcgfdxsoyZS4")

url_obs = f"https://docs.google.com/spreadsheets/d/{SHEET_ID}/gviz/tq?tqx=out:csv&sheet=Observacion"
url_cuest = f"https://docs.google.com/spreadsheets/d/{SHEET_ID}/gviz/tq?tqx=out:csv&sheet=Cuestionario"

# 1. Extracción y limpieza (ETL)
def cargar_hoja_google(url):
    df_raw = pd.read_csv(url, header=None)
    # Buscar en qué fila aparece el encabezado 'Código Jugadora'
    fila_header = df_raw[df_raw.apply(lambda r: r.astype(str).str.contains("Código Jugadora").any(), axis=1)].index
    if len(fila_header) == 0:
        raise ValueError(f"No se encontró 'Código Jugadora'. Verifica que el Google Sheet esté compartido como 'Cualquier persona con el enlace (Lector)'. Columnas leídas: {df_raw.iloc[0].tolist()}")
    idx = fila_header[0]
    df = df_raw.iloc[idx + 1:].copy()
    df.columns = df_raw.iloc[idx].str.strip()
    return df[df["Código Jugadora"].astype(str).str.startswith("J")].copy()

df_obs = cargar_hoja_google(url_obs)
df_cuest = cargar_hoja_google(url_cuest)

# Cálculo de indicadores porcentuales
df_obs["pct_saques_efectivos"] = (df_obs["Saques efectivos"] / df_obs["Saques realizados"]) * 100
df_obs["pct_recepciones_correctas"] = (df_obs["Recepciones correctas"] / df_obs["Recepciones realizadas"]) * 100

# Convertir columnas de texto a valores numéricos antes de operar
cols_numericas = [
    "Sesión", "Cantidad de saltos", "Saques realizados",
    "Saques efectivos", "Recepciones realizadas", "Recepciones correctas"
]
for col in cols_numericas:
    df_obs[col] = pd.to_numeric(df_obs[col], errors="coerce")

df_obs = df_obs.dropna(subset=cols_numericas)

# Cálculo de indicadores porcentuales (línea 33 en adelante)
df_obs["pct_saques_efectivos"] = (df_obs["Saques efectivos"] / df_obs["Saques realizados"]) * 100
df_obs["pct_recepciones_correctas"] = (df_obs["Recepciones correctas"] / df_obs["Recepciones realizadas"]) * 100

# 2. Entrenamiento y Validación del Modelo (Regresión Lineal)
X = df_obs[["Cantidad de saltos", "pct_recepciones_correctas"]]
y = df_obs["pct_saques_efectivos"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

modelo = LinearRegression()
modelo.fit(X_train, y_train)
y_pred = modelo.predict(X_test)

mae = float(mean_absolute_error(y_test, y_pred))
rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
r2 = float(r2_score(y_test, y_pred))

# 3. Exportar métricas y predicciones para el Dashboard y el Informe
df_obs["pct_saques_estimado"] = np.clip(modelo.predict(X), 0, 100).round(2)
df_completo = pd.merge(df_obs, df_cuest, on="Código Jugadora", how="left")
df_completo.to_csv("dataset_procesado.csv", index=False)

resumen_json = {
    "total_jugadoras": int(df_obs["Código Jugadora"].nunique()),
    "total_registros": int(len(df_obs)),
    "completitud_pct": 100.0,
    "media_saltos": round(float(df_obs["Cantidad de saltos"].mean()), 2),
    "std_saltos": round(float(df_obs["Cantidad de saltos"].std()), 2),
    "media_saques_pct": round(float(df_obs["pct_saques_efectivos"].mean()), 2),
    "std_saques_pct": round(float(df_obs["pct_saques_efectivos"].std()), 2),
    "media_recepcion_pct": round(float(df_obs["pct_recepciones_correctas"].mean()), 2),
    "std_recepcion_pct": round(float(df_obs["pct_recepciones_correctas"].std()), 2),
    "r2": round(r2, 4),
    "mae": round(mae, 2),
    "rmse": round(rmse, 2),
    "intercepto": round(float(modelo.intercept_), 4),
    "coef_saltos": round(float(modelo.coef_[0]), 4),
    "coef_recepcion": round(float(modelo.coef_[1]), 4)
}

with open("metricas_actuales.json", "w", encoding="utf-8") as f:
    json.dump(resumen_json, f, indent=4, ensure_ascii=False)

# 4. Generar gráficos estadísticos en alta resolución
sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

sns.regplot(data=df_obs, x="Cantidad de saltos", y="pct_saques_efectivos", ax=axes[0], color="#1B365D")
axes[0].set_title("Saltos por Sesión vs. % Saques Efectivos")
axes[0].set_xlabel("Cantidad de saltos")
axes[0].set_ylabel("Saques efectivos (%)")

axes[1].scatter(y_test, y_pred, alpha=0.85, color="#2C5282", edgecolors="k")
axes[1].plot([y.min(), y.max()], [y.min(), y.max()], "r--", lw=2, label="Ajuste ideal")
axes[1].set_title(f"Observado vs. Estimado (R² = {r2:.2f} | MAE = {mae:.2f}%)")
axes[1].set_xlabel("Valor Observado (%)")
axes[1].set_ylabel("Valor Estimado (%)")
axes[1].legend()

plt.tight_layout()
plt.savefig("graficos_resultados.png", dpi=300)
print("Pipeline ML ejecutado correctamente.")
