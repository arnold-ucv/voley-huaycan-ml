import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

SHEET_ID = os.environ.get("SHEET_ID", "10PidiZyWYDWcH6mKxawEyUUEKX8nbdzPcgfdxsoyZS4")

url_obs = f"https://docs.google.com/spreadsheets/d/{SHEET_ID}/gviz/tq?tqx=out:csv&sheet=Observacion"
url_cuest = f"https://docs.google.com/spreadsheets/d/{SHEET_ID}/gviz/tq?tqx=out:csv&sheet=Cuestionario"

# 1. Extracción y limpieza (ETL)
def cargar_hoja_google(url):
    df_raw = pd.read_csv(url, header=None)
    fila_header = df_raw[df_raw.apply(lambda r: r.astype(str).str.contains("Código Jugadora").any(), axis=1)].index
    if len(fila_header) == 0:
        raise ValueError(f"No se encontró 'Código Jugadora'. Columnas leídas: {df_raw.iloc[0].tolist()}")
    idx = fila_header[0]
    df = df_raw.iloc[idx + 1:].copy()
    df.columns = df_raw.iloc[idx].astype(str).str.strip()
    return df[df["Código Jugadora"].astype(str).str.startswith("J")].copy()

df_obs = cargar_hoja_google(url_obs)
df_cuest = cargar_hoja_google(url_cuest)

cols_numericas = [
    "Sesión", "Cantidad de saltos", "Saques realizados",
    "Saques efectivos", "Recepciones realizadas", "Recepciones correctas"
]
for col in cols_numericas:
    limpio = df_obs[col].astype(str).str.strip().str.replace(",", ".", regex=False)
    df_obs[col] = pd.to_numeric(limpio, errors="coerce")

df_obs = df_obs.dropna(subset=cols_numericas)

# Cálculo de indicadores porcentuales
df_obs["pct_saques_efectivos"] = (df_obs["Saques efectivos"] / df_obs["Saques realizados"]) * 100
df_obs["pct_recepciones_correctas"] = (df_obs["Recepciones correctas"] / df_obs["Recepciones realizadas"]) * 100

# 2. Codificación ordinal de las 8 variables del Cuestionario
df_completo = pd.merge(df_obs, df_cuest, on="Código Jugadora", how="left")

mapas_ordinales = {
    "1.": {"6 a 9 años": 1, "10 a 13 años": 2, "14 a 17 años": 3, "18 años o más": 4},
    "2.": {"Menos de 6 meses": 1, "6 meses a 1 año": 2, "1 a 2 años": 3, "Más de 2 años": 4},
    "3.": {"1 día": 1, "2 días": 2, "3 días": 3, "4 días o más": 4},
    "4.": {"Menos de 1 hora": 1, "1 hora": 2, "1 hora y media": 3, "2 horas o más": 4},
    "5.": {"No": 0, "Sí": 1},
    "6.": {"Nunca": 1, "Pocas veces": 2, "Algunas veces": 3, "Siempre": 4},
    "7.": {"Nunca": 1, "Pocas veces": 2, "Algunas veces": 3, "Siempre": 4},
    "8.": {"Bajo": 1, "Moderado": 2, "Alto": 3, "Muy alto": 4}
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

cols_cuest_codificadas = []
for prefijo, mapa in mapas_ordinales.items():
    col_match = [c for c in df_completo.columns if str(c).strip().startswith(prefijo)]
    if col_match:
        col_orig = col_match[0]
        col_nueva = nombres_limpios_cuest[prefijo]
        df_completo[col_nueva] = df_completo[col_orig].astype(str).str.strip().map(mapa)
        df_completo[col_nueva] = df_completo[col_nueva].fillna(df_completo[col_nueva].median())
        cols_cuest_codificadas.append(col_nueva)

# 3. Modelo 1 (Base): Regresión Lineal Múltiple (solo indicadores de cancha)
features_base = ["Cantidad de saltos", "pct_recepciones_correctas"]
X_base = df_completo[features_base]
y = df_completo["pct_saques_efectivos"]

Xb_train, Xb_test, yb_train, yb_test = train_test_split(X_base, y, test_size=0.20, random_state=42)

modelo_lr = LinearRegression()
modelo_lr.fit(Xb_train, yb_train)
yb_pred = modelo_lr.predict(Xb_test)

mae_lr = float(mean_absolute_error(yb_test, yb_pred))
rmse_lr = float(np.sqrt(mean_squared_error(yb_test, yb_pred)))
r2_lr = float(r2_score(yb_test, yb_pred))

# 4. Modelo 2 (Ampliado): Random Forest (Cancha + Cuestionario)
features_ampliadas = features_base + cols_cuest_codificadas
X_amp = df_completo[features_ampliadas]

Xa_train, Xa_test, ya_train, ya_test = train_test_split(X_amp, y, test_size=0.20, random_state=42)

modelo_rf = RandomForestRegressor(n_estimators=150, max_depth=4, random_state=42)
modelo_rf.fit(Xa_train, ya_train)
ya_pred = modelo_rf.predict(Xa_test)

mae_rf = float(mean_absolute_error(ya_test, ya_pred))
rmse_rf = float(np.sqrt(mean_squared_error(ya_test, ya_pred)))
r2_rf = float(r2_score(ya_test, ya_pred))

# 5. Exportar dataset, métricas y gráficos
df_completo["pct_saques_estimado"] = np.clip(modelo_lr.predict(X_base), 0, 100).round(2)
df_completo["pct_saques_estimado_rf"] = np.clip(modelo_rf.predict(X_amp), 0, 100).round(2)
df_completo.to_csv("dataset_procesado.csv", index=False)

importancias = dict(zip(features_ampliadas, [round(float(v * 100), 2) for v in modelo_rf.feature_importances_]))

resumen_json = {
    "total_jugadoras": int(df_completo["Código Jugadora"].nunique()),
    "total_registros": int(len(df_completo)),
    "completitud_pct": 100.0,
    "media_saltos": round(float(df_completo["Cantidad de saltos"].mean()), 2),
    "std_saltos": round(float(df_completo["Cantidad de saltos"].std()), 2),
    "media_saques_pct": round(float(df_completo["pct_saques_efectivos"].mean()), 2),
    "std_saques_pct": round(float(df_completo["pct_saques_efectivos"].std()), 2),
    "media_recepcion_pct": round(float(df_completo["pct_recepciones_correctas"].mean()), 2),
    "std_recepcion_pct": round(float(df_completo["pct_recepciones_correctas"].std()), 2),
    "r2": round(r2_lr, 4),
    "mae": round(mae_lr, 2),
    "rmse": round(rmse_lr, 2),
    "intercepto": round(float(modelo_lr.intercept_), 4),
    "coef_saltos": round(float(modelo_lr.coef_[0]), 4),
    "coef_recepcion": round(float(modelo_lr.coef_[1]), 4),
    "rf_r2": round(r2_rf, 4),
    "rf_mae": round(mae_rf, 2),
    "rf_rmse": round(rmse_rf, 2),
    "importancia_variables": importancias
}

with open("metricas_actuales.json", "w", encoding="utf-8") as f:
    json.dump(resumen_json, f, indent=4, ensure_ascii=False)

# 6. Generar panel de 3 gráficos en alta resolución
sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(1, 3, figsize=(17, 5))

sns.regplot(data=df_completo, x="Cantidad de saltos", y="pct_saques_efectivos", ax=axes[0], color="#1B365D")
axes[0].set_title("Saltos por Sesión vs. % Saques")
axes[0].set_xlabel("Cantidad de saltos")
axes[0].set_ylabel("Saques efectivos (%)")

axes[1].scatter(yb_test, yb_pred, alpha=0.85, color="#2C5282", edgecolors="k", label=f"Reg. Lineal (R²={r2_lr:.2f})")
axes[1].scatter(ya_test, ya_pred, alpha=0.85, color="#2F855A", marker="^", edgecolors="k", label=f"Random Forest (R²={r2_rf:.2f})")
axes[1].plot([y.min(), y.max()], [y.min(), y.max()], "r--", lw=1.8, label="Ajuste ideal")
axes[1].set_title("Observado vs. Estimado (Comparativa)")
axes[1].set_xlabel("Valor Observado (%)")
axes[1].set_ylabel("Valor Estimado (%)")
axes[1].legend()

imp_series = pd.Series(importancias).sort_values(ascending=True)
imp_series.plot(kind="barh", ax=axes[2], color="#2B6CB0")
axes[2].set_title("Importancia de Variables (Cancha + Cuestionario)")
axes[2].set_xlabel("Importancia relativa (%)")

plt.tight_layout()
plt.savefig("graficos_resultados.png", dpi=300)
print("Pipeline ML comparativo ejecutado correctamente.")
