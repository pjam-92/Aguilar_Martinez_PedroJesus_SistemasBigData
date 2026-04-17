"""
03_modelos_prediccion.py
Entrena dos modelos predictivos para predecir ventas:
  - Prophet (series temporales)
  - Random Forest (regresión con features)
Evalúa con MAE, RMSE y R².
"""

import pandas as pd
import numpy as np
from prophet import Prophet
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import sqlite3
import json
import warnings
warnings.filterwarnings("ignore")

# --- Cargar datos consolidados ---
conn = sqlite3.connect("data/superfresh.db")
df = pd.read_sql("SELECT * FROM ventas_consolidadas", conn)
conn.close()

df["fecha"] = pd.to_datetime(df["fecha"])
print(f"Datos cargados: {len(df)} registros")
print(f"Periodo: {df['fecha'].min().date()} a {df['fecha'].max().date()}")

# Seleccionar un producto representativo para el modelo detallado
PRODUCTO = "Agua mineral 1.5L"
df_producto = df[df["producto"] == PRODUCTO].copy()
df_producto = df_producto.sort_values("fecha")

print(f"\nProducto seleccionado: {PRODUCTO}")
print(f"Registros: {len(df_producto)}")

# =================================================================
# MODELO 1: Prophet (series temporales)
# =================================================================
print("\n" + "=" * 60)
print("MODELO 1: Prophet")
print("=" * 60)

# Preparar datos para Prophet
df_prophet = df_producto[["fecha", "total_unidades"]].rename(
    columns={"fecha": "ds", "total_unidades": "y"}
)

# División temporal: 80% train, 20% test
split_idx = int(len(df_prophet) * 0.8)
train_prophet = df_prophet.iloc[:split_idx]
test_prophet = df_prophet.iloc[split_idx:]

print(f"Train: {len(train_prophet)} días | Test: {len(test_prophet)} días")

# Entrenar Prophet
model_prophet = Prophet(
    yearly_seasonality=True,
    weekly_seasonality=True,
    daily_seasonality=False,
    changepoint_prior_scale=0.05
)
model_prophet.fit(train_prophet)

# Predecir
forecast = model_prophet.predict(test_prophet[["ds"]])
y_pred_prophet = forecast["yhat"].values
y_true_prophet = test_prophet["y"].values

# Métricas Prophet
mae_prophet = mean_absolute_error(y_true_prophet, y_pred_prophet)
rmse_prophet = np.sqrt(mean_squared_error(y_true_prophet, y_pred_prophet))
r2_prophet = r2_score(y_true_prophet, y_pred_prophet)

print(f"\nResultados Prophet:")
print(f"  MAE:  {mae_prophet:.2f} unidades")
print(f"  RMSE: {rmse_prophet:.2f} unidades")
print(f"  R²:   {r2_prophet:.4f}")

# =================================================================
# MODELO 2: Random Forest
# =================================================================
print("\n" + "=" * 60)
print("MODELO 2: Random Forest")
print("=" * 60)

# Preparar features
df_rf = df_producto.copy()
df_rf["mes"] = df_rf["fecha"].dt.month
df_rf["dia_semana"] = df_rf["fecha"].dt.dayofweek
df_rf["dia_anio"] = df_rf["fecha"].dt.dayofyear
df_rf["es_fin_semana"] = (df_rf["dia_semana"] >= 5).astype(int)
df_rf["temperatura_media"] = df_rf["temperatura_media"].fillna(20)
df_rf["lluvia"] = df_rf["lluvia"].fillna(0)
df_rf["descuento_medio"] = df_rf["descuento_medio"].fillna(0)

# Lag features (ventas de los 7 días anteriores)
for lag in [1, 3, 7]:
    df_rf[f"ventas_lag_{lag}"] = df_rf["total_unidades"].shift(lag)

# Media móvil
df_rf["media_movil_7"] = df_rf["total_unidades"].rolling(7).mean()
df_rf = df_rf.dropna()

FEATURES = [
    "mes", "dia_semana", "dia_anio", "es_fin_semana",
    "temperatura_media", "lluvia", "descuento_medio",
    "ventas_lag_1", "ventas_lag_3", "ventas_lag_7", "media_movil_7"
]

X = df_rf[FEATURES]
y = df_rf["total_unidades"]

# División temporal
split_idx_rf = int(len(X) * 0.8)
X_train, X_test = X.iloc[:split_idx_rf], X.iloc[split_idx_rf:]
y_train, y_test = y.iloc[:split_idx_rf], y.iloc[split_idx_rf:]

print(f"Train: {len(X_train)} | Test: {len(X_test)}")

# Entrenar Random Forest
rf_model = RandomForestRegressor(
    n_estimators=200,
    max_depth=15,
    min_samples_split=5,
    random_state=42,
    n_jobs=-1
)
rf_model.fit(X_train, y_train)

# Predecir
y_pred_rf = rf_model.predict(X_test)

# Métricas Random Forest
mae_rf = mean_absolute_error(y_test, y_pred_rf)
rmse_rf = np.sqrt(mean_squared_error(y_test, y_pred_rf))
r2_rf = r2_score(y_test, y_pred_rf)

print(f"\nResultados Random Forest:")
print(f"  MAE:  {mae_rf:.2f} unidades")
print(f"  RMSE: {rmse_rf:.2f} unidades")
print(f"  R²:   {r2_rf:.4f}")

# Importancia de features
importancias = pd.DataFrame({
    "feature": FEATURES,
    "importancia": rf_model.feature_importances_
}).sort_values("importancia", ascending=False)

print(f"\nImportancia de variables (Random Forest):")
for _, row in importancias.iterrows():
    print(f"  {row['feature']:25s} {row['importancia']:.4f}")

# =================================================================
# COMPARATIVA
# =================================================================
print("\n" + "=" * 60)
print("COMPARATIVA DE MODELOS")
print("=" * 60)
print(f"{'Métrica':<10} {'Prophet':>12} {'Random Forest':>15} {'Mejor':>12}")
print("-" * 52)
print(f"{'MAE':<10} {mae_prophet:>12.2f} {mae_rf:>15.2f} {'RF' if mae_rf < mae_prophet else 'Prophet':>12}")
print(f"{'RMSE':<10} {rmse_prophet:>12.2f} {rmse_rf:>15.2f} {'RF' if rmse_rf < rmse_prophet else 'Prophet':>12}")
print(f"{'R²':<10} {r2_prophet:>12.4f} {r2_rf:>15.4f} {'RF' if r2_rf > r2_prophet else 'Prophet':>12}")

# Guardar resultados para el dashboard
resultados = {
    "producto": PRODUCTO,
    "prophet": {"MAE": mae_prophet, "RMSE": rmse_prophet, "R2": r2_prophet},
    "random_forest": {"MAE": mae_rf, "RMSE": rmse_rf, "R2": r2_rf},
    "importancia_features": importancias.to_dict("records"),
    "predicciones_rf": {
        "fechas": df_rf["fecha"].iloc[split_idx_rf:].dt.strftime("%Y-%m-%d").tolist(),
        "real": y_test.tolist(),
        "predicho": y_pred_rf.tolist()
    },
    "predicciones_prophet": {
        "fechas": test_prophet["ds"].dt.strftime("%Y-%m-%d").tolist(),
        "real": y_true_prophet.tolist(),
        "predicho": y_pred_prophet.tolist()
    }
}

with open("data/resultados_modelos.json", "w") as f:
    json.dump(resultados, f, indent=2, default=str)

print("\nResultados guardados en data/resultados_modelos.json")
