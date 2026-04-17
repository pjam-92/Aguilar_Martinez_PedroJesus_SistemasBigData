"""
04_dashboard.py
Genera el cuadro de mando con visualizaciones:
  1. Evolución temporal de ventas
  2. Predicciones vs valores reales
  3. Comparativa de métricas entre modelos
  4. Importancia de variables
  5. Ventas por categoría y estacionalidad
"""

import json
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import sqlite3
import os

os.makedirs("graficos", exist_ok=True)

# Colores corporativos
AZUL = "#003594"
NARANJA = "#ff5b41"
GRIS = "#6b7280"
VERDE = "#10b981"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.grid": True,
    "grid.alpha": 0.3,
})

# --- Cargar resultados ---
with open("data/resultados_modelos.json", "r") as f:
    resultados = json.load(f)

conn = sqlite3.connect("data/superfresh.db")
df = pd.read_sql("SELECT * FROM ventas_consolidadas", conn)
conn.close()
df["fecha"] = pd.to_datetime(df["fecha"])

# =================================================================
# GRÁFICO 1: Evolución temporal de ventas (producto principal)
# =================================================================
producto = resultados["producto"]
df_prod = df[df["producto"] == producto].sort_values("fecha")
df_mensual = df_prod.groupby(df_prod["fecha"].dt.to_period("M")).agg(
    total=("total_unidades", "sum")
).reset_index()
df_mensual["fecha"] = df_mensual["fecha"].dt.to_timestamp()

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(df_mensual["fecha"], df_mensual["total"], color=AZUL, linewidth=2)
ax.fill_between(df_mensual["fecha"], df_mensual["total"], alpha=0.1, color=AZUL)
ax.set_title(f"Evolución mensual de ventas - {producto}")
ax.set_ylabel("Unidades vendidas")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("graficos/01_evolucion_ventas.png", dpi=150)
plt.close()
print("Gráfico 1: Evolución de ventas guardado")

# =================================================================
# GRÁFICO 2: Predicciones vs Real (Random Forest)
# =================================================================
pred_rf = resultados["predicciones_rf"]
fechas_rf = pd.to_datetime(pred_rf["fechas"])

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(fechas_rf, pred_rf["real"], color=AZUL, linewidth=1.2, label="Real", alpha=0.7)
ax.plot(fechas_rf, pred_rf["predicho"], color=NARANJA, linewidth=1.2, label="Predicción RF", alpha=0.8)
ax.set_title(f"Random Forest: Predicciones vs Valores Reales - {producto}")
ax.set_ylabel("Unidades vendidas")
ax.legend(loc="upper right")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("graficos/02_prediccion_rf.png", dpi=150)
plt.close()
print("Gráfico 2: Predicción RF guardado")

# =================================================================
# GRÁFICO 3: Comparativa de métricas
# =================================================================
metricas = ["MAE", "RMSE", "R²"]
prophet_vals = [
    resultados["prophet"]["MAE"],
    resultados["prophet"]["RMSE"],
    resultados["prophet"]["R2"]
]
rf_vals = [
    resultados["random_forest"]["MAE"],
    resultados["random_forest"]["RMSE"],
    resultados["random_forest"]["R2"]
]

fig, axes = plt.subplots(1, 3, figsize=(10, 3.5))
for i, (met, p_val, r_val) in enumerate(zip(metricas, prophet_vals, rf_vals)):
    bars = axes[i].bar(["Prophet", "Random\nForest"], [p_val, r_val],
                       color=[AZUL, NARANJA], width=0.5)
    axes[i].set_title(met, fontweight="bold")
    for bar, val in zip(bars, [p_val, r_val]):
        axes[i].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01 * bar.get_height(),
                     f"{val:.2f}", ha="center", va="bottom", fontsize=9)

plt.suptitle("Comparativa de Modelos Predictivos", fontsize=13, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig("graficos/03_comparativa_modelos.png", dpi=150, bbox_inches="tight")
plt.close()
print("Gráfico 3: Comparativa guardada")

# =================================================================
# GRÁFICO 4: Importancia de variables
# =================================================================
imp = resultados["importancia_features"]
features = [d["feature"] for d in imp]
valores = [d["importancia"] for d in imp]

fig, ax = plt.subplots(figsize=(8, 4))
colors = [NARANJA if v == max(valores) else AZUL for v in valores]
ax.barh(features[::-1], valores[::-1], color=colors[::-1])
ax.set_title("Importancia de Variables (Random Forest)")
ax.set_xlabel("Importancia relativa")
plt.tight_layout()
plt.savefig("graficos/04_importancia_features.png", dpi=150)
plt.close()
print("Gráfico 4: Importancia de features guardado")

# =================================================================
# GRÁFICO 5: Ventas por categoría (heatmap estacional)
# =================================================================
df["mes"] = df["fecha"].dt.month
df_cat_mes = df.groupby(["categoria", "mes"]).agg(
    total=("total_unidades", "sum")
).reset_index()

pivot = df_cat_mes.pivot(index="categoria", columns="mes", values="total")
meses_nombres = ["Ene", "Feb", "Mar", "Abr", "May", "Jun",
                 "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"]

fig, ax = plt.subplots(figsize=(10, 4))
im = ax.imshow(pivot.values, aspect="auto", cmap="YlOrRd")
ax.set_xticks(range(12))
ax.set_xticklabels(meses_nombres)
ax.set_yticks(range(len(pivot.index)))
ax.set_yticklabels(pivot.index)
ax.set_title("Mapa de Calor: Ventas por Categoría y Mes")
plt.colorbar(im, ax=ax, label="Unidades vendidas")
plt.tight_layout()
plt.savefig("graficos/05_heatmap_estacional.png", dpi=150)
plt.close()
print("Gráfico 5: Heatmap estacional guardado")

print("\nTodos los gráficos generados en /graficos/")
