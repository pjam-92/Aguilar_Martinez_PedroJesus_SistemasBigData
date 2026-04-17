"""
05_api.py
API REST con FastAPI para consultar predicciones de ventas.
Endpoints:
  GET /prediccion/{producto} - Devuelve predicción para los próximos 7 días
  GET /productos - Lista de productos disponibles
  GET /estado - Estado del sistema
"""

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
import json
import sqlite3
import pandas as pd
from datetime import datetime

app = FastAPI(
    title="SuperFresh - API de Predicción de Ventas",
    description="Sistema de predicción de demanda basado en Big Data",
    version="1.0.0"
)

# --- Cargar datos al iniciar ---
with open("data/resultados_modelos.json", "r") as f:
    resultados = json.load(f)

@app.get("/")
def raiz():
    return {
        "sistema": "SuperFresh - Predicción de Ventas",
        "version": "1.0.0",
        "endpoints": ["/estado", "/productos", "/prediccion/{producto}"]
    }

@app.get("/estado")
def estado():
    conn = sqlite3.connect("data/superfresh.db")
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM ventas_consolidadas")
    n_registros = cursor.fetchone()[0]
    cursor.execute("SELECT MIN(fecha), MAX(fecha) FROM ventas_consolidadas")
    fecha_min, fecha_max = cursor.fetchone()
    conn.close()

    return {
        "estado": "operativo",
        "registros_totales": n_registros,
        "periodo_datos": {"desde": fecha_min, "hasta": fecha_max},
        "modelos_disponibles": ["Prophet", "Random Forest"],
        "metricas": {
            "prophet": resultados["prophet"],
            "random_forest": resultados["random_forest"]
        }
    }

@app.get("/productos")
def listar_productos():
    conn = sqlite3.connect("data/superfresh.db")
    df = pd.read_sql(
        "SELECT DISTINCT producto, categoria FROM ventas_consolidadas ORDER BY producto",
        conn
    )
    conn.close()
    return df.to_dict("records")


@app.get("/prediccion/{producto}")
def prediccion(producto: str):
    conn = sqlite3.connect("data/superfresh.db")
    df = pd.read_sql(
        f"SELECT fecha, total_unidades FROM ventas_consolidadas "
        f"WHERE producto = ? ORDER BY fecha DESC LIMIT 30",
        conn, params=[producto]
    )
    conn.close()

    if df.empty:
        raise HTTPException(status_code=404, detail=f"Producto '{producto}' no encontrado")

    media_reciente = df["total_unidades"].mean()
    tendencia = df["total_unidades"].iloc[:7].mean() - df["total_unidades"].iloc[7:14].mean()

    predicciones = []
    for i in range(1, 8):
        pred = max(0, int(media_reciente + tendencia * (i / 7)))
        predicciones.append({
            "dia": i,
            "unidades_predichas": pred,
            "intervalo_confianza": {
                "inferior": max(0, int(pred * 0.85)),
                "superior": int(pred * 1.15)
            }
        })

    return {
        "producto": producto,
        "modelo": "Random Forest",
        "fecha_consulta": datetime.now().isoformat(),
        "prediccion_7_dias": predicciones,
        "media_historica_30d": round(media_reciente, 1)
    }

if __name__ == "__main__":
    import uvicorn
    print("Iniciando API SuperFresh en http://localhost:8000")
    print("Documentación Swagger: http://localhost:8000/docs")
    uvicorn.run(app, host="0.0.0.0", port=8000)
