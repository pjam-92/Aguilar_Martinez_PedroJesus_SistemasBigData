"""
01_generar_datos.py
Genera datos sintéticos de ventas de la cadena SuperFresh.
Fuentes simuladas:
  - Historial de ventas (ventas.csv)
  - Datos climáticos (clima.csv)
  - Promociones (promociones.csv)
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta

np.random.seed(42)
# --- Parámetros ---
FECHA_INICIO = datetime(2022, 1, 1)
FECHA_FIN = datetime(2024, 12, 31)
TIENDAS = ["Murcia Centro", "Cartagena", "Lorca"]
PRODUCTOS = {
    "Leche entera 1L": {"base": 120, "categoria": "Lácteos"},
    "Pan de molde": {"base": 200, "categoria": "Panadería"},
    "Agua mineral 1.5L": {"base": 150, "categoria": "Bebidas"},
    "Cerveza pack 6": {"base": 80, "categoria": "Bebidas"},
    "Helado vainilla 500ml": {"base": 40, "categoria": "Congelados"},
    "Paraguas plegable": {"base": 5, "categoria": "Bazar"},
    "Protector solar": {"base": 10, "categoria": "Higiene"},
    "Turron de Jijona": {"base": 3, "categoria": "Dulces"},
}
fechas = pd.date_range(FECHA_INICIO, FECHA_FIN, freq="D")

# --- 1. Generar datos climáticos (fuente externa simulada) ---
clima_registros = []
for fecha in fechas:
    mes = fecha.month
    # Temperatura base estacional (Murcia)
    temp_base = 15 + 12 * np.sin((mes - 4) * np.pi / 6)
    temp = temp_base + np.random.normal(0, 3)
    # Probabilidad de lluvia (más en otoño/invierno)
    prob_lluvia = 0.05 + 0.15 * np.cos((mes - 1) * np.pi / 6)
    lluvia = 1 if np.random.random() < max(0, prob_lluvia) else 0
    clima_registros.append({
        "fecha": fecha.strftime("%Y-%m-%d"),
        "temperatura_media": round(temp, 1),
        "lluvia": lluvia
    })
df_clima = pd.DataFrame(clima_registros)
df_clima.to_csv("data/clima.csv", index=False)

# --- 2. Generar promociones (fuente interna simulada) ---
promo_registros = []
for producto in PRODUCTOS:
    # Generar entre 6 y 12 períodos de promoción por producto
    n_promos = np.random.randint(6, 13)
    for _ in range(n_promos):
        inicio = FECHA_INICIO + timedelta(days=np.random.randint(0, (FECHA_FIN - FECHA_INICIO).days - 7))
        duracion = np.random.choice([3, 5, 7, 14])
        descuento = np.random.choice([10, 15, 20, 25, 30])
        for d in range(duracion):
            promo_registros.append({
                "fecha": (inicio + timedelta(days=d)).strftime("%Y-%m-%d"),
                "producto": producto,
                "descuento_pct": descuento
            })

df_promo = pd.DataFrame(promo_registros)
df_promo = df_promo.drop_duplicates(subset=["fecha", "producto"], keep="last")
df_promo.to_csv("data/promociones.csv", index=False)

# --- 3. Generar ventas históricas ---
ventas_registros = []
promo_lookup = set(zip(df_promo["fecha"], df_promo["producto"]))
promo_desc = {(r["fecha"], r["producto"]): r["descuento_pct"] for _, r in df_promo.iterrows()}
clima_lookup = {r["fecha"]: r for _, r in df_clima.iterrows()}

for fecha in fechas:
    fecha_str = fecha.strftime("%Y-%m-%d")
    mes = fecha.month
    dia_semana = fecha.dayofweek  # 0=lunes, 6=domingo
    clima_dia = clima_lookup.get(fecha_str, {"temperatura_media": 20, "lluvia": 0})

    for tienda in TIENDAS:
        for producto, info in PRODUCTOS.items():
            base = info["base"]

            # Factor estacional
            if producto == "Helado vainilla 500ml":
                estacional = 1 + 2.5 * max(0, np.sin((mes - 3) * np.pi / 6))
            elif producto == "Cerveza pack 6":
                estacional = 1 + 1.2 * max(0, np.sin((mes - 3) * np.pi / 6))
            elif producto == "Agua mineral 1.5L":
                estacional = 1 + 1.5 * max(0, np.sin((mes - 3) * np.pi / 6))
            elif producto == "Paraguas plegable":
                estacional = 1 + 4 * clima_dia["lluvia"]
            elif producto == "Protector solar":
                estacional = 1 + 3 * max(0, np.sin((mes - 3) * np.pi / 6))
            elif producto == "Turron de Jijona":
                estacional = 0.1 + 8 * (1 if mes in [11, 12] else 0)
            else:
                estacional = 1 + 0.1 * np.sin((mes - 1) * np.pi / 6)

            # Factor día de semana (más ventas viernes-sábado)
            factor_dia = 1.0 + 0.3 * (dia_semana >= 4) + 0.15 * (dia_semana == 5)

            # Factor promoción
            desc = promo_desc.get((fecha_str, producto), 0)
            factor_promo = 1 + desc * 0.02  # cada 1% descuento sube 2% ventas

            # Factor temperatura para bebidas
            factor_temp = 1.0
            if info["categoria"] == "Bebidas":
                factor_temp = 1 + max(0, (clima_dia["temperatura_media"] - 25)) * 0.03

            # Factor tienda
            factor_tienda = {"Murcia Centro": 1.2, "Cartagena": 1.0, "Lorca": 0.8}[tienda]

            unidades = base * estacional * factor_dia * factor_promo * factor_temp * factor_tienda
            unidades = max(0, int(unidades + np.random.normal(0, unidades * 0.1)))

            ventas_registros.append({
                "fecha": fecha_str,
                "tienda": tienda,
                "producto": producto,
                "categoria": info["categoria"],
                "unidades_vendidas": unidades,
                "precio_unitario": round(np.random.uniform(1.5, 8.0), 2),
                "descuento_pct": desc
            })

df_ventas = pd.DataFrame(ventas_registros)
df_ventas.to_csv("data/ventas.csv", index=False)

print(f"Datos generados correctamente:")
print(f"  - ventas.csv: {len(df_ventas)} registros")
print(f"  - clima.csv: {len(df_clima)} registros")
print(f"  - promociones.csv: {len(df_promo)} registros")
print(f"  Periodo: {FECHA_INICIO.date()} a {FECHA_FIN.date()}")
print(f"  Tiendas: {', '.join(TIENDAS)}")
print(f"  Productos: {len(PRODUCTOS)}")
