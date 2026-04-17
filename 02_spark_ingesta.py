"""
02_spark_ingesta.py
Ingesta y procesamiento de datos con Apache Spark (modo local).
- Lee las tres fuentes de datos (ventas, clima, promociones)
- Realiza joins y transformaciones
- Almacena el resultado consolidado en SQLite
"""

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, sum as spark_sum, avg, month, year, dayofweek,
    when, count, round as spark_round
)
from pyspark.sql.types import (
    StructType, StructField, StringType, IntegerType,
    FloatType, DoubleType
)
import sqlite3
import os

# --- Inicializar Spark en modo local ---
spark = SparkSession.builder \
    .appName("SuperFresh - Ingesta de Datos") \
    .master("local[*]") \
    .config("spark.driver.memory", "2g") \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN")
print("Spark inicializado correctamente.")

# --- Leer datos ---
df_ventas = spark.read.csv("data/ventas.csv", header=True, inferSchema=True)
df_clima = spark.read.csv("data/clima.csv", header=True, inferSchema=True)
df_promociones = spark.read.csv("data/promociones.csv", header=True, inferSchema=True)

print(f"\nRegistros cargados:")
print(f"  Ventas: {df_ventas.count()}")
print(f"  Clima: {df_clima.count()}")
print(f"  Promociones: {df_promociones.count()}")

# --- Transformaciones con Spark ---

# Agregar ventas diarias por producto (todas las tiendas)
df_ventas_agg = df_ventas.groupBy("fecha", "producto", "categoria") \
    .agg(
        spark_sum("unidades_vendidas").alias("total_unidades"),
        spark_round(avg("precio_unitario"), 2).alias("precio_medio"),
        spark_round(avg("descuento_pct"), 1).alias("descuento_medio")
    )

# Join con datos climáticos
df_consolidado = df_ventas_agg.join(df_clima, on="fecha", how="left")

# Añadir columnas temporales
df_consolidado = df_consolidado \
    .withColumn("mes", month(col("fecha"))) \
    .withColumn("anio", year(col("fecha"))) \
    .withColumn("dia_semana", dayofweek(col("fecha"))) \
    .withColumn("es_fin_semana", when(dayofweek(col("fecha")).isin([1, 7]), 1).otherwise(0))

print(f"\nDataset consolidado: {df_consolidado.count()} registros")
print("\nEsquema:")
df_consolidado.printSchema()

# --- Estadísticas resumen ---
print("\nResumen de ventas por categoría:")
df_ventas.groupBy("categoria") \
    .agg(
        spark_sum("unidades_vendidas").alias("total_unidades"),
        count("*").alias("num_registros")
    ) \
    .orderBy(col("total_unidades").desc()) \
    .show()

# --- Almacenar en SQLite ---
df_pandas = df_consolidado.toPandas()

os.makedirs("data", exist_ok=True)
conn = sqlite3.connect("data/superfresh.db")
df_pandas.to_sql("ventas_consolidadas", conn, if_exists="replace", index=False)

# Verificar almacenamiento
cursor = conn.cursor()
cursor.execute("SELECT COUNT(*) FROM ventas_consolidadas")
n_registros = cursor.fetchone()[0]
print(f"\nDatos almacenados en SQLite: {n_registros} registros en 'ventas_consolidadas'")

cursor.execute("SELECT producto, SUM(total_unidades) as total FROM ventas_consolidadas GROUP BY producto ORDER BY total DESC LIMIT 5")
print("\nTop 5 productos por volumen de ventas:")
for row in cursor.fetchall():
    print(f"  {row[0]}: {row[1]:,} unidades")

conn.close()
spark.stop()
print("\nProcesamiento Spark completado.")
