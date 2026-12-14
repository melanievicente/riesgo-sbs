"""
Limpieza del dataset armado (dataset_riesgo_sbs_202601.csv) y primer modelo
de proyección de riesgo.

Corre esto con: .venv\\Scripts\\python.exe limpiar_y_modelar.py
"""

import re
import pandas as pd
import numpy as np

RUTA_CSV = "dataset_riesgo_sbs_202601.csv"

# ------------------------------------------------------------------------------
# 1) CARGA
# ------------------------------------------------------------------------------
df = pd.read_csv(RUTA_CSV)
print(f"Filas originales: {len(df)}")

# ------------------------------------------------------------------------------
# 2) LIMPIAR LA COLUMNA 'rating' (quitar basura como 'de', 'Racionalidad')
# ------------------------------------------------------------------------------
# Un rating válido es 1 a 3 letras (A-D) seguidas opcionalmente de + o -
PATRON_RATING_VALIDO = re.compile(r"^[A-D]{1,3}[+-]?$")

def limpiar_rating(valor):
    if pd.isna(valor):
        return np.nan
    valor = str(valor).strip()
    return valor if PATRON_RATING_VALIDO.match(valor) else np.nan

df["rating_limpio"] = df["rating"].apply(limpiar_rating)

descartados = df[df["rating"].notna() & df["rating_limpio"].isna()]
if len(descartados) > 0:
    print(f"\nRatings descartados por no ser válidos ({len(descartados)}):")
    print(descartados[["entidad", "clasificadora", "periodo_dato", "rating"]].to_string(index=False))

# ------------------------------------------------------------------------------
# 3) NORMALIZAR 'periodo_dato' a un año de 4 dígitos
# ------------------------------------------------------------------------------
def extraer_anio(periodo_dato):
    if pd.isna(periodo_dato):
        return np.nan
    match = re.search(r"(\d{2,4})$", str(periodo_dato))
    if not match:
        return np.nan
    numero = int(match.group(1))
    return numero if numero > 100 else 2000 + numero  # Dic-25 -> 2025

df["anio"] = df["periodo_dato"].apply(extraer_anio)

# ------------------------------------------------------------------------------
# 4) VISTA RESUMEN: cuántos años de historia tenemos por entidad/clasificadora
# ------------------------------------------------------------------------------
resumen = df.groupby(["entidad", "clasificadora"])["anio"].agg(["min", "max", "count"])
print("\nResumen de cobertura histórica por entidad/clasificadora:")
print(resumen.to_string())

# ------------------------------------------------------------------------------
# 5) EJEMPLO DE MODELO SIMPLE: usar indicadores para explicar el rating vigente
# ------------------------------------------------------------------------------
# Escala ordinal (ajusta si aparecen categorías nuevas como AAA, BB, etc.)
ESCALA_RIESGO = {
    "AAA": 1, "AA+": 2, "AA": 3, "AA-": 4,
    "A+": 5, "A": 6, "A-": 7,
    "BBB+": 8, "BBB": 9, "BBB-": 10,
    "BB+": 11, "BB": 12, "BB-": 13,
    "B+": 14, "B": 15, "B-": 16,
    "CCC": 17, "CC": 18, "C": 19, "D": 20,
}

df["riesgo_ordinal"] = df["rating_limpio"].map(ESCALA_RIESGO)

# Solo nos sirven las filas que SÍ tienen rating conocido para entrenar
df_entrenamiento = df.dropna(subset=["riesgo_ordinal"]).copy()
print(f"\nFilas utilizables para entrenar (con rating válido): {len(df_entrenamiento)}")

columnas_indicadores = [
    "total_activos", "patrimonio", "resultado", "roa", "roe", "capital_global",
    "liquidez_mn", "liquidez_me", "endeudamiento_patrimonial", "cartera_atrasada",
    "cartera_alto_riesgo", "cartera_pesada", "cobertura_ca", "roae", "roaa",
]

# Nos quedamos solo con las columnas que tengan al menos algo de dato
columnas_disponibles = [c for c in columnas_indicadores if df_entrenamiento[c].notna().sum() > 3]
print(f"Columnas con suficiente dato para usar como predictoras: {columnas_disponibles}")

if len(df_entrenamiento) >= 10 and columnas_disponibles:
    from sklearn.linear_model import LinearRegression
    from sklearn.impute import SimpleImputer

    X = df_entrenamiento[columnas_disponibles]
    y = df_entrenamiento["riesgo_ordinal"]

    # Imputamos valores faltantes con la mediana (dataset chico y disperso)
    imputer = SimpleImputer(strategy="median")
    X_imputado = imputer.fit_transform(X)

    modelo = LinearRegression()
    modelo.fit(X_imputado, y)

    df_entrenamiento["riesgo_proyectado"] = modelo.predict(X_imputado)

    print("\nCoeficientes del modelo (qué tanto pesa cada indicador):")
    for col, coef in zip(columnas_disponibles, modelo.coef_):
        print(f"  {col}: {coef:.4f}")

    print("\nResultado (real vs proyectado):")
    print(df_entrenamiento[["entidad", "clasificadora", "rating_limpio", "riesgo_ordinal",
                             "riesgo_proyectado"]].to_string(index=False))
else:
    print("\nTodavía muy pocos datos con rating conocido para un modelo confiable.")
    print("Recomendado: repetir esta extracción para 2-3 periodos más (202502, 202501, 202402)")
    print("y concatenar los CSV resultantes antes de entrenar.")

# Guardar el dataset limpio
df.to_csv("dataset_riesgo_sbs_202601_limpio.csv", index=False)
print("\nGuardado: dataset_riesgo_sbs_202601_limpio.csv")
