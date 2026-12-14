"""
Limpia letras_historicas_bancos.csv y arma un panel: una nota por
banco x agencia x semestre.

Usa el codClasificadora del link del PDF para identificar la agencia
(el nombre de columna que saco el scraper NO es confiable).

Salidas:
  - panel_letras_largo.csv : una fila por banco/agencia/semestre
  - panel_letras_ancho.csv : una fila por banco/agencia, una columna por semestre
"""

import os
import re
import pandas as pd
import numpy as np

# Entrada: letras_historicas.csv (4 tipos de entidad). Si no existe, usa el archivo antiguo de bancos.
ENTRADA = "letras_historicas.csv" if os.path.exists("letras_historicas.csv") else "letras_historicas_bancos.csv"

# codClasificadora -> agencia. CONFIRMADOS con la web (periodo 202601).
# 000407 y 000410 NO estan confirmados (por eliminacion: Class y Microrate).
AGENCIAS = {
    "000408": "Apoyo_y_Asociados",
    "000406": "Moodys_Local",
    "000409": "PCR",
    "001196": "JCR",
    "000407": "Class_y_Asociados",   # SIN CONFIRMAR
    "000410": "Microrate",           # SIN CONFIRMAR
}
SIN_CONFIRMAR = {"000407", "000410"}

# Escala de la SBS (menor numero = menor riesgo)
ESCALA = {"A+": 1, "A": 2, "A-": 3, "B+": 4, "B": 5, "B-": 6,
          "C+": 7, "C": 8, "C-": 9, "D+": 10, "D": 11, "D-": 12, "E": 13}
# "RET" = clasificacion retirada (no es una nota): se excluye

df = pd.read_csv(ENTRADA, dtype={"periodo": str})
print(f"Entrada: {ENTRADA} | filas: {len(df)}")
if "tipo_entidad" not in df.columns:
    df["tipo_entidad"] = "Banco"

df["cod"] = df["url_pdf"].str.extract(r"codClasificadora=(\d+)")
df["agencia"] = df["cod"].map(AGENCIAS)

desconocidos = df[df["agencia"].isna()]["cod"].unique()
if len(desconocidos):
    print(f"AVISO: codigos sin agencia asignada: {list(desconocidos)}")
    df["agencia"] = df["agencia"].fillna("Cod_" + df["cod"].astype(str))

# Ratings validos
df["clasificacion"] = df["clasificacion"].astype(str).str.strip()
n_ret = int((df["clasificacion"] == "RET").sum())
if n_ret:
    print(f"Se excluyen {n_ret} filas con clasificacion retirada (RET)")
    df = df[df["clasificacion"] != "RET"].copy()
invalidos = df[~df["clasificacion"].isin(ESCALA)]
if len(invalidos):
    print(f"AVISO: {len(invalidos)} filas con nota fuera de la escala:")
    print(invalidos["clasificacion"].value_counts().to_string())
df = df[df["clasificacion"].isin(ESCALA)].copy()

# Conflictos: mismo banco/agencia/semestre con notas distintas
conf = df.groupby(["entidad", "periodo", "cod"])["clasificacion"].nunique()
n_conf = int((conf > 1).sum())
print(f"Casos con notas distintas para el mismo banco/agencia/semestre: {n_conf}")

# Una sola nota por banco x agencia x semestre
panel = (df.sort_values(["entidad", "periodo", "cod"])
           .drop_duplicates(["entidad", "periodo", "cod"], keep="first")
           .copy())

panel["riesgo_ordinal"] = panel["clasificacion"].map(ESCALA)
panel["anio"] = panel["periodo"].str[:4].astype(int)
panel["semestre"] = panel["periodo"].str[4:].astype(int)   # 1 = marzo, 2 = septiembre
panel["t"] = panel["anio"] * 2 + panel["semestre"]         # indice de tiempo semestral

panel = panel[["tipo_entidad", "entidad", "agencia", "cod", "periodo", "anio", "semestre", "t",
               "clasificacion", "riesgo_ordinal"]].sort_values(["entidad", "agencia", "t"])
panel.to_csv("panel_letras_largo.csv", index=False)

ancho = panel.pivot_table(index=["tipo_entidad", "entidad", "agencia"], columns="periodo",
                          values="clasificacion", aggfunc="first")
ancho.to_csv("panel_letras_ancho.csv")

# ------------------------------------------------------------------ resumen
print(f"\nFilas del panel: {len(panel)}  |  entidades: {panel['entidad'].nunique()}")
print("\nEntidades y filas por tipo:")
print(panel.groupby("tipo_entidad").agg(entidades=("entidad", "nunique"), filas=("entidad", "size")).to_string())
print(f"\nPeriodos: {panel['periodo'].min()} a {panel['periodo'].max()}")
print("\nFilas por agencia:")
print(panel["agencia"].value_counts().to_string())
print("\nFilas por periodo:")
print(panel.groupby("periodo").size().to_string())

sc = panel[panel["cod"].isin(SIN_CONFIRMAR)]
if len(sc):
    print("\nEjemplos de agencias SIN CONFIRMAR (compara con la web):")
    print(sc.drop_duplicates("cod")[["cod", "agencia", "entidad", "periodo", "clasificacion"]]
            .to_string(index=False))

# Cuanto cambian las notas de un semestre al siguiente (base para el modelo)
panel = panel.sort_values(["entidad", "agencia", "t"])
panel["riesgo_siguiente"] = panel.groupby(["entidad", "agencia"])["riesgo_ordinal"].shift(-1)
panel["t_siguiente"] = panel.groupby(["entidad", "agencia"])["t"].shift(-1)
par = panel[panel["t_siguiente"] == panel["t"] + 1].copy()   # solo semestres consecutivos
par["cambio"] = par["riesgo_siguiente"] - par["riesgo_ordinal"]

print(f"\nTransiciones semestre a semestre consecutivas: {len(par)}")
if len(par):
    print(f"  Sin cambio:        {(par['cambio'] == 0).mean():.1%}")
    print(f"  Mejora de nota:    {(par['cambio'] < 0).mean():.1%}")
    print(f"  Empeora de nota:   {(par['cambio'] > 0).mean():.1%}")
    print("  (Si 'sin cambio' es muy alto, la base 'la nota no cambia' sera muy dificil de superar)")

print("\nGuardados: panel_letras_largo.csv y panel_letras_ancho.csv")