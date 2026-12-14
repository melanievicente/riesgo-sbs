"""
Comparacion de 4 modelos para proyectar la clasificacion de riesgo (bancos).

Reusa el mismo panel banco-anio de modelo_proyeccion.py (indicadores +
nota previa) y entrena/valida 4 modelos distintos con la misma validacion
por anio (entrena con anios < anio_test, prueba en anio_test), para que
la comparacion sea justa entre modelos.

Entradas (en la misma carpeta):
  - dataset_riesgo_sbs_202601_limpio.csv
  - panel_letras_largo.csv

Salidas:
  - modelo_dataset.csv            : tabla usada para entrenar (igual que antes)
  - comparacion_modelos.csv       : MAE de cada modelo por anio de prueba
  - proyeccion_4_modelos_2027.csv : nota esperada por cada uno de los 4 modelos
"""

import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

warnings.filterwarnings("ignore")

IND_CSV = "dataset_riesgo_sbs_202601_limpio.csv"
LET_CSV = "panel_letras_largo.csv"

ESCALA = {"A+": 1, "A": 2, "A-": 3, "B+": 4, "B": 5, "B-": 6,
          "C+": 7, "C": 8, "C-": 9, "D": 10, "E": 11}
INV = {v: k for k, v in ESCALA.items()}
FEATS = ["capital_global", "roe_u", "liquidez_mn", "liquidez_me"]


def clave(s):
    """Nombre sin puntos, parentesis ni espacios: 'BN. SANTANDER CONS.' == 'BN SANTANDER CONS'"""
    return s.astype(str).str.upper().str.replace(r"[^A-Z0-9]", "", regex=True)


# ---------------------------------------------------------------- 1) indicadores
ind = pd.read_csv(IND_CSV)
ind["entidad"] = clave(ind["entidad"])
ind["anio"] = pd.to_numeric(ind["anio"], errors="coerce")
ind = ind.dropna(subset=["anio"])
ind["anio"] = ind["anio"].astype(int)
ind["roe_u"] = ind["roe"].where(ind["roe"].notna(), ind["roae"])
banco_anio = ind.groupby(["entidad", "anio"])[FEATS].mean().reset_index()

# ---------------------------------------------------------------- 2) notas (solo marzo)
let = pd.read_csv(LET_CSV, dtype={"periodo": str})
nombres = dict(zip(clave(let["entidad"]), let["entidad"].astype(str).str.strip()))
let["entidad"] = clave(let["entidad"])
let = let[let["semestre"] == 1]
nota = (let.groupby(["entidad", "anio"])["riesgo_ordinal"].median().reset_index()
           .rename(columns={"anio": "anio_nota", "riesgo_ordinal": "score"}))

faltan = sorted(set(nota["entidad"]) - set(banco_anio["entidad"]))
if faltan:
    print("AVISO: bancos con nota pero sin indicadores (sin PDF o nombre muy distinto):",
          [nombres.get(f, f) for f in faltan])

# ---------------------------------------------------------------- 3) tabla de modelo
nota["anio_ind"] = nota["anio_nota"] - 1
df = nota.merge(banco_anio, left_on=["entidad", "anio_ind"], right_on=["entidad", "anio"], how="inner")
df = df.drop(columns=["anio"]).sort_values(["entidad", "anio_nota"])

prev = nota.rename(columns={"anio_nota": "a", "score": "score_prev"})[["entidad", "a", "score_prev"]]
prev["anio_nota"] = prev["a"] + 1
df = df.merge(prev[["entidad", "anio_nota", "score_prev"]], on=["entidad", "anio_nota"], how="left")
for f in FEATS:
    df["d_" + f] = df.groupby("entidad")[f].diff()

df.assign(entidad=df["entidad"].map(nombres)).to_csv("modelo_dataset.csv", index=False)
print(f"Filas banco-anio para modelar: {len(df)}  |  bancos: {df['entidad'].nunique()}")

COLS = ["score_prev"] + FEATS + ["d_" + f for f in FEATS]
base = df.dropna(subset=["score_prev"])   # mismas filas para los 4 modelos

# ---------------------------------------------------------------- 4) los 4 modelos
# Los 2 lineales necesitan escalado de variables; los 2 de arboles no lo necesitan
# (un arbol decide por umbrales, no le afecta que una variable este en otra escala),
# pero usar el mismo pipeline (imputar + escalar) no les hace dano y simplifica el codigo.
MODELOS = {
    "Ridge":              lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                                 Ridge(alpha=3.0)),
    "Lasso":               lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                                 Lasso(alpha=0.1, max_iter=5000)),
    "Arbol_Decision":      lambda: make_pipeline(SimpleImputer(strategy="median"),
                                                 DecisionTreeRegressor(max_depth=3, min_samples_leaf=5,
                                                                        random_state=0)),
    "Random_Forest":       lambda: make_pipeline(SimpleImputer(strategy="median"),
                                                 RandomForestRegressor(n_estimators=300, max_depth=4,
                                                                        min_samples_leaf=3, random_state=0)),
}

# ---------------------------------------------------------------- 5) validacion por anio
filas = []
for anio_test in sorted(base["anio_nota"].unique()):
    tr = base[base["anio_nota"] < anio_test]
    te = base[base["anio_nota"] == anio_test]
    if len(tr) < 10 or len(te) == 0:
        continue
    fila = {"anio_test": anio_test, "n": len(te),
            "Persistencia": np.abs(te["score"] - te["score_prev"]).mean()}
    for nombre, constructor in MODELOS.items():
        m = constructor().fit(tr[COLS], tr["score"])
        pred = np.clip(m.predict(te[COLS]), 1, 11)
        fila[nombre] = np.abs(te["score"] - pred).mean()
    filas.append(fila)

res = pd.DataFrame(filas).round(3)
res.to_csv("comparacion_modelos.csv", index=False)
print("\nError medio absoluto en escalones de nota, por anio de prueba (menor = mejor):")
print(res.to_string(index=False))

promedio = res.drop(columns=["anio_test", "n"]).mean().sort_values()
print("\nPromedio de los 3 anios (ordenado de mejor a peor):")
print(promedio.round(3).to_string())
print("\n'Persistencia' = asumir que la nota no cambia. Es la referencia a superar.")

# ---------------------------------------------------------------- 6) proyeccion Marzo 2027
proy = []
for ent, g in banco_anio.groupby("entidad"):
    g = g.sort_values("anio").tail(4)
    fila = {"entidad": ent}
    for f in FEATS:
        s = g[["anio", f]].dropna()
        if len(s) >= 3:
            k = np.polyfit(s["anio"], s[f], 1)
            fila[f] = float(np.polyval(k, 2026))
        elif len(s) >= 1:
            fila[f] = float(s[f].iloc[-1])
        else:
            fila[f] = np.nan
        ult = s[f].iloc[-1] if len(s) else np.nan
        fila["d_" + f] = fila[f] - ult if pd.notna(ult) else np.nan
    proy.append(fila)
proy = pd.DataFrame(proy)

actual = nota[nota["anio_nota"] == 2026][["entidad", "score"]].rename(columns={"score": "score_actual"})
proy = proy.merge(actual, on="entidad", how="inner")
proy["score_prev"] = proy["score_actual"]
proy["nota_actual"] = proy["score_actual"].round().clip(1, 11).astype(int).map(INV)

entrena = base
if len(entrena) >= 10 and len(proy):
    for nombre, constructor in MODELOS.items():
        m = constructor().fit(entrena[COLS], entrena["score"])
        pred = np.clip(m.predict(proy[COLS]), 1, 11)
        proy["nota_" + nombre] = pred.round().clip(1, 11).astype(int)
        proy["nota_" + nombre] = proy["nota_" + nombre].map(INV)

    cols_salida = ["entidad", "nota_actual"] + ["nota_" + n for n in MODELOS]
    out = proy[cols_salida].copy()
    out["entidad"] = out["entidad"].map(nombres)
    out.to_csv("proyeccion_4_modelos_2027.csv", index=False)
    print("\nProyeccion marzo 2027 segun cada modelo:")
    print(out.to_string(index=False))
else:
    print("\nNo hay datos suficientes para proyectar.")