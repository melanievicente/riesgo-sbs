"""
Modelo de proyeccion de la clasificacion de riesgo (bancos).

Entradas (en la misma carpeta):
  - dataset_riesgo_sbs_202601_limpio.csv  (indicadores por entidad/agencia/anio)
  - panel_letras_largo.csv                (notas por banco/agencia/semestre)

Salidas:
  - modelo_dataset.csv          : tabla usada para entrenar
  - proyeccion_marzo_2027.csv   : nota esperada y senal de cambio por banco
"""

import warnings

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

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
# ROE: unos informes lo traen como 'roe' y otros como 'roae'
ind["roe_u"] = ind["roe"].where(ind["roe"].notna(), ind["roae"])
banco_anio = ind.groupby(["entidad", "anio"])[FEATS].mean().reset_index()   # una fila por banco y anio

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
# Nota de marzo del anio Y  <->  indicadores de diciembre del anio Y-1
nota["anio_ind"] = nota["anio_nota"] - 1
df = nota.merge(banco_anio, left_on=["entidad", "anio_ind"], right_on=["entidad", "anio"], how="inner")
df = df.drop(columns=["anio"]).sort_values(["entidad", "anio_nota"])

prev = nota.rename(columns={"anio_nota": "a", "score": "score_prev"})[["entidad", "a", "score_prev"]]
prev["anio_nota"] = prev["a"] + 1
df = df.merge(prev[["entidad", "anio_nota", "score_prev"]], on=["entidad", "anio_nota"], how="left")
for f in FEATS:   # cambio del indicador respecto al anio anterior
    df["d_" + f] = df.groupby("entidad")[f].diff()

df.assign(entidad=df["entidad"].map(nombres)).to_csv("modelo_dataset.csv", index=False)
print(f"Filas banco-anio para modelar: {len(df)}  |  bancos: {df['entidad'].nunique()}")

# ---------------------------------------------------------------- 4) validacion en el tiempo
COLS_A = FEATS                                                 # solo indicadores
COLS_B = ["score_prev"] + FEATS + ["d_" + f for f in FEATS]    # nota previa + indicadores + cambios


def nuevo_modelo():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=3.0))


def evaluar(cols, anio_test):
    base = df.dropna(subset=["score_prev"])   # mismas filas para comparar modelos con justicia
    tr, te = base[base["anio_nota"] < anio_test], base[base["anio_nota"] == anio_test]
    if len(tr) < 10 or len(te) == 0:
        return None
    m = nuevo_modelo().fit(tr[cols], tr["score"])
    pred = np.clip(m.predict(te[cols]), 1, 11)
    return te, pred


filas = []
for anio_test in sorted(df["anio_nota"].unique()):
    te_base = df[(df["anio_nota"] == anio_test)].dropna(subset=["score_prev"])
    ra, rb = evaluar(COLS_A, anio_test), evaluar(COLS_B, anio_test)
    if ra is None or rb is None or te_base.empty:
        continue
    te_b, pb = rb
    filas.append({
        "anio_test": anio_test, "n": len(te_b),
        "MAE_persistencia": np.abs(te_b["score"] - te_b["score_prev"]).mean(),
        "MAE_solo_indicadores": np.abs(ra[0]["score"] - ra[1]).mean(),
        "MAE_nota_prev+indicadores": np.abs(te_b["score"] - pb).mean(),
    })

if filas:
    res = pd.DataFrame(filas).round(3)
    print("\nError medio absoluto en escalones de nota (menor = mejor):")
    print(res.to_string(index=False))
    print("Persistencia = 'la nota no cambia'. Si el modelo no la mejora, dilo asi en el informe.")
else:
    print("\nNo hay suficientes datos para validar en el tiempo.")

# ---------------------------------------------------------------- 5) proyeccion Marzo 2027
# Indicadores de Dic-2026: tendencia lineal de los ultimos 4 anios por banco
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

entrena = df.dropna(subset=["score_prev"])
if len(entrena) >= 10 and len(proy):
    m = nuevo_modelo().fit(entrena[COLS_B], entrena["score"])
    proy["score_esperado"] = np.clip(m.predict(proy[COLS_B]), 1, 11)
    proy["diferencia"] = proy["score_esperado"] - proy["score_actual"]
    proy["nota_actual"] = proy["score_actual"].round().clip(1, 11).astype(int).map(INV)
    proy["nota_esperada_2027"] = proy["score_esperado"].round().clip(1, 11).astype(int).map(INV)
    proy["senal"] = np.where(proy["diferencia"] >= 0.5, "riesgo de bajar nota",
                     np.where(proy["diferencia"] <= -0.5, "posible mejora", "estable"))
    out = proy[["entidad", "nota_actual", "nota_esperada_2027", "diferencia", "senal"]].round(2)
    out = out.sort_values("diferencia", ascending=False)
    out["entidad"] = out["entidad"].map(nombres)
    out.to_csv("proyeccion_marzo_2027.csv", index=False)
    print("\nProyeccion para marzo 2027 (diferencia > 0 = tendencia a peor nota):")
    print(out.to_string(index=False))
else:
    print("\nNo hay datos suficientes para proyectar.")