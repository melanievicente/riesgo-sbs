"""
Prediccion del CAMBIO de clasificacion de riesgo (mejora / igual / empeora) - SBS Peru.
VERSION SEMESTRAL (v3.1): integra indicadores financieros oficiales de la SBS (2012-2025)
con homologacion de nombres para Bancos, Financieras, Cajas Municipales y Cajas Rurales.

Modelos: Logistica (lineal), Random Forest, Boosting (LightGBM o scikit-learn) y MLP (red neuronal
con balanceo en entrenamiento), mas la linea base "la nota no cambia".
Validacion: expanding window por anio.

Entradas (misma carpeta): indicadores_sbs_2012_2025.csv, panel_letras_largo.csv
Salidas: resultados_modelos.csv, matrices_confusion.csv, proyeccion_cambio_2027.csv

Ejecutar:  python modelos_clasificacion.py
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    from lightgbm import LGBMClassifier
except ImportError:  # sin lightgbm se usa el boosting de scikit-learn (mismo enfoque)
    LGBMClassifier = None
    from sklearn.ensemble import HistGradientBoostingClassifier

warnings.filterwarnings("ignore")
BASE = Path(__file__).parent
IND_CSV = BASE / "indicadores_sbs_2012_2025.csv"
LET_CSV = BASE / "panel_letras_largo.csv"

OBJETIVO = "tres"          # "tres" = mejora/igual/empeora  |  "binario" = cambia/igual
MIN_TRAIN = 100            # filas minimas para entrenar un fold
FEATS = ["capital_global", "mora_u", "cobertura_u", "roe_u", "roa_u",
         "liquidez_mn", "liquidez_me", "eficiencia"]

ALIAS = {
    "AMRIKAFINANCIERA": "AMERIKAFINANCEL",
    "BINTERAMERICANODEFINANZAS": "BANBIF",
    "BBCIPER": "BANCOBCI",
    "BDECRDITODELPERCONSUCURSALESENELEXTERIOR": "BANCODECREDITO",
    "FINANCIERAEFECTIVA": "BANCOEFECTIVA",
    "BFALABELLAPER": "BANCOFALABELLA",
    "BGNB": "BANCOGNB",
    "HSBCBANKPER": "BANCOGNB",
    "BPICHINCHA": "BANCOPICHINCHA",
    "BFINANCIERO": "BANCOPICHINCHA",
    "BRIPLEY": "BANCORIPLEY",
    "BANKOFCHINA": "BANKOFCHINAPERU",
    "BCHINAPER": "BANKOFCHINAPERU",
    "BBBVAPER": "BBVA",
    "BCONTINENTAL": "BBVA",
    "SANTANDERCONSUMERBANK": "BNSANTANDERCONS",
    "CRACLIBERTADORESAYACUCHO": "CAJALOSLIBERTADORE",
    "CITIBANK": "CITIBANKDELPERU",
    "CRACRAZ": "CRACRAZENLIQUIDA",
    "CRACSIPN": "CRACSIPANLIQUID",
    "CRACSEORDELUREN": "CRSRLURENEL",
    "DEUTSCHEBANKPER": "DEUTSCHEBANKPERU",
    "FINANCIERACREDINKA": "FINANCCREDINKA",
    "FINANCIERATFCSA": "FINANCIERATFCEL",
    "FINANCIERAPROEMPRESA": "FINANCPROEMPRESA",
    "BICBC": "ICBCPERUBANKSA",
    "BSANTANDERPER": "SANTANDERPERU",
    "SCOTIABANKPER": "SCOTIABANKPERU",
    "SCOTIABANKPERCONSUCURSALESENELEXTERIOR": "SCOTIABANKPERU",
    "INTERBANKCONSUCURSALESENELEXTERIOR": "INTERBANK",
    "BAZTECAPER": "ALFINBANCO",
    "BDECOMERCIO": "BANCOM",
    "COMPARTAMOSFINANCIERA": "COMPARTAMOSBANCO",
}


def clave(s):
    """Normaliza nombres: 'BN. SANTANDER CONS.' == 'BN SANTANDER CONS'"""
    return s.astype(str).str.upper().str.replace(r"[^A-Z0-9]", "", regex=True)


# ============================================================ 1) INDICADORES ANUALES (Dic)
ind = pd.read_csv(IND_CSV)
ind["entidad"] = clave(ind["entidad"]).replace(ALIAS)
ind["anio"] = pd.to_numeric(ind["anio"], errors="coerce")
ind = ind.dropna(subset=["anio"])
ind["anio"] = ind["anio"].astype(int)
ind = ind.groupby(["entidad", "anio"])[FEATS].mean().reset_index()
ANIO_IND_MAX = int(ind["anio"].max())

# nivel, cambio anual, tendencia a 2 anios y volatilidad a 3 anios (anios consecutivos)
ia = None
for f in FEATS:
    w = ind.pivot(index="entidad", columns="anio", values=f)
    w = w.reindex(columns=list(range(int(ind["anio"].min()), ANIO_IND_MAX + 1)))
    tablas = {f: w, "d_" + f: w.diff(axis=1), "pend_" + f: (w - w.shift(2, axis=1)) / 2,
              "vol_" + f: w.T.rolling(3, min_periods=2).std().T}
    for nombre, t in tablas.items():
        largo = t.reset_index().melt(id_vars="entidad", var_name="anio_ind", value_name=nombre)
        ia = largo if ia is None else ia.merge(largo, on=["entidad", "anio_ind"])
ia["anio_ind"] = ia["anio_ind"].astype(int)
COLS_IND = [c for c in ia.columns if c not in ("entidad", "anio_ind")]

# ============================================================ 2) NOTAS POR SEMESTRE
let = pd.read_csv(LET_CSV, dtype={"periodo": str})
if "tipo_entidad" not in let.columns:
    let["tipo_entidad"] = "Banco"
nombres = dict(zip(clave(let["entidad"]), let["entidad"].astype(str).str.strip()))
let["entidad"] = clave(let["entidad"])
tipo = let.drop_duplicates("entidad").set_index("entidad")["tipo_entidad"]
sem = (let.groupby(["entidad", "anio", "semestre"])["riesgo_ordinal"]
          .agg(score="median", disp="std", n_ag="size").reset_index())
sem["disp"] = sem["disp"].fillna(0)          # una sola clasificadora -> sin dispersion
sem["t"] = sem["anio"] * 2 + sem["semestre"]  # indice semestral

T_PROY = int(sem["t"].max()) + 1             # semestre a proyectar (marzo 2027 si el ultimo es sep-2026)
grid = pd.MultiIndex.from_product(
    [sorted(sem["entidad"].unique()), range(int(sem["t"].min()), T_PROY + 1)],
    names=["entidad", "t"])
g = (pd.DataFrame(index=grid).reset_index()
       .merge(sem[["entidad", "t", "score", "disp", "n_ag"]], on=["entidad", "t"], how="left")
       .sort_values(["entidad", "t"]).reset_index(drop=True))
g["anio"] = (g["t"] - 1) // 2
g["semestre"] = g["t"] - 2 * g["anio"]
g["tipo_entidad"] = g["entidad"].map(tipo)

# ============================================================ 3) VARIABLES (solo informacion hasta t-1)
grp = g.groupby("entidad")
g["score_prev"] = grp["score"].shift(1)
g["score_prev2"] = grp["score"].shift(2)
g["score_prev4"] = grp["score"].shift(4)
g["tend_1"] = g["score_prev"] - g["score_prev2"]              # ultimo cambio de nota
g["tend_anual"] = g["score_prev"] - g["score_prev4"]          # cambio en el ultimo anio
g["vol_score"] = grp["score"].transform(lambda s: s.shift(1).rolling(4, min_periods=2).std())
g["disp_prev"] = grp["disp"].shift(1)                         # desacuerdo entre clasificadoras
g["nag_prev"] = grp["n_ag"].shift(1)
g["dscore"] = grp["score"].diff()
g["cambios_4"] = g.groupby("entidad")["dscore"].transform(
    lambda x: x.shift(1).fillna(0).ne(0).rolling(4, min_periods=1).sum())
g["sem2"] = (g["semestre"] == 2).astype(int)

# indicadores de Dic (anio-1); para proyectar se arrastra el ultimo Dic disponible (supuesto)
g["anio_ind"] = np.minimum(g["anio"] - 1, ANIO_IND_MAX)
g = g.merge(ia, on=["entidad", "anio_ind"], how="left")
g["tiene_ind"] = g["capital_global"].notna().astype(int)

dummies = pd.get_dummies(g["tipo_entidad"], prefix="tipo", dtype=int)
g = pd.concat([g, dummies], axis=1)
COLS = (["score_prev", "score_prev2", "tend_1", "tend_anual", "vol_score", "disp_prev", "nag_prev",
         "cambios_4", "sem2", "tiene_ind"] + COLS_IND + list(dummies.columns))

# ============================================================ 4) OBJETIVO
delta = g["score"] - g["score_prev"]            # menor score = mejor nota (A+ = 1)
if OBJETIVO == "tres":
    g["y"] = np.select([delta < 0, delta > 0], ["mejora", "empeora"], default="igual")
else:
    g["y"] = np.where(delta != 0, "cambia", "igual")
g.loc[delta.isna(), "y"] = None
CLASES = sorted(g["y"].dropna().unique())
datos = g[g["y"].notna()].copy()

print(f"Filas: {len(datos)} | entidades: {datos['entidad'].nunique()} | objetivo: {OBJETIVO}")
print(f"Cruce con indicadores SBS: {datos['tiene_ind'].mean():.1%} de las filas tienen datos reales.")
sin_match = sorted(set(datos.loc[datos["tiene_ind"] == 0, "entidad"]) - set(ind["entidad"]))
print(f"Entidades sin match de nombre ({len(sin_match)}):", sin_match, "\n")
print(datos["y"].value_counts().to_string())
print(datos.groupby("tipo_entidad")["y"].value_counts().unstack(fill_value=0).to_string(), "\n")


# ============================================================ 5) MODELOS
def pipe(modelo, escalar=True):
    pasos = [SimpleImputer(strategy="median")]
    if escalar:
        pasos.append(StandardScaler())
    return make_pipeline(*pasos, modelo)


MODELOS = {
    "Logistica": lambda: pipe(LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000)),
    "Random_Forest": lambda: pipe(RandomForestClassifier(
        n_estimators=300, max_depth=5, min_samples_leaf=3, class_weight="balanced_subsample",
        random_state=0, n_jobs=-1), escalar=False),
    "MLP": lambda: pipe(MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-2, max_iter=2000,
                                      random_state=0)),
}
if LGBMClassifier is not None:
    MODELOS["LightGBM"] = lambda: pipe(LGBMClassifier(
        n_estimators=150, learning_rate=0.05, num_leaves=6, min_child_samples=8,
        class_weight="balanced", random_state=0, verbose=-1), escalar=False)
else:
    print("AVISO: sin lightgbm; se usa HistGradientBoosting de scikit-learn como modelo de boosting.")
    MODELOS["GradientBoosting"] = lambda: pipe(HistGradientBoostingClassifier(
        max_iter=150, learning_rate=0.05, max_depth=4, min_samples_leaf=8,
        class_weight="balanced", random_state=0), escalar=False)


def ajustar_predecir(nombre, tr, te):
    """Entrena y devuelve (prediccion, matriz de probabilidades alineada a CLASES)."""
    if tr["y"].nunique() < 2:                               # fold con una sola clase
        c = tr["y"].iloc[0]
        P = np.zeros((len(te), len(CLASES)))
        P[:, CLASES.index(c)] = 1
        return np.array([c] * len(te)), P

    tr_fit = tr
    if nombre == "MLP":
        # Balancea clases solo en entrenamiento para que el MLP no colapse a 'igual'
        max_n = tr["y"].value_counts().max()
        tr_fit = pd.concat(
            [g_c.sample(max_n, replace=True, random_state=0) for _, g_c in tr.groupby("y")],
            ignore_index=True
        )

    m = MODELOS[nombre]().fit(tr_fit[COLS], tr_fit["y"])
    proba = m.predict_proba(te[COLS])
    P = np.zeros((len(te), len(CLASES)))
    for j, c in enumerate(m.classes_):
        P[:, CLASES.index(c)] = proba[:, j]
    return np.array(CLASES)[P.argmax(axis=1)], P


# ============================================================ 6) VALIDACION EXPANDING WINDOW
registros = []
for anio_test in sorted(datos["anio"].unique()):
    tr = datos[datos["anio"] < anio_test]
    te = datos[datos["anio"] == anio_test]
    if len(tr) < MIN_TRAIN or te.empty:
        continue
    base = pd.DataFrame({"anio_test": anio_test, "entidad": te["entidad"].values,
                         "tipo_entidad": te["tipo_entidad"].values, "y": te["y"].values})
    p0 = base.assign(modelo="Persistencia", pred="igual")      # linea base: nada cambia
    for c in CLASES:
        p0["p_" + c] = 1.0 if c == "igual" else 0.0
    registros.append(p0)
    for nombre in MODELOS:
        pred, P = ajustar_predecir(nombre, tr, te)
        r = base.assign(modelo=nombre, pred=pred)
        for j, c in enumerate(CLASES):
            r["p_" + c] = P[:, j]
        registros.append(r)
pred_df = pd.concat(registros, ignore_index=True)


def auc_ovr(y, P):
    """ROC-AUC uno-contra-resto, promedio de las clases que tienen positivos y negativos."""
    aucs = []
    for j, c in enumerate(CLASES):
        pos = (y == c).astype(int)
        if 0 < pos.sum() < len(pos):
            aucs.append(roc_auc_score(pos, P[:, j]))
    return float(np.mean(aucs)) if aucs else np.nan


def metricas(d):
    P = d[["p_" + c for c in CLASES]].to_numpy()
    return {"n": len(d),
            "macro_F1": f1_score(d["y"], d["pred"], average="macro", zero_division=0),
            "balanced_acc": balanced_accuracy_score(d["y"], d["pred"]),
            "ROC_AUC": auc_ovr(d["y"].to_numpy(), P)}


# ============================================================ 7) RESULTADOS
filas, mats = [], []
for modelo, d in pred_df.groupby("modelo"):
    filas.append({"modelo": modelo, "grupo": "TOTAL", **metricas(d)})
    for t, dt in d.groupby("tipo_entidad"):
        filas.append({"modelo": modelo, "grupo": t, **metricas(dt)})
    for a, da in d.groupby("anio_test"):
        filas.append({"modelo": modelo, "grupo": f"anio {a}", **metricas(da)})
    cm = pd.DataFrame(confusion_matrix(d["y"], d["pred"], labels=CLASES),
                      index=[f"real_{c}" for c in CLASES], columns=[f"pred_{c}" for c in CLASES])
    cm.insert(0, "modelo", modelo)
    mats.append(cm.reset_index().rename(columns={"index": "clase"}))

res = pd.DataFrame(filas).round(3)
res.to_csv(BASE / "resultados_modelos.csv", index=False)
pd.concat(mats).to_csv(BASE / "matrices_confusion.csv", index=False)

print("=== TOTAL (todos los anios de prueba juntos) ===")
print(res[res["grupo"] == "TOTAL"].drop(columns="grupo").sort_values("macro_F1", ascending=False)
      .to_string(index=False))
print("\n=== Macro-F1 por tipo de entidad ===")
por_tipo = res[~res["grupo"].isin(["TOTAL"]) & ~res["grupo"].str.startswith("anio")]
print(por_tipo.pivot(index="modelo", columns="grupo", values="macro_F1").to_string())
print("\n=== Matrices de confusion ===")
for m in mats:
    print(m.to_string(index=False), "\n")
print("Persistencia = predecir siempre 'igual'. Es la referencia a superar.")

# ============================================================ 8) PROYECCION (indice relativo de cambio)
proy = g[(g["t"] == T_PROY) & g["score_prev"].notna()].copy()
if len(datos) >= MIN_TRAIN and len(proy):
    salida = proy[["entidad", "tipo_entidad"]].assign(entidad=lambda x: x["entidad"].map(nombres))
    for nombre in MODELOS:
        _, P = ajustar_predecir(nombre, datos, proy)
        salida["P_cambio_" + nombre] = (1 - P[:, CLASES.index("igual")]).round(3)
    salida["P_cambio_promedio"] = salida.filter(like="P_cambio_").mean(axis=1).round(3)
    salida = salida.sort_values("P_cambio_promedio", ascending=False)
    salida.to_csv(BASE / "proyeccion_cambio_2027.csv", index=False)
    print(f"\nIndice relativo de cambio de nota (proximo semestre, t={T_PROY}); top 15:")
    print(salida.head(15).to_string(index=False))
    print("(Con class_weight='balanced' las probabilidades NO estan calibradas: usalas solo para "
          "ordenar entidades, no como probabilidad real.)")