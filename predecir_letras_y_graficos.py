"""
Prediccion exacta de clasificacion de riesgo SBS en los 13 escalones de A+ hasta E.
- Predice la variacion de escalones con umbrales calibrados fuera de muestra dentro de cada
  ventana de entrenamiento (sin fuga de datos), evitando que el redondeo colapse a Se mantiene.
- Evalua 4 modelos: Regresion Ridge, Random Forest, LightGBM y MLP, frente a Persistencia.
- Genera verificacion real vs predicho, proyeccion 2027 coherente y 4 graficos en paleta verde.

Ejecutar: python predecir_letras_y_graficos.py
"""

import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, mean_absolute_error
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    from lightgbm import LGBMRegressor
except ImportError:
    LGBMRegressor = None
    from sklearn.ensemble import HistGradientBoostingRegressor

warnings.filterwarnings("ignore")
BASE = Path(__file__).parent
GRAF = BASE / "graficos"
GRAF.mkdir(exist_ok=True)

for viejo in ("01_comparacion_modelos_ABCD.png", "02_matriz_confusion_ABCD.png"):
    ruta_v = GRAF / viejo
    if ruta_v.exists():
        ruta_v.unlink()

IND_CSV = BASE / "indicadores_sbs_2012_2025.csv"
LET_CSV = BASE / "panel_letras_largo.csv"
MIN_TRAIN = 100

FEATS = [
    "capital_global", "mora_u", "cobertura_u", "roe_u", "roa_u",
    "liquidez_mn", "liquidez_me", "eficiencia",
]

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

INT_A_LETRA = {
    1: "A+", 2: "A", 3: "A-",
    4: "B+", 5: "B", 6: "B-",
    7: "C+", 8: "C", 9: "C-",
    10: "D+", 11: "D", 12: "D-",
    13: "E",
}
CLASES_DIR = ["Empeora", "Se mantiene", "Mejora"]


def clave(s):
    return s.astype(str).str.upper().str.replace(r"[^A-Z0-9]", "", regex=True)


def a_int(val):
    return int(np.clip(np.floor(float(val) + 0.5), 1, 13))


def direccion(actual, objetivo):
    """Menor numero equivale a mejor nota: A+ = 1, A = 2, C+ = 7, C = 8, C- = 9, E = 13."""
    if objetivo < actual:
        return "Mejora"
    if objetivo > actual:
        return "Empeora"
    return "Se mantiene"


def texto_variacion(actual, objetivo):
    diff = actual - objetivo
    if diff == 0:
        return "Sin cambio"
    if diff == 1:
        return "Sube 1 escalón"
    if diff > 1:
        return f"Sube {diff} escalones"
    if diff == -1:
        return "Baja 1 escalón"
    return f"Baja {abs(diff)} escalones"


# ============================================================ 1) DATOS Y VARIABLES SIN FUGA
ind = pd.read_csv(IND_CSV)
ind["entidad"] = clave(ind["entidad"]).replace(ALIAS)
ind["anio"] = pd.to_numeric(ind["anio"], errors="coerce")
ind = ind.dropna(subset=["anio"])
ind["anio"] = ind["anio"].astype(int)
ind = ind.groupby(["entidad", "anio"])[FEATS].mean().reset_index()
ANIO_IND_MAX = int(ind["anio"].max())

ia = None
for f in FEATS:
    w = ind.pivot(index="entidad", columns="anio", values=f)
    w = w.reindex(columns=list(range(int(ind["anio"].min()), ANIO_IND_MAX + 1)))
    tablas = {
        f: w,
        "d_" + f: w.diff(axis=1),
        "pend_" + f: (w - w.shift(2, axis=1)) / 2,
        "vol_" + f: w.T.rolling(3, min_periods=2).std().T,
    }
    for nombre, t in tablas.items():
        largo = t.reset_index().melt(id_vars="entidad", var_name="anio_ind", value_name=nombre)
        ia = largo if ia is None else ia.merge(largo, on=["entidad", "anio_ind"])
ia["anio_ind"] = ia["anio_ind"].astype(int)
COLS_IND = [c for c in ia.columns if c not in ("entidad", "anio_ind")]

let = pd.read_csv(LET_CSV, dtype={"periodo": str})
nombres = dict(zip(clave(let["entidad"]), let["entidad"].astype(str).str.strip()))
let["entidad"] = clave(let["entidad"])
tipo = let.drop_duplicates("entidad").set_index("entidad")["tipo_entidad"]
sem = (
    let.groupby(["entidad", "anio", "semestre"])["riesgo_ordinal"]
    .agg(score="median", disp="std", n_ag="size")
    .reset_index()
)
sem["disp"] = sem["disp"].fillna(0)
sem["t"] = sem["anio"] * 2 + sem["semestre"]

T_ACTUAL = int(sem["t"].max())
T_PROY = T_ACTUAL + 1

grid = pd.MultiIndex.from_product(
    [sorted(sem["entidad"].unique()), range(int(sem["t"].min()), T_PROY + 1)],
    names=["entidad", "t"],
)
g = (
    pd.DataFrame(index=grid)
    .reset_index()
    .merge(sem[["entidad", "t", "score", "disp", "n_ag"]], on=["entidad", "t"], how="left")
    .sort_values(["entidad", "t"])
    .reset_index(drop=True)
)
g["anio"] = (g["t"] - 1) // 2
g["semestre"] = g["t"] - 2 * g["anio"]
g["tipo_entidad"] = g["entidad"].map(tipo)

grp = g.groupby("entidad")
g["score_prev"] = grp["score"].shift(1)
g["score_prev2"] = grp["score"].shift(2)
g["score_prev4"] = grp["score"].shift(4)
g["tend_1"] = g["score_prev"] - g["score_prev2"]
g["tend_anual"] = g["score_prev"] - g["score_prev4"]
g["vol_score"] = grp["score"].transform(lambda s: s.shift(1).rolling(4, min_periods=2).std())
g["disp_prev"] = grp["disp"].shift(1)
g["nag_prev"] = grp["n_ag"].shift(1)
g["dscore"] = grp["score"].diff()
g["cambios_4"] = g.groupby("entidad")["dscore"].transform(
    lambda x: x.shift(1).fillna(0).ne(0).rolling(4, min_periods=1).sum()
)
g["sem2"] = (g["semestre"] == 2).astype(int)

g["anio_ind"] = np.minimum(g["anio"] - 1, ANIO_IND_MAX)
g = g.merge(ia, on=["entidad", "anio_ind"], how="left")
g["tiene_ind"] = g["capital_global"].notna().astype(int)

dummies = pd.get_dummies(g["tipo_entidad"], prefix="tipo", dtype=int)
g = pd.concat([g, dummies], axis=1)
COLS = (
    [
        "score_prev", "score_prev2", "tend_1", "tend_anual", "vol_score",
        "disp_prev", "nag_prev", "cambios_4", "sem2", "tiene_ind",
    ]
    + COLS_IND
    + list(dummies.columns)
)

datos = g[g["score"].notna() & g["score_prev"].notna()].copy()
datos["nota_int"] = datos["score"].map(a_int)
datos["nota_prev_int"] = datos["score_prev"].map(a_int)
datos["delta_int"] = datos["nota_int"] - datos["nota_prev_int"]
datos["dir_real"] = [direccion(p, r) for p, r in zip(datos["nota_prev_int"], datos["nota_int"])]
COLS = [c for c in COLS if datos[c].notna().any()]

print("=== DISTRIBUCION EXACTA DE LOS 13 ESCALONES SBS ===")
dist_13 = datos["nota_int"].map(INT_A_LETRA).value_counts().reindex(
    [INT_A_LETRA[i] for i in range(1, 14)], fill_value=0
)
print(dist_13.to_string(), "\n")


# ============================================================ 2) MODELOS ORDINALES CALIBRADOS
def pipe(modelo, escalar=True):
    pasos = [SimpleImputer(strategy="median")]
    if escalar:
        pasos.append(StandardScaler())
    return make_pipeline(*pasos, modelo)


MODELOS = {
    "Regresion_Ridge": lambda: pipe(Ridge(alpha=20.0)),
    "Random_Forest": lambda: pipe(
        RandomForestRegressor(
            n_estimators=200, max_depth=6, min_samples_leaf=4, random_state=0, n_jobs=-1
        ),
        escalar=False,
    ),
    "MLP": lambda: pipe(
        MLPRegressor(hidden_layer_sizes=(32, 16), alpha=0.25, max_iter=1500, random_state=0)
    ),
}
if LGBMRegressor is not None:
    MODELOS["LightGBM"] = lambda: pipe(
        LGBMRegressor(
            n_estimators=150, learning_rate=0.04, num_leaves=7, min_child_samples=10,
            random_state=0, verbose=-1,
        ),
        escalar=False,
    )
else:
    MODELOS["GradientBoosting"] = lambda: pipe(
        HistGradientBoostingRegressor(
            max_iter=150, learning_rate=0.04, max_depth=4, min_samples_leaf=10, random_state=0
        ),
        escalar=False,
    )


def predecir_escalones_calibrados(nombre, tr, te):
    """Calibra los umbrales de subida y bajada usando predicciones fuera de muestra (5-fold CV)
    calculadas exclusivamente dentro del conjunto de entrenamiento."""
    cv = KFold(n_splits=5, shuffle=True, random_state=0)
    pred_oof = cross_val_predict(MODELOS[nombre](), tr[COLS], tr["delta_int"], cv=cv)

    m = MODELOS[nombre]().fit(tr[COLS], tr["delta_int"])
    pred_te = m.predict(te[COLS])

    tasa_empeora = float((tr["delta_int"] > 0).mean())
    tasa_mejora = float((tr["delta_int"] < 0).mean())

    corte_empeora = max(float(np.quantile(pred_oof, 1.0 - tasa_empeora)), 0.05)
    corte_mejora = min(float(np.quantile(pred_oof, tasa_mejora)), -0.05)

    pasos = np.zeros(len(te), dtype=int)
    pasos[pred_te >= corte_empeora] = 1
    pasos[pred_te >= max(corte_empeora * 2.2, 0.65)] = 2
    pasos[pred_te <= corte_mejora] = -1
    pasos[pred_te <= min(corte_mejora * 2.2, -0.65)] = -2

    nota_prev = te["nota_prev_int"].to_numpy()
    nota_pred = np.clip(nota_prev + pasos, 1, 13)
    return nota_pred, pred_te


# ============================================================ 3) VALIDACION EXPANDING WINDOW
registros = []
for anio_test in sorted(datos["anio"].unique()):
    tr = datos[datos["anio"] < anio_test]
    te = datos[datos["anio"] == anio_test]
    if len(tr) < MIN_TRAIN or te.empty:
        continue

    base = pd.DataFrame({
        "anio_test": anio_test,
        "entidad": te["entidad"].values,
        "tipo_entidad": te["tipo_entidad"].values,
        "nota_prev": te["nota_prev_int"].values,
        "y_real": te["nota_int"].values,
        "dir_real": te["dir_real"].values,
    })

    registros.append(base.assign(modelo="Persistencia", y_pred=te["nota_prev_int"].values))

    for nombre in MODELOS:
        pred_int, _ = predecir_escalones_calibrados(nombre, tr, te)
        registros.append(base.assign(modelo=nombre, y_pred=pred_int))

pred_df = pd.concat(registros, ignore_index=True)
pred_df["dir_pred"] = [direccion(p, r) for p, r in zip(pred_df["nota_prev"], pred_df["y_pred"])]

res_filas = []
for modelo, d in pred_df.groupby("modelo"):
    err = (d["y_real"] - d["y_pred"]).abs()
    res_filas.append({
        "modelo": modelo,
        "acierto_exacto": accuracy_score(d["y_real"], d["y_pred"]),
        "acierto_1_escalon": (err <= 1).mean(),
        "mae_escalones": mean_absolute_error(d["y_real"], d["y_pred"]),
        "macro_F1_13": f1_score(d["y_real"], d["y_pred"], average="macro", zero_division=0),
        "macro_F1_direccion": f1_score(
            d["dir_real"], d["dir_pred"], labels=CLASES_DIR, average="macro", zero_division=0
        ),
    })

res_13 = pd.DataFrame(res_filas).sort_values("macro_F1_direccion", ascending=False).round(3)
res_13.to_csv(BASE / "resultados_13_escalones.csv", index=False)

print("=== EVALUACION EN LOS 13 ESCALONES EXACTOS A+ A E - EXPANDING WINDOW ===")
print(res_13.to_string(index=False), "\n")

mejor_modelo = res_13[res_13["modelo"] != "Persistencia"].iloc[0]["modelo"]

# ============================================================ 4) VERIFICACION ACTUAL REAL VS PREDICHO
tr_act = datos[datos["t"] < T_ACTUAL].copy()
te_act = datos[datos["t"] == T_ACTUAL].copy()

anio_act = (T_ACTUAL - 1) // 2
sem_act = T_ACTUAL - 2 * anio_act
etiqueta_act = f"{anio_act}-{'Mar' if sem_act == 1 else 'Sep'}"

pred_act_int, _ = predecir_escalones_calibrados(mejor_modelo, tr_act, te_act)

verif = pd.DataFrame({
    "entidad": te_act["entidad"].map(nombres).values,
    "tipo_entidad": te_act["tipo_entidad"].values,
    "nota_anterior": te_act["nota_prev_int"].map(INT_A_LETRA).values,
    "nota_real": te_act["nota_int"].map(INT_A_LETRA).values,
    "nota_predicha": [INT_A_LETRA[v] for v in pred_act_int],
    "nota_real_int": te_act["nota_int"].values,
    "nota_pred_int": pred_act_int,
    "movimiento_real": te_act["dir_real"].values,
    "movimiento_predicho": [direccion(p, r) for p, r in zip(te_act["nota_prev_int"], pred_act_int)],
    "error_escalones": np.abs(pred_act_int - te_act["nota_int"].values),
}).sort_values(["nota_real_int", "entidad"])

verif.to_csv(BASE / "verificacion_actual_letras.csv", index=False)

acierto_exacto_act = (verif["error_escalones"] == 0).mean()
acierto_1esc_act = (verif["error_escalones"] <= 1).mean()

print(f"=== VERIFICACION CONTRA LA SBS ACTUAL {etiqueta_act} | Modelo: {mejor_modelo} ===")
print(f"  Acierto exacto en los 13 escalones: {acierto_exacto_act:.1%}")
print(f"  Acierto dentro de un escalon:       {acierto_1esc_act:.1%}\n")
print(
    verif[[
        "entidad", "tipo_entidad", "nota_anterior", "nota_real",
        "nota_predicha", "movimiento_real", "movimiento_predicho", "error_escalones",
    ]].to_string(index=False)
)


# ============================================================ 5) PROYECCION PROXIMO SEMESTRE 2027
def probabilidades_calibradas(tr, te):
    m_lr = pipe(LogisticRegression(C=0.4, max_iter=2000, random_state=0), escalar=True)
    m_rf = pipe(
        RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=4, random_state=0, n_jobs=-1),
        escalar=False,
    )
    m_lr.fit(tr[COLS], tr["dir_real"])
    m_rf.fit(tr[COLS], tr["dir_real"])

    P_total = np.zeros((len(te), len(CLASES_DIR)))
    for mod in (m_lr, m_rf):
        proba = mod.predict_proba(te[COLS])
        P_mod = np.zeros((len(te), len(CLASES_DIR)))
        for j, c in enumerate(mod.classes_):
            if c in CLASES_DIR:
                P_mod[:, CLASES_DIR.index(c)] = proba[:, j]
        P_total += 0.5 * P_mod
    return P_total


proy = g[(g["t"] == T_PROY) & g["score_prev"].notna()].copy()
if len(proy):
    proy["nota_prev_int"] = proy["score_prev"].map(a_int)
    nota_act_int = proy["nota_prev_int"].to_numpy()
    nota_proy_int, _ = predecir_escalones_calibrados(mejor_modelo, datos, proy)

    P_dir = probabilidades_calibradas(datos, proy)
    tendencias = [direccion(a, p) for a, p in zip(nota_act_int, nota_proy_int)]

    out_p = pd.DataFrame({
        "entidad": proy["entidad"].map(nombres).values,
        "tipo_entidad": proy["tipo_entidad"].values,
        "nota_actual_int": nota_act_int,
        "nota_actual": [INT_A_LETRA[v] for v in nota_act_int],
        "nota_proyectada_int": nota_proy_int,
        "nota_proyectada": [INT_A_LETRA[v] for v in nota_proy_int],
        "tendencia_2027": tendencias,
        "variacion_escalones": [texto_variacion(a, p) for a, p in zip(nota_act_int, nota_proy_int)],
        "prob_empeora": (P_dir[:, 0] * 100).round(1),
        "prob_igual": (P_dir[:, 1] * 100).round(1),
        "prob_mejora": (P_dir[:, 2] * 100).round(1),
    }).sort_values(["nota_proyectada_int", "entidad"])
    out_p.to_csv(BASE / "proyeccion_letras_2027.csv", index=False)

    print("\n=== PROYECCION 2027 CON CAMBIOS DETECTADOS ===")
    cambios = out_p[out_p["tendencia_2027"] != "Se mantiene"]
    if cambios.empty:
        print("Ninguna entidad cambia de escalon bajo el corte exacto.")
    else:
        print(
            cambios[[
                "entidad", "tipo_entidad", "nota_actual", "nota_proyectada",
                "tendencia_2027", "variacion_escalones", "prob_empeora", "prob_mejora",
            ]].to_string(index=False)
        )


# ============================================================ 6) GRAFICOS EN PALETA VERDE
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#4F6B5D", "axes.linewidth": 0.8})


def limpiar_ejes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


fig, ax = plt.subplots(figsize=(9.0, 4.8))
x = np.arange(len(res_13))
w = 0.26
ax.bar(x - w, res_13["acierto_exacto"], width=w, label="Acierto exacto 13 escalones", color="#143628")
ax.bar(x, res_13["acierto_1_escalon"], width=w, label="Acierto dentro de un escalon", color="#2E7D5B")
ax.bar(x + w, res_13["macro_F1_direccion"], width=w, label="Macro-F1 direccion cambio", color="#7BB697")
for idx, row in enumerate(res_13.itertuples()):
    ax.text(idx - w, row.acierto_exacto + 0.015, f"{row.acierto_exacto:.2f}", ha="center", fontsize=8)
    ax.text(idx, row.acierto_1_escalon + 0.015, f"{row.acierto_1_escalon:.2f}", ha="center", fontsize=8)
    ax.text(idx + w, row.macro_F1_direccion + 0.015, f"{row.macro_F1_direccion:.2f}", ha="center", fontsize=8)
ax.set_xticks(x)
ax.set_xticklabels(res_13["modelo"])
ax.set_ylim(0, 1.12)
ax.set_ylabel("Puntaje")
ax.set_title("Comparacion de Modelos en los 13 Escalones Exactos de A+ a E", color="#143628", fontweight="bold")
ax.legend(frameon=False, loc="upper right")
ax.grid(axis="y", linestyle="--", alpha=0.35, color="#B7CEBF")
limpiar_ejes(ax)
fig.tight_layout()
fig.savefig(GRAF / "01_comparacion_modelos_13_escalones.png", dpi=180)
plt.close(fig)

d_best = pred_df[pred_df["modelo"] == mejor_modelo]
escalones_obs = sorted(set(d_best["y_real"]).union(set(d_best["y_pred"])))
etiquetas_obs = [INT_A_LETRA[k] for k in escalones_obs]
cm = confusion_matrix(d_best["y_real"], d_best["y_pred"], labels=escalones_obs)

fig, ax = plt.subplots(figsize=(7.8, 6.6))
im = ax.imshow(cm, cmap="Greens")
ax.set_xticks(range(len(etiquetas_obs)))
ax.set_yticks(range(len(etiquetas_obs)))
ax.set_xticklabels(etiquetas_obs)
ax.set_yticklabels(etiquetas_obs)
ax.set_xlabel("Escalon Predicho por IA")
ax.set_ylabel("Escalon Real SBS")
ax.set_title(f"Matriz de Confusion por Escalon Exacto - {mejor_modelo}", color="#143628", fontweight="bold")
for i in range(len(etiquetas_obs)):
    for j in range(len(etiquetas_obs)):
        if cm[i, j] > 0:
            color = "white" if cm[i, j] > cm.max() / 2 else "#143628"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=8.5, fontweight="bold")
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
fig.tight_layout()
fig.savefig(GRAF / "02_matriz_confusion_13_escalones.png", dpi=180)
plt.close(fig)

fig_h = max(7.5, len(verif) * 0.28)
fig, ax = plt.subplots(figsize=(10.5, fig_h))
y_pos = np.arange(len(verif))
for i, row in enumerate(verif.itertuples()):
    ax.plot([row.nota_real_int, row.nota_pred_int], [i, i], color="#9BB5A6", lw=1.3, zorder=1)
ax.scatter(verif["nota_real_int"], y_pos, color="#1F513D", s=58, label="Nota Real SBS", zorder=3)
ax.scatter(verif["nota_pred_int"], y_pos, color="#C85A32", marker="x", s=68, lw=2,
           label="Nota Predicha IA", zorder=4)
ax.set_yticks(y_pos)
ax.set_yticklabels(verif["entidad"], fontsize=8.5)
ax.set_xticks(range(1, 14))
ax.set_xticklabels([INT_A_LETRA[k] for k in range(1, 14)])
ax.set_xlim(0.5, 13.5)
ax.invert_yaxis()
ax.set_xlabel("Clasificacion de Riesgo SBS desde A+ hasta E")
ax.set_title(
    f"Verificacion Real vs Predicho {etiqueta_act} | Exacto: {acierto_exacto_act:.1%} | Margen 1 escalon: {acierto_1esc_act:.1%}",
    color="#143628",
    fontweight="bold",
)
ax.legend(loc="lower right", frameon=True)
ax.grid(axis="x", linestyle="--", alpha=0.35, color="#B7CEBF")
limpiar_ejes(ax)
fig.tight_layout()
fig.savefig(GRAF / "03_real_vs_predicho_actual.png", dpi=180)
plt.close(fig)

rf_full = pipe(
    RandomForestRegressor(n_estimators=300, max_depth=6, min_samples_leaf=4, random_state=0, n_jobs=-1),
    escalar=False,
)
rf_full.fit(datos[COLS], datos["delta_int"])
imp = pd.Series(rf_full.steps[-1][1].feature_importances_, index=COLS).nlargest(12).sort_values()

fig, ax = plt.subplots(figsize=(8.8, 5.2))
ax.barh(imp.index, imp.values, color="#2E7D5B")
ax.set_xlabel("Importancia relativa")
ax.set_title("Top 12 Variables para Detectar Cambios de Escalon", color="#143628", fontweight="bold")
ax.grid(axis="x", linestyle="--", alpha=0.35, color="#B7CEBF")
limpiar_ejes(ax)
fig.tight_layout()
fig.savefig(GRAF / "04_importancia_variables.png", dpi=180)
plt.close(fig)

print(f"\nGraficos actualizados en: {GRAF.resolve()}")