from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Riesgo Financiero SBS - Perú",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        --verde-oscuro: #143628;
        --verde-bosque: #1F513D;
        --verde-medio: #2E7D5B;
        --verde-suave: #E9F3EE;
        --fondo: #F6FAF7;
        --borde: #D3E4DA;
        --texto: #1C2B24;
    }
    .stApp {
        background-color: var(--fondo);
        color: var(--texto);
    }
    section[data-testid="stSidebar"] {
        background-color: #143628;
    }
    section[data-testid="stSidebar"] * {
        color: #F1F8F4 !important;
    }
    section[data-testid="stSidebar"] div[data-baseweb="select"] > div {
        background-color: #1F513D !important;
        border-color: #3A7D60 !important;
    }
    section[data-testid="stSidebar"] input {
        color: #FFFFFF !important;
    }
    .hero-box {
        background: linear-gradient(135deg, #143628 0%, #235E45 100%);
        color: #FFFFFF;
        padding: 1.6rem 2rem;
        border-radius: 12px;
        margin-bottom: 1.2rem;
        box-shadow: 0 4px 14px rgba(20, 54, 40, 0.14);
    }
    .hero-box h1 {
        margin: 0 0 0.35rem 0;
        font-size: 1.75rem;
        font-weight: 700;
        color: #FFFFFF;
    }
    .hero-box p {
        margin: 0;
        font-size: 0.96rem;
        color: #DCEEE4;
    }
    .kpi-card {
        background-color: #FFFFFF;
        border: 1px solid var(--borde);
        border-left: 5px solid var(--verde-medio);
        border-radius: 10px;
        padding: 1rem 1.2rem;
        box-shadow: 0 2px 6px rgba(20, 54, 40, 0.05);
    }
    .kpi-label {
        font-size: 0.82rem;
        color: #4A6357;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.65rem;
        font-weight: 700;
        color: var(--verde-oscuro);
    }
    .kpi-sub {
        font-size: 0.82rem;
        color: #5C7468;
        margin-top: 0.2rem;
    }
    .alerta-extinta {
        background-color: #FDF2F2;
        border: 1px solid #EBC4C4;
        border-left: 5px solid #A63A3A;
        border-radius: 10px;
        padding: 1rem 1.25rem;
        color: #5C1E1E;
        margin-bottom: 1rem;
    }
    .alerta-nombre {
        background-color: #EDF6F1;
        border: 1px solid #C2DFCE;
        border-left: 5px solid #2E7D5B;
        border-radius: 10px;
        padding: 1rem 1.25rem;
        color: #1A4332;
        margin-bottom: 1rem;
    }
    .alerta-activa {
        background-color: #FFFFFF;
        border: 1px solid var(--borde);
        border-left: 5px solid #1F513D;
        border-radius: 10px;
        padding: 1rem 1.25rem;
        color: var(--texto);
        margin-bottom: 1rem;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
        border-bottom: 2px solid var(--borde);
    }
    .stTabs [data-baseweb="tab"] {
        background-color: #E9F3EE;
        color: #143628;
        border-radius: 8px 8px 0 0;
        padding: 0.55rem 1.1rem;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        background-color: #1F513D !important;
        color: #FFFFFF !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

BASE = Path(__file__).parent
INT_A_LETRA = {
    1: "A+", 2: "A", 3: "A-",
    4: "B+", 5: "B", 6: "B-",
    7: "C+", 8: "C", 9: "C-",
    10: "D+", 11: "D", 12: "D-",
    13: "E",
}
LETRA_A_INT = {v: k for k, v in INT_A_LETRA.items()}

ALIAS_SBS = {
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

CAMBIOS_NOMBRE = {
    "BBVA": {
        "anterior": "Banco Continental",
        "actual": "BBVA Perú",
        "detalle": "Cambio de denominación comercial a BBVA en 2019",
    },
    "BANCOPICHINCHA": {
        "anterior": "Banco Financiero",
        "actual": "Banco Pichincha",
        "detalle": "Cambio de razón social desde 2018",
    },
    "BANCOGNB": {
        "anterior": "HSBC Bank Perú",
        "actual": "Banco GNB",
        "detalle": "Adquisición y cambio de marca en 2013",
    },
    "ALFINBANCO": {
        "anterior": "Banco Azteca del Perú",
        "actual": "Alfin Banco",
        "detalle": "Cambio de denominación tras venta de operaciones en 2021",
    },
    "BANCOM": {
        "anterior": "Banco de Comercio",
        "actual": "Bancom",
        "detalle": "Renovación de marca comercial en 2023",
    },
    "COMPARTAMOSBANCO": {
        "anterior": "Compartamos Financiera",
        "actual": "Compartamos Banco",
        "detalle": "Conversión de empresa financiera a banco en 2025",
    },
    "BANCOEFECTIVA": {
        "anterior": "Financiera Efectiva",
        "actual": "Banco Efectiva",
        "detalle": "Transformación de empresa financiera a entidad bancaria",
    },
    "CRACCENCOSUDSCOTIA": {
        "anterior": "Banco Cencosud",
        "actual": "CRAC Cencosud Scotia",
        "detalle": "Transformación en caja rural tras alianza con Scotiabank en 2019",
    },
    "FINANCIERAOH": {
        "anterior": "Financiera Uno",
        "actual": "Financiera Oh",
        "detalle": "Cambio de denominación comercial en 2015",
    },
}

SITUACION_SALIDA = {
    "CRSRLURENEL": "Intervenida y disuelta por la SBS en 2015",
    "CRACSIPANLIQUID": "Sometida a régimen de intervención y liquidación en 2019",
    "FINANCIERATFCEL": "Intervenida y disuelta por la SBS en diciembre de 2019",
    "CRACRAZENLIQUIDA": "Intervenida por la SBS en agosto de 2023 por deterioro patrimonial",
    "FINANCCREDINKA": "Intervenida por la SBS en septiembre de 2024",
    "CMACSULLANA": "Intervenida por la SBS en julio de 2024 y transferida en bloque",
    "AMERIKAFINANCEL": "Proceso de disolución y liquidación voluntaria",
    "DEUTSCHEBANKPERU": "Cese voluntario de operaciones bancarias en el mercado local",
    "CAJALOSLIBERTADORE": "Disolución y salida del registro de cajas rurales",
    "CRACPROFINANZAS": "Salida del sistema de cajas rurales tras reestructuración",
    "CRACCHAVIN": "Intervenida por la SBS en 2015",
    "CREDISCOTIA": "Absorbida e integrada dentro del grupo Scotiabank",
    "FINANCIERACREAR": "Salida del registro tras integración operativa",
}

SALIDAS_VOLUNTARIAS = {"DEUTSCHEBANKPERU", "CREDISCOTIA"}

FEATS_SALIDA = [
    "score",
    "delta_score",
    "delta_score_2y",
    "anios_zona_fragil",
    "capital_global",
    "d_capital_global",
    "margen_cap_11",
    "mora_u",
    "d_mora_u",
    "cobertura_u",
    "brecha_cobertura",
    "roe_u",
    "anios_roe_neg",
    "roa_u",
    "liquidez_mn",
    "eficiencia",
]


def clave(serie):
    return serie.astype(str).str.upper().str.replace(r"[^A-Z0-9]", "", regex=True)


def a_int(val):
    return int(np.clip(np.floor(float(val) + 0.5), 1, 13))


def leer_csv_opcional(nombre):
    ruta = BASE / nombre
    if ruta.exists():
        return pd.read_csv(ruta)
    return None


@st.cache_data
def cargar_datos():
    let = pd.read_csv(BASE / "panel_letras_largo.csv", dtype={"periodo": str})
    let["clave"] = clave(let["entidad"])
    let["entidad_limpia"] = let["entidad"].astype(str).str.strip()

    nombres = (
        let.sort_values("t")
        .drop_duplicates("clave", keep="last")
        .set_index("clave")["entidad_limpia"]
        .to_dict()
    )
    tipos = (
        let.sort_values("t")
        .drop_duplicates("clave", keep="last")
        .set_index("clave")["tipo_entidad"]
        .to_dict()
    )

    sem = (
        let.groupby(["clave", "anio", "semestre"])["riesgo_ordinal"]
        .agg(score="median", disp="std", n_ag="size")
        .reset_index()
    )
    sem["disp"] = sem["disp"].fillna(0)
    sem["t"] = sem["anio"] * 2 + sem["semestre"]
    sem["nota_int"] = sem["score"].map(a_int)
    sem["letra"] = sem["nota_int"].map(INT_A_LETRA)
    sem["entidad"] = sem["clave"].map(nombres)
    sem["tipo_entidad"] = sem["clave"].map(tipos)

    ind = pd.read_csv(BASE / "indicadores_sbs_2012_2025.csv")
    ind["clave"] = clave(ind["entidad"]).replace(ALIAS_SBS)
    ind["anio"] = pd.to_numeric(ind["anio"], errors="coerce")
    ind = ind.dropna(subset=["anio"])
    ind["anio"] = ind["anio"].astype(int)
    cols_ind = [
        "capital_global", "mora_u", "cobertura_u",
        "roe_u", "roa_u", "liquidez_mn", "liquidez_me", "eficiencia",
    ]
    ind = ind.groupby(["clave", "anio"])[cols_ind].mean().reset_index()

    anio_max = int(sem["anio"].max())
    t_max = int(sem["t"].max())

    ciclo = (
        sem.sort_values("t")
        .groupby("clave")
        .agg(
            entidad=("entidad", "last"),
            tipo_entidad=("tipo_entidad", "last"),
            primer_anio=("anio", "min"),
            ultimo_anio=("anio", "max"),
            ultimo_t=("t", "max"),
            ultima_nota=("letra", "last"),
            ultimo_score=("nota_int", "last"),
        )
        .reset_index()
    )
    ciclo["activa"] = ciclo["ultimo_anio"] == anio_max
    ciclo["inactiva_desde"] = np.where(ciclo["activa"], np.nan, ciclo["ultimo_anio"] + 1)

    def describir_estado(row):
        if row["activa"]:
            if row["clave"] in CAMBIOS_NOMBRE:
                return "Activa con cambio de denominación histórica"
            return "Activa en el último corte SBS"
        if row["clave"] in SITUACION_SALIDA:
            return SITUACION_SALIDA[row["clave"]]
        return f"Sin registro oficial desde {int(row['inactiva_desde'])}"

    ciclo["situacion"] = ciclo.apply(describir_estado, axis=1)

    return {
        "sem": sem,
        "ind": ind,
        "ciclo": ciclo,
        "nombres": nombres,
        "tipos": tipos,
        "anio_max": anio_max,
        "t_max": t_max,
        "proy_letras": leer_csv_opcional("proyeccion_letras_2027.csv"),
        "proy_cambio": leer_csv_opcional("proyeccion_cambio_2027.csv"),
        "verif": leer_csv_opcional("verificacion_actual_letras.csv"),
        "res_cambio": leer_csv_opcional("resultados_modelos.csv"),
        "res_13": leer_csv_opcional("resultados_13_escalones.csv"),
    }


def evaluar_reglas_prudenciales(row):
    """Combina la probabilidad estadística balanceada con reglas prudenciales inspiradas
    en el Artículo 104 de la Ley 26702 y la evidencia histórica en zona D- y E."""
    nota_int = a_int(row["score"])
    cap = row["capital_global"]
    d_cap = row["d_capital_global"]
    mora = row["mora_u"]
    cob = row["cobertura_u"]
    roe = row["roe_u"]
    anios_roe_neg = float(row["anios_roe_neg"]) if pd.notna(row["anios_roe_neg"]) else 0.0
    anios_fragil = float(row["anios_zona_fragil"]) if pd.notna(row["anios_zona_fragil"]) else 0.0
    prob_mod = float(row["prob_modelo"]) if pd.notna(row["prob_modelo"]) else 0.0

    piso = 0.0
    recargo = 0.0
    senales = []
    alerta_critica_forzada = False

    # 1. Zona crítica D- y E
    if nota_int >= 13:
        piso = max(piso, 88.0)
        alerta_critica_forzada = True
        senales.append("Calificación E de insolvencia")
    elif nota_int == 12:
        piso = max(piso, 78.0)
        alerta_critica_forzada = True
        senales.append("Calificación D- en antesala crítica")

    # 2. Causales de estrés patrimonial bajo Artículo 104 de la Ley 26702
    if pd.notna(cap) and cap < 10.0:
        piso = max(piso, 82.0)
        alerta_critica_forzada = True
        senales.append("Capital global bajo mínimo legal Art. 104")
    elif pd.notna(cap) and cap < 11.5 and ((pd.notna(roe) and roe < 0) or anios_roe_neg >= 2):
        piso = max(piso, 72.0)
        alerta_critica_forzada = True
        senales.append("Capital en zona crítica con pérdidas Art. 104")

    if pd.notna(d_cap) and pd.notna(cap) and d_cap <= -3.0 and cap < 14.0:
        piso = max(piso, 48.0)
        recargo += 10.0
        senales.append("Caída abrupta de solvencia anual")

    # 3. Deterioro acumulado en rentabilidad, cartera y provisiones
    estres_cont = 0
    if anios_roe_neg >= 2:
        recargo += 8.0
        estres_cont += 1
        senales.append("Pérdidas persistentes en últimos 3 años")
    if pd.notna(mora) and mora >= 10.0:
        recargo += 6.0
        estres_cont += 1
        senales.append("Morosidad superior a 10%")
    if pd.notna(cob) and cob < 90.0:
        recargo += 6.0
        estres_cont += 1
        senales.append("Cobertura de provisiones inferior a 90%")

    # 4. Vulnerabilidad estructural en D/D+ y riesgo oculto en C/C-
    if nota_int in (10, 11):
        piso = max(piso, 38.0)
        senales.append("Vulnerabilidad estructural en categoría D")
        if estres_cont >= 1 or (pd.notna(cap) and cap < 13.5):
            piso = max(piso, 58.0)
        if estres_cont >= 2:
            piso = max(piso, 68.0)
    elif nota_int in (8, 9):
        if anios_fragil >= 3:
            recargo += 5.0
            senales.append("Permanencia prolongada en zona frágil")
        if estres_cont >= 2:
            piso = max(piso, 40.0)
            senales.append("Riesgo oculto acumulado en categoría C")

    recargo_tope = min(recargo, 18.0)
    riesgo_final = round(float(np.clip(max(prob_mod + recargo_tope, piso), 0.0, 98.0)), 1)

    if alerta_critica_forzada or riesgo_final >= 65.0:
        nivel = "Crítico"
    elif riesgo_final >= 35.0:
        nivel = "Alto"
    elif riesgo_final >= 15.0:
        nivel = "Moderado"
    else:
        nivel = "Bajo"

    texto_senales = "; ".join(senales) if senales else "Sin alertas prudenciales activas"
    return pd.Series({
        "prob_salida": riesgo_final,
        "nivel_riesgo": nivel,
        "senales_riesgo": texto_senales,
    })


@st.cache_data
def calcular_riesgo_desaparicion(sem, ind, ciclo, anio_max):
    anual = (
        sem.sort_values("t")
        .groupby(["clave", "anio"])
        .agg(
            entidad=("entidad", "last"),
            tipo_entidad=("tipo_entidad", "last"),
            score=("score", "last"),
            nota=("letra", "last"),
        )
        .reset_index()
        .sort_values(["clave", "anio"])
    )

    anual["anio_ind"] = np.minimum(anual["anio"] - 1, int(ind["anio"].max()))
    anual = anual.merge(
        ind,
        left_on=["clave", "anio_ind"],
        right_on=["clave", "anio"],
        how="left",
        suffixes=("", "_drop"),
    )
    anual = anual.drop(columns=[c for c in anual.columns if c.endswith("_drop")])
    anual = anual.sort_values(["clave", "anio"]).reset_index(drop=True)

    # Variables de deterioro acumulado sin fuga temporal
    grp = anual.groupby("clave")
    anual["delta_score"] = grp["score"].diff().fillna(0.0)
    anual["delta_score_2y"] = grp["score"].diff(2).fillna(anual["delta_score"])
    anual["d_capital_global"] = grp["capital_global"].diff()
    anual["d_mora_u"] = grp["mora_u"].diff()
    anual["margen_cap_11"] = anual["capital_global"] - 11.0
    anual["brecha_cobertura"] = np.where(
        anual["cobertura_u"].notna(),
        np.maximum(0.0, 100.0 - anual["cobertura_u"]),
        np.nan,
    )

    anual["_roe_neg"] = np.where(
        anual["roe_u"].notna(),
        (anual["roe_u"] < 0).astype(float),
        np.nan,
    )
    anual["anios_roe_neg"] = (
        anual.groupby("clave")["_roe_neg"]
        .transform(lambda s: s.rolling(3, min_periods=1).sum())
        .fillna(0.0)
    )

    anual["_fragil"] = (anual["score"] >= 8.5).astype(float)
    anual["anios_zona_fragil"] = (
        anual.groupby("clave")["_fragil"]
        .transform(lambda s: s.rolling(4, min_periods=1).sum())
        .fillna(0.0)
    )

    # Priorizar salidas por deterioro financiero frente a ceses voluntarios o absorciones
    extintas_estres = (
        ciclo[(~ciclo["activa"]) & (~ciclo["clave"].isin(SALIDAS_VOLUNTARIAS))]
        .set_index("clave")["ultimo_anio"]
        .to_dict()
    )
    extintas_todas = ciclo[~ciclo["activa"]].set_index("clave")["ultimo_anio"].to_dict()

    def etiquetar_salidas(mapa_extintas):
        ult = anual["clave"].map(mapa_extintas)
        return (ult.notna() & (ult - anual["anio"] <= 1) & (ult - anual["anio"] >= 0)).astype(int)

    anual["sale_pronto"] = etiquetar_salidas(extintas_estres)
    if anual.loc[anual["anio"] <= anio_max - 2, "sale_pronto"].sum() < 6:
        anual["sale_pronto"] = etiquetar_salidas(extintas_todas)

    tr = anual[anual["anio"] <= anio_max - 2].copy()
    act_actual = anual[anual["anio"] == anio_max].copy()

    if tr["sale_pronto"].sum() < 4 or act_actual.empty:
        act_actual["prob_modelo"] = np.nan
        act_actual["prob_salida"] = np.nan
        act_actual["nivel_riesgo"] = "Sin datos suficientes"
        act_actual["senales_riesgo"] = "Sin datos suficientes"
        return act_actual

    cols = [c for c in FEATS_SALIDA if tr[c].notna().any()]

    pipe_lr = make_pipeline(
        SimpleImputer(strategy="median"),
        RobustScaler(),
        LogisticRegression(C=0.35, class_weight="balanced", max_iter=2000, random_state=0),
    )
    pipe_rf = make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(
            n_estimators=300,
            max_depth=4,
            min_samples_leaf=4,
            class_weight="balanced_subsample",
            random_state=0,
        ),
    )

    pipe_lr.fit(tr[cols], tr["sale_pronto"])
    pipe_rf.fit(tr[cols], tr["sale_pronto"])

    p_lr = pipe_lr.predict_proba(act_actual[cols])[:, 1]
    p_rf = pipe_rf.predict_proba(act_actual[cols])[:, 1]
    act_actual["prob_modelo"] = ((0.5 * p_lr + 0.5 * p_rf) * 100).round(1)

    reglas_df = act_actual.apply(evaluar_reglas_prudenciales, axis=1)
    act_actual["prob_salida"] = reglas_df["prob_salida"]
    act_actual["nivel_riesgo"] = reglas_df["nivel_riesgo"]
    act_actual["senales_riesgo"] = reglas_df["senales_riesgo"]

    return act_actual.sort_values(["prob_salida", "score"], ascending=[False, False])


def tarjeta_kpi(col, etiqueta, valor, subtexto):
    col.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{etiqueta}</div>
            <div class="kpi-value">{valor}</div>
            <div class="kpi-sub">{subtexto}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def estilo_ejes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#B7CEBF")
    ax.spines["bottom"].set_color("#B7CEBF")
    ax.tick_params(colors="#1C2B24")


# ============================================================ CARGA PRINCIPAL
data = cargar_datos()
sem = data["sem"]
ind = data["ind"]
ciclo = data["ciclo"]
anio_max = data["anio_max"]
proy_letras = data["proy_letras"]
proy_cambio = data["proy_cambio"]
verif = data["verif"]
res_cambio = data["res_cambio"]
res_13 = data["res_13"]

riesgo_salida = calcular_riesgo_desaparicion(sem, ind, ciclo, anio_max)

tabla_pred = ciclo[ciclo["activa"]][
    ["clave", "entidad", "tipo_entidad", "ultima_nota", "ultimo_score"]
].copy()
tabla_pred = tabla_pred.rename(columns={"ultima_nota": "nota_actual"})

if proy_letras is not None and "tendencia_2027" in proy_letras.columns:
    pl = proy_letras.copy()
    pl["clave"] = clave(pl["entidad"])
    cols_pl = [
        "clave", "nota_proyectada", "tendencia_2027", "variacion_escalones",
        "prob_empeora", "prob_igual", "prob_mejora",
    ]
    cols_pl = [c for c in cols_pl if c in pl.columns]
    tabla_pred = tabla_pred.merge(pl[cols_pl], on="clave", how="left")
else:
    tabla_pred["nota_proyectada"] = tabla_pred["nota_actual"]
    tabla_pred["tendencia_2027"] = "Se mantiene"
    tabla_pred["variacion_escalones"] = "Sin cambio"
    tabla_pred["prob_empeora"] = np.nan
    tabla_pred["prob_igual"] = np.nan
    tabla_pred["prob_mejora"] = np.nan

if proy_cambio is not None:
    pc = proy_cambio.copy()
    pc["clave"] = clave(pc["entidad"])
    tabla_pred = tabla_pred.merge(pc[["clave", "P_cambio_promedio"]], on="clave", how="left")
else:
    tabla_pred["P_cambio_promedio"] = np.nan

tabla_pred = tabla_pred.merge(
    riesgo_salida[["clave", "prob_modelo", "prob_salida", "nivel_riesgo", "senales_riesgo"]],
    on="clave",
    how="left",
)

# ============================================================ BARRA LATERAL
with st.sidebar:
    st.markdown("## Panel de Control SBS")
    st.markdown("Sistema Financiero Peruano 2012 a 2027")
    st.markdown("---")

    tipos_disponibles = ["Todos"] + sorted(ciclo["tipo_entidad"].dropna().unique().tolist())
    tipo_sel = st.selectbox("Tipo de entidad", tipos_disponibles)

    texto_buscar = st.text_input("Buscar entidad por nombre", "")

    st.markdown("---")
    st.markdown("### Escala exacta de 13 escalones")
    st.markdown(
        "A+, A, A- : Solidez muy alta\n\n"
        "B+, B, B- : Solidez adecuada\n\n"
        "C+, C, C- : Riesgo moderado\n\n"
        "D+, D, D- : Vulnerabilidad alta\n\n"
        "E : Riesgo crítico"
    )
    st.markdown("---")
    st.markdown("### Criterio de alerta temprana")
    st.markdown(
        "Crítico : 65% a más o causal Art. 104 / zona D- y E\n\n"
        "Alto : 35% a 64.9%\n\n"
        "Moderado : 15% a 34.9%\n\n"
        "Bajo : menos de 15%"
    )

df_filt = tabla_pred.copy()
if tipo_sel != "Todos":
    df_filt = df_filt[df_filt["tipo_entidad"] == tipo_sel]
if texto_buscar.strip():
    df_filt = df_filt[df_filt["entidad"].str.contains(texto_buscar.strip(), case=False, na=False)]

# ============================================================ CABECERA Y KPIS
st.markdown(
    """
    <div class="hero-box">
        <h1>Predicción de Riesgo Financiero del Sistema Peruano</h1>
        <p>Evaluación por escalón exacto de A+ hasta E, vigencia histórica de entidades y alerta temprana prudencial bajo la Ley 26702</p>
    </div>
    """,
    unsafe_allow_html=True,
)

k1, k2, k3, k4 = st.columns(4)
n_activas = int(ciclo["activa"].sum())
n_inactivas = int((~ciclo["activa"]).sum())
acierto_ex = f"{(verif['error_escalones'] == 0).mean():.1%}" if verif is not None else "N/D"
n_alerta_alta = int(riesgo_salida["nivel_riesgo"].isin(["Crítico", "Alto"]).sum())

tarjeta_kpi(k1, "Entidades activas", f"{n_activas}", f"Corte oficial {anio_max}")
tarjeta_kpi(k2, "Entidades extintas", f"{n_inactivas}", "Dejaron de operar entre 2012 y 2026")
tarjeta_kpi(k3, "Acierto escalón exacto", acierto_ex, "Escala completa de A+ a E en último corte")
tarjeta_kpi(k4, "Alertas altas o críticas", f"{n_alerta_alta}", "Vigilancia prudencial activa en último corte")

st.markdown("")

# ============================================================ PESTAÑAS
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Predicciones 2027",
    "Consulta por Entidad y Año",
    "Entidades Extintas y Cambios de Nombre",
    "Riesgo de Desaparición",
    "Desempeño de Modelos",
])

# ------------------------------------------------------------ TAB 1: PREDICCIONES 2027
with tab1:
    st.subheader("Proyección por escalón exacto desde A+ hasta E para el próximo semestre")

    cols_mostrar = [
        "entidad", "tipo_entidad", "nota_actual", "nota_proyectada",
        "tendencia_2027", "variacion_escalones", "prob_empeora",
        "prob_mejora", "prob_salida", "nivel_riesgo",
    ]
    vista = (
        df_filt.sort_values(["ultimo_score", "entidad"])[cols_mostrar]
        .rename(columns={
            "entidad": "Entidad",
            "tipo_entidad": "Tipo",
            "nota_actual": "Nota actual SBS",
            "nota_proyectada": "Nota proyectada 2027",
            "tendencia_2027": "Movimiento",
            "variacion_escalones": "Variación",
            "prob_empeora": "Prob. empeora %",
            "prob_mejora": "Prob. mejora %",
            "prob_salida": "Riesgo salida %",
            "nivel_riesgo": "Alerta de salida",
        })
    )
    st.dataframe(vista, use_container_width=True, hide_index=True)

    c_izq, c_der = st.columns(2)
    with c_izq:
        st.markdown("#### Distribución por escalón exacto: Actual vs Proyectado")
        orden_letras = [INT_A_LETRA[i] for i in range(1, 14)]
        cnt_act = df_filt["nota_actual"].value_counts().reindex(orden_letras, fill_value=0)
        cnt_proy = df_filt["nota_proyectada"].value_counts().reindex(orden_letras, fill_value=0)

        fig, ax = plt.subplots(figsize=(6.8, 4.0))
        fig.patch.set_facecolor("#FFFFFF")
        ax.set_facecolor("#FFFFFF")
        x = np.arange(len(orden_letras))
        w = 0.38
        ax.bar(x - w / 2, cnt_act.values, width=w, color="#1F513D", label="Actual 2026")
        ax.bar(x + w / 2, cnt_proy.values, width=w, color="#63A385", label="Proyectada 2027")
        ax.set_xticks(x)
        ax.set_xticklabels(orden_letras, fontsize=8.5)
        ax.set_ylabel("Número de entidades")
        ax.legend(frameon=False)
        ax.grid(axis="y", linestyle="--", alpha=0.35, color="#B7CEBF")
        estilo_ejes(ax)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with c_der:
        st.markdown("#### Entidades con mayor probabilidad de bajar de escalón")
        top_e = df_filt.dropna(subset=["prob_empeora"]).nlargest(10, "prob_empeora").sort_values("prob_empeora")
        if not top_e.empty:
            fig, ax = plt.subplots(figsize=(6.8, 4.0))
            fig.patch.set_facecolor("#FFFFFF")
            ax.set_facecolor("#FFFFFF")
            barras = ax.barh(top_e["entidad"], top_e["prob_empeora"], color="#2E7D5B")
            for b, v in zip(barras, top_e["prob_empeora"]):
                ax.text(v + 0.5, b.get_y() + b.get_height() / 2, f"{v:.1f}%",
                        va="center", fontsize=8.5, color="#1C2B24")
            ax.set_xlabel("Probabilidad estimada de bajar al menos un escalón %")
            ax.set_xlim(0, max(35, top_e["prob_empeora"].max() + 8))
            ax.grid(axis="x", linestyle="--", alpha=0.35, color="#B7CEBF")
            estilo_ejes(ax)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.info("Ejecuta predecir_letras_y_graficos.py para visualizar las probabilidades por escalón.")

# ------------------------------------------------------------ TAB 2: CONSULTA POR ENTIDAD Y AÑO
with tab2:
    st.subheader("Historial, vigencia y predicción individual por año")

    ciclo_f = ciclo.copy()
    if tipo_sel != "Todos":
        ciclo_f = ciclo_f[ciclo_f["tipo_entidad"] == tipo_sel]
    lista_entidades = sorted(ciclo_f["entidad"].unique().tolist())

    if not lista_entidades:
        st.warning("No hay entidades para el tipo seleccionado.")
    else:
        col_e, col_a = st.columns([2, 1])
        ent_sel = col_e.selectbox("Selecciona una entidad financiera", lista_entidades)
        anios_consulta = list(range(2012, anio_max + 2))
        anio_sel = col_a.selectbox("Año a consultar", anios_consulta, index=len(anios_consulta) - 1)

        fila_ciclo = ciclo[ciclo["entidad"] == ent_sel].iloc[0]
        k_ent = fila_ciclo["clave"]
        ultimo_anio_ent = int(fila_ciclo["ultimo_anio"])
        primer_anio_ent = int(fila_ciclo["primer_anio"])

        if k_ent in CAMBIOS_NOMBRE:
            info_nom = CAMBIOS_NOMBRE[k_ent]
            st.markdown(
                f"""
                <div class="alerta-nombre">
                    <strong>Historial de denominación</strong><br>
                    Operó anteriormente como <strong>{info_nom['anterior']}</strong> y actualmente figura como <strong>{info_nom['actual']}</strong>. {info_nom['detalle']}.
                </div>
                """,
                unsafe_allow_html=True,
            )

        if (not fila_ciclo["activa"]) and (anio_sel >= ultimo_anio_ent + 1):
            st.markdown(
                f"""
                <div class="alerta-extinta">
                    <strong>Entidad inactiva desde {ultimo_anio_ent + 1}</strong><br>
                    {ent_sel} registró su última calificación oficial en {ultimo_anio_ent} con nota <strong>{fila_ciclo['ultima_nota']}</strong>.
                    En el año {anio_sel} esta entidad ya no existe en el registro activo de la SBS. Motivo: {fila_ciclo['situacion']}.
                </div>
                """,
                unsafe_allow_html=True,
            )
        elif anio_sel < primer_anio_ent:
            st.markdown(
                f"""
                <div class="alerta-nombre">
                    <strong>Sin registro previo a {primer_anio_ent}</strong><br>
                    {ent_sel} inicia su serie histórica de clasificaciones en la SBS a partir de {primer_anio_ent}.
                </div>
                """,
                unsafe_allow_html=True,
            )
        elif anio_sel == anio_max + 1:
            fila_p = tabla_pred[tabla_pred["clave"] == k_ent]
            if not fila_p.empty:
                fp = fila_p.iloc[0]
                p_emp = f"{fp['prob_empeora']:.1f}%" if pd.notna(fp["prob_empeora"]) else "N/D"
                p_mej = f"{fp['prob_mejora']:.1f}%" if pd.notna(fp["prob_mejora"]) else "N/D"
                p_sal = f"{fp['prob_salida']:.1f}%" if pd.notna(fp["prob_salida"]) else "N/D"
                clase_caja = "alerta-extinta" if fp["nivel_riesgo"] == "Crítico" else "alerta-activa"
                st.markdown(
                    f"""
                    <div class="{clase_caja}">
                        <strong>Proyección IA para {anio_sel}</strong><br>
                        Nota actual SBS: <strong>{fp['nota_actual']}</strong> &nbsp;|&nbsp;
                        Nota proyectada {anio_sel}: <strong>{fp['nota_proyectada']}</strong> &nbsp;|&nbsp;
                        Movimiento: <strong>{fp['tendencia_2027']}</strong> &nbsp;|&nbsp;
                        Variación: <strong>{fp['variacion_escalones']}</strong><br>
                        Probabilidad de bajar escalón: <strong>{p_emp}</strong> &nbsp;|&nbsp;
                        Probabilidad de subir escalón: <strong>{p_mej}</strong> &nbsp;|&nbsp;
                        Riesgo compuesto de salida: <strong>{p_sal}</strong> en nivel <strong>{fp['nivel_riesgo']}</strong><br>
                        Señales prudenciales: <strong>{fp['senales_riesgo']}</strong>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            hist_anio = sem[(sem["clave"] == k_ent) & (sem["anio"] == anio_sel)].sort_values("semestre")
            if hist_anio.empty:
                st.info(f"No se publicó clasificación para {ent_sel} en el año {anio_sel}.")
            else:
                notas_txt = "  |  ".join(
                    f"{'Marzo' if r.semestre == 1 else 'Septiembre'}: {r.letra}"
                    for r in hist_anio.itertuples()
                )
                st.markdown(
                    f"""
                    <div class="alerta-activa">
                        <strong>Registro oficial SBS en {anio_sel}</strong><br>
                        Tipo de entidad: <strong>{fila_ciclo['tipo_entidad']}</strong> &nbsp;|&nbsp; {notas_txt}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        hist_ent = sem[sem["clave"] == k_ent].sort_values("t")
        fig, ax = plt.subplots(figsize=(10.5, 3.8))
        fig.patch.set_facecolor("#FFFFFF")
        ax.set_facecolor("#FFFFFF")

        x_hist = hist_ent["anio"] + np.where(hist_ent["semestre"] == 1, 0.2, 0.75)
        ax.plot(x_hist, hist_ent["nota_int"], color="#1F513D", marker="o", lw=2.2, markersize=6, label="Nota histórica SBS")

        if fila_ciclo["activa"]:
            fila_p = tabla_pred[tabla_pred["clave"] == k_ent]
            if not fila_p.empty and pd.notna(fila_p.iloc[0]["nota_proyectada"]):
                y_proy = LETRA_A_INT.get(fila_p.iloc[0]["nota_proyectada"])
                if y_proy is not None:
                    ax.plot(
                        [x_hist.iloc[-1], anio_max + 1.2],
                        [hist_ent["nota_int"].iloc[-1], y_proy],
                        linestyle="--", color="#2E7D5B", lw=1.8,
                    )
                    ax.scatter(
                        [anio_max + 1.2], [y_proy], color="#C85A32", s=85, zorder=5,
                        label=f"Proyección {anio_max + 1}: {fila_p.iloc[0]['nota_proyectada']}",
                    )
        else:
            ax.axvspan(
                ultimo_anio_ent + 0.9, anio_max + 1.4, color="#F6DCDC", alpha=0.55,
                label=f"No existe desde {ultimo_anio_ent + 1}",
            )

        ax.set_yticks(range(1, 14))
        ax.set_yticklabels([INT_A_LETRA[i] for i in range(1, 14)], fontsize=8.5)
        ax.set_ylim(13.5, 0.5)
        ax.set_xlim(2011.8, anio_max + 1.6)
        ax.set_xlabel("Año")
        ax.set_ylabel("Clasificación SBS")
        ax.set_title(f"Evolución de clasificación de riesgo: {ent_sel}", color="#143628", fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.35, color="#B7CEBF")
        ax.legend(loc="lower left", frameon=True, facecolor="#FFFFFF")
        estilo_ejes(ax)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        ind_ent = ind[ind["clave"] == k_ent].sort_values("anio", ascending=False)
        if not ind_ent.empty:
            st.markdown("#### Indicadores financieros oficiales SBS de la entidad")
            ind_vista = ind_ent.drop(columns=["clave"]).rename(columns={
                "anio": "Año",
                "capital_global": "Capital Global %",
                "mora_u": "Morosidad %",
                "cobertura_u": "Cobertura %",
                "roe_u": "ROE %",
                "roa_u": "ROA %",
                "liquidez_mn": "Liquidez MN %",
                "liquidez_me": "Liquidez ME %",
                "eficiencia": "Eficiencia %",
            }).round(2)
            st.dataframe(ind_vista, use_container_width=True, hide_index=True)
        else:
            st.info("Esta entidad no figura en el boletín estándar de banca múltiple o microfinanzas, como ocurre con la banca estatal.")

# ------------------------------------------------------------ TAB 3: EXTINTAS Y CAMBIOS DE NOMBRE
with tab3:
    st.subheader("Entidades que dejaron de operar en el sistema financiero")
    ext_df = ciclo[~ciclo["activa"]].copy()
    if tipo_sel != "Todos":
        ext_df = ext_df[ext_df["tipo_entidad"] == tipo_sel]
    ext_df = ext_df.sort_values("inactiva_desde", ascending=False)
    ext_vista = ext_df[[
        "entidad", "tipo_entidad", "primer_anio", "ultimo_anio",
        "inactiva_desde", "ultima_nota", "situacion",
    ]].rename(columns={
        "entidad": "Entidad",
        "tipo_entidad": "Tipo",
        "primer_anio": "Primer registro",
        "ultimo_anio": "Último año activo",
        "inactiva_desde": "No existe desde",
        "ultima_nota": "Última nota SBS",
        "situacion": "Detalle histórico",
    })
    ext_vista["No existe desde"] = ext_vista["No existe desde"].astype(int)
    st.dataframe(ext_vista, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.subheader("Cambios de nombre y transformaciones societarias relevantes")
    filas_nom = []
    for k, info in CAMBIOS_NOMBRE.items():
        tipo_n = data["tipos"].get(k, "Entidad supervisada")
        if tipo_sel != "Todos" and tipo_n != tipo_sel:
            continue
        filas_nom.append({
            "Denominación anterior": info["anterior"],
            "Denominación actual": info["actual"],
            "Tipo": tipo_n,
            "Detalle": info["detalle"],
        })
    st.dataframe(pd.DataFrame(filas_nom), use_container_width=True, hide_index=True)

# ------------------------------------------------------------ TAB 4: RIESGO DE DESAPARICIÓN
with tab4:
    st.subheader(f"Alerta temprana y riesgo de desaparición para entidades activas en {anio_max}")
    st.markdown(
        "El índice combina dos capas complementarias: un ensamble estadístico balanceado de Regresión Logística "
        "y Random Forest entrenado sobre intervenciones históricas SBS con variables de deterioro acumulado, "
        "junto a reglas prudenciales basadas en el Artículo 104 de la Ley 26702 y la evidencia histórica de "
        "las zonas D- y E. Constituye una alerta temprana de supervisión y no un dictamen legal de intervención."
    )

    rs_filt = riesgo_salida.copy()
    if tipo_sel != "Todos":
        rs_filt = rs_filt[rs_filt["tipo_entidad"] == tipo_sel]
    if texto_buscar.strip():
        rs_filt = rs_filt[rs_filt["entidad"].str.contains(texto_buscar.strip(), case=False, na=False)]

    top_rs = rs_filt.head(15).sort_values("prob_salida")
    if not top_rs.empty:
        colores = [
            "#A63A3A" if p >= 65 else "#C87D32" if p >= 35 else "#5B9A7D" if p >= 15 else "#1F513D"
            for p in top_rs["prob_salida"]
        ]
        fig, ax = plt.subplots(figsize=(10.0, 5.4))
        fig.patch.set_facecolor("#FFFFFF")
        ax.set_facecolor("#FFFFFF")
        barras = ax.barh(top_rs["entidad"], top_rs["prob_salida"], color=colores)
        for barra, val in zip(barras, top_rs["prob_salida"]):
            ax.text(val + 1.2, barra.get_y() + barra.get_height() / 2, f"{val:.1f}%",
                    va="center", fontsize=8.5, color="#1C2B24", fontweight="bold")
        ax.axvline(35, color="#C87D32", linestyle="--", lw=1.1, alpha=0.7)
        ax.axvline(65, color="#A63A3A", linestyle="--", lw=1.1, alpha=0.7)
        ax.set_xlabel("Índice compuesto de riesgo de salida y alerta prudencial %")
        ax.set_xlim(0, 105)
        ax.set_title(f"Ranking de vulnerabilidad y alerta prudencial en {anio_max}", color="#143628", fontweight="bold")
        ax.grid(axis="x", linestyle="--", alpha=0.35, color="#B7CEBF")
        estilo_ejes(ax)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    cols_rs = [
        "entidad", "tipo_entidad", "nota", "capital_global",
        "mora_u", "cobertura_u", "roe_u", "anios_roe_neg",
        "prob_modelo", "prob_salida", "nivel_riesgo", "senales_riesgo",
    ]
    rs_vista = rs_filt[cols_rs].rename(columns={
        "entidad": "Entidad",
        "tipo_entidad": "Tipo",
        "nota": "Nota actual",
        "capital_global": "Capital Global %",
        "mora_u": "Morosidad %",
        "cobertura_u": "Cobertura %",
        "roe_u": "ROE %",
        "anios_roe_neg": "Años ROE neg.",
        "prob_modelo": "Riesgo estadístico %",
        "prob_salida": "Riesgo compuesto %",
        "nivel_riesgo": "Nivel de alerta",
        "senales_riesgo": "Señales prudenciales",
    }).round(2)
    rs_vista["Años ROE neg."] = rs_vista["Años ROE neg."].astype(int)
    st.dataframe(rs_vista, use_container_width=True, hide_index=True)

# ------------------------------------------------------------ TAB 5: DESEMPEÑO DE MODELOS
with tab5:
    st.subheader("Comparación de modelos bajo validación temporal Expanding Window")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Predicción de los 13 escalones exactos de A+ a E")
        if res_13 is not None:
            st.dataframe(
                res_13.rename(columns={
                    "modelo": "Modelo",
                    "acierto_exacto": "Acierto exacto",
                    "acierto_1_escalon": "Margen 1 escalón",
                    "mae_escalones": "MAE escalones",
                    "macro_F1_13": "Macro-F1 13",
                    "macro_F1_direccion": "Macro-F1 dirección",
                }),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("Ejecuta predecir_letras_y_graficos.py para generar resultados_13_escalones.csv.")

    with c2:
        st.markdown("#### Clasificador direccional de cambio por escalón")
        if res_cambio is not None:
            tot = res_cambio[res_cambio["grupo"] == "TOTAL"].drop(columns=["grupo"]).sort_values("macro_F1", ascending=False)
            st.dataframe(tot, use_container_width=True, hide_index=True)
        else:
            st.info("Ejecuta modelos_clasificacion.py para generar resultados_modelos.csv.")

    if verif is not None:
        st.markdown("#### Verificación contra la nota oficial SBS del último semestre")
        verif_f = verif.copy()
        if tipo_sel != "Todos":
            verif_f = verif_f[verif_f["tipo_entidad"] == tipo_sel]
        cols_v = [
            c for c in [
                "entidad", "tipo_entidad", "nota_anterior", "nota_real",
                "nota_predicha", "movimiento_real", "movimiento_predicho", "error_escalones",
            ]
            if c in verif_f.columns
        ]
        st.dataframe(
            verif_f[cols_v].rename(columns={
                "entidad": "Entidad",
                "tipo_entidad": "Tipo",
                "nota_anterior": "Semestre anterior",
                "nota_real": "Nota real SBS",
                "nota_predicha": "Nota predicha IA",
                "movimiento_real": "Movimiento real",
                "movimiento_predicho": "Movimiento predicho",
                "error_escalones": "Diferencia escalones",
            }),
            use_container_width=True,
            hide_index=True,
        )

    carpeta_graf = BASE / "graficos"
    if carpeta_graf.exists():
        st.markdown("#### Gráficos técnicos generados")
        imgs = sorted(carpeta_graf.glob("*.png"))
        for i in range(0, len(imgs), 2):
            cols_img = st.columns(2)
            for j, col in enumerate(cols_img):
                if i + j < len(imgs):
                    col.image(str(imgs[i + j]), use_container_width=True)   