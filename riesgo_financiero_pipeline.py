"""
================================================================================
PIPELINE DE CLASIFICACIÓN Y PROYECCIÓN DE RIESGO FINANCIERO (SBS Perú)
================================================================================

Este script arma 4 etapas:

  1) SCRAPING de la tabla de clasificaciones de riesgo (A+, A-, B+, etc.)
     para un periodo y tipo de entidad dados (usa Selenium porque el combo
     de periodo dispara un postback de ASP.NET).

  2) DESCARGA AUTOMÁTICA de los PDFs de cada clasificación. Confirmado con
     un ejemplo real: los enlaces detrás de cada letra son URLs directas,
     por ejemplo:

       https://extranet.sbs.gob.pe/iece/descargar?codClasificadora=000408
           &codPeriodo=202601&numArchivo=48&numVersion=1

     Como son URLs directas (no javascript:__doPostBack), NO hace falta
     controlar un navegador para descargarlas: basta un `requests.get()`
     a esa URL. Por eso el flujo es híbrido: Selenium solo para cargar la
     tabla, requests para las descargas (más rápido y liviano).

  3) EXTRACCIÓN de indicadores financieros desde esos PDFs con pdfplumber.

  4) ARMADO DE HISTÓRICO + PROYECCIÓN: como la web NO guarda un histórico,
     este script actúa como tu "base de datos": cada vez que lo corras con
     un periodo nuevo, agrega filas al dataset acumulado (CSV), y luego
     corre un modelo simple de proyección de riesgo.

--------------------------------------------------------------------------------
INSTALACIÓN (correr en tu máquina local, no en este sandbox):

    pip install selenium webdriver-manager pdfplumber pandas scikit-learn requests beautifulsoup4 lxml

Además necesitas Google Chrome instalado (webdriver-manager descarga el
driver automáticamente).
--------------------------------------------------------------------------------
IMPORTANTE - AJUSTES QUE TODAVÍA DEBES CONFIRMAR:

Ya sabemos el patrón real del <a> de cada letra de clasificación:

    <a href="https://extranet.sbs.gob.pe/iece/descargar?codClasificadora=...
        &codPeriodo=...&numArchivo=...&numVersion=..."
       target="_blank" onclick="jsPopUp(this.href,'vp'); return false;">B+</a>

Lo que todavía no está confirmado (porque no pude cargar la página desde
este sandbox) es el `name`/`id` real de:
  - el <select> de "Periodo"
  - el <select> de "Tipo de entidad"
  - el botón "Consultar"
  - el <table> o contenedor de resultados

Para confirmarlos: clic derecho -> Inspeccionar sobre cada uno de esos
elementos en tu navegador, y reemplaza los valores marcados `# AJUSTAR`.

================================================================================
"""

import time
import re
import os
import glob
from datetime import datetime

import pandas as pd

# ------------------------------------------------------------------------------
# ETAPA 1: SCRAPING DE LA TABLA (con los links reales de descarga de cada letra)
# ------------------------------------------------------------------------------

def scrape_tabla_clasificaciones(periodo_valor: str, tipo_entidad_valor: str = "",
                                  headless: bool = True) -> pd.DataFrame:
    """
    Abre la página de la SBS, selecciona Periodo (y opcionalmente Tipo de
    entidad), hace click en "Consultar" y devuelve un DataFrame donde cada
    fila es UNA clasificación individual (una empresa puede tener varias
    filas si tiene notas de varias clasificadoras), con columnas:

        tipo_entidad, entidad, clasificadora, clasificacion, url_pdf

    `url_pdf` es el link real de descarga (confirmado que es una URL directa
    tipo https://extranet.sbs.gob.pe/iece/descargar?codClasificadora=...),
    así que después se puede descargar con `requests` sin necesidad de
    Selenium (ver `descargar_pdf`).

    Parameters
    ----------
    periodo_valor : str
        VALUE del <option> del combo Periodo (confirmado), ej. "202601"
        para "2026 - MARZO", "202502" para "2025 - SEPTIEMBRE", etc.
        Ver PERIODOS_DISPONIBLES más abajo para la lista completa 2012-2026.
    tipo_entidad_valor : str
        VALUE del <option> del combo Tipo de entidad (confirmado), ej. "B"
        para Banco, "S" para Seguros, "F" para Financiera, "C" para Caja
        Municipal, "R" para Caja Rural, etc. Ver TIPOS_ENTIDAD_DISPONIBLES.
        Déjalo en "" (vacío, = "SELECCIONE") para traer todas.
    headless : bool
        Si True, corre Chrome sin ventana visible.
    """
    from selenium import webdriver
    from selenium.webdriver.common.by import By
    from selenium.webdriver.support.ui import Select, WebDriverWait
    from selenium.webdriver.support import expected_conditions as EC
    from selenium.webdriver.chrome.options import Options
    from webdriver_manager.chrome import ChromeDriverManager
    from selenium.webdriver.chrome.service import Service
    from bs4 import BeautifulSoup

    url = "https://www.sbs.gob.pe/app/iece/paginas/MostrarResumenClasificaciones.aspx"

    options = Options()
    if headless:
        options.add_argument("--headless=new")
        options.add_argument("--window-size=1920,1080")
        options.add_argument(
            "--user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
        )
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")

    driver = webdriver.Chrome(service=Service(ChromeDriverManager().install()), options=options)

    try:
        driver.get(url)
        wait = WebDriverWait(driver, 20)

        # --- CONFIRMADO: name real del <select> de Periodo ---
        select_periodo_name = "ctl00$MainContent$DdlPeriodos"
        select_tipo_name = "ctl00$MainContent$DdlTiposEntidad"
        boton_consultar_name = "ctl00$MainContent$BtnConsultar"

        def valor_seleccionado(nombre):
            el = driver.find_element(By.NAME, nombre)
            return Select(el).first_selected_option.get_attribute("value")

        def elegir(nombre, valor):
            el = wait.until(EC.presence_of_element_located((By.NAME, nombre)))
            Select(el).select_by_value(valor)
            time.sleep(3)  # el combo puede recargar la pagina (postback)

        # Elegir periodo y tipo, y comprobar que ambos quedaron como se pidio
        # (un postback puede resetear el otro combo).
        for _ in range(3):
            elegir(select_periodo_name, periodo_valor)
            if tipo_entidad_valor:
                elegir(select_tipo_name, tipo_entidad_valor)
            ok_periodo = valor_seleccionado(select_periodo_name) == periodo_valor
            ok_tipo = (not tipo_entidad_valor) or valor_seleccionado(select_tipo_name) == tipo_entidad_valor
            if ok_periodo and ok_tipo:
                break
        else:
            raise RuntimeError("Los combos no quedaron con el periodo/tipo pedidos")

        # Guardar una celda de la tabla ANTERIOR: al hacer clic en Consultar la
        # pagina se recarga y esa celda deja de existir. Esperar a eso evita leer
        # la tabla vieja por error.
        previas = driver.find_elements(By.CSS_SELECTOR, "td.izquierda")
        previa = previas[0] if previas else None

        driver.find_element(By.NAME, boton_consultar_name).click()
        if previa is not None:
            wait.until(EC.staleness_of(previa))
        celda_entidad = wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, "td.izquierda")))
        time.sleep(1)

        # Confirmar que la pagina recargada muestra lo que pedimos
        if valor_seleccionado(select_periodo_name) != periodo_valor:
            raise RuntimeError(f"La pagina no mostro el periodo {periodo_valor}")
        if tipo_entidad_valor and valor_seleccionado(select_tipo_name) != tipo_entidad_valor:
            raise RuntimeError(f"La pagina no mostro el tipo {tipo_entidad_valor}")

        # Ubicar la tabla subiendo desde la celda de entidad (class="izquierda")
        celda_entidad = driver.find_element(By.CSS_SELECTOR, "td.izquierda")
        tabla_el = celda_entidad.find_element(By.XPATH, "./ancestor::table[1]")
        tabla_html = tabla_el.get_attribute("outerHTML")

        soup = BeautifulSoup(tabla_html, "html.parser")
        filas_html = soup.find_all("tr")

        # La primera fila suele ser el encabezado -> columnas = nombres de clasificadoras
        encabezados = [th.get_text(strip=True) for th in filas_html[0].find_all(["th", "td"])]

        filas = []
        for tr in filas_html[1:]:
            celdas = tr.find_all("td")
            if len(celdas) < 2:
                continue  # fila vacía, de separación, o sin datos suficientes: la saltamos
            tipo_entidad = celdas[0].get_text(strip=True)
            entidad = celdas[1].get_text(strip=True)

            # A partir de la 3ra celda, cada una corresponde a una clasificadora
            for i, celda in enumerate(celdas[2:], start=2):
                enlace = celda.find("a")
                if enlace is None:
                    continue  # sin clasificación de esa agencia para esta entidad
                clasificacion = enlace.get_text(strip=True)
                url_pdf = enlace.get("href", "")
                clasificadora = encabezados[i] if i < len(encabezados) else f"col_{i}"

                filas.append({
                    "tipo_entidad": tipo_entidad,
                    "entidad": entidad,
                    "clasificadora": clasificadora,
                    "clasificacion": clasificacion,
                    "url_pdf": url_pdf,
                    "periodo": periodo_valor,
                    "fecha_extraccion": datetime.now().strftime("%Y-%m-%d"),
                })

        df_out = pd.DataFrame(filas)
        if tipo_entidad_valor and not df_out.empty:
            esperado = TIPOS_ENTIDAD_DISPONIBLES.get(tipo_entidad_valor)
            if esperado and not (df_out["tipo_entidad"] == esperado).all():
                raise RuntimeError(f"Aparecieron tipos distintos a '{esperado}' en el periodo {periodo_valor}")
        return df_out

    finally:
        driver.quit()


# ------------------------------------------------------------------------------
# PERIODOS DISPONIBLES (confirmado desde el combo real de la web, 2012-2026)
# ------------------------------------------------------------------------------

PERIODOS_DISPONIBLES = [
    "202602", "202601", "202502", "202501", "202402", "202401",
    "202302", "202301", "202202", "202201", "202102", "202101",
    "202002", "202001", "201902", "201901", "201802", "201801",
    "201702", "201701", "201602", "201601", "201502", "201501",
    "201402", "201401", "201302", "201301", "201202", "201201",
]  # formato AAAA01 = marzo, AAAA02 = septiembre

# Confirmado desde el combo real "Tipo de entidad"
TIPOS_ENTIDAD_DISPONIBLES = {
    "": "SELECCIONE (todas)",
    "AH": "Administradora Hipotecaria",
    "G":  "Afianzadora y de Garantías",
    "B":  "Banco",
    "C":  "Caja Municipal de Ahorro y Crédito",
    "R":  "Caja Rural de Ahorro y Crédito",
    "C1": "Cooperativa de Ahorro y Crédito - Nivel 1",
    "C2": "Cooperativa de Ahorro y Crédito - Nivel 2 A",
    "C3": "Cooperativa de Ahorro y Crédito - Nivel 2 B",
    "C4": "Cooperativa de Ahorro y Crédito - Nivel 3",
    "E":  "Empresa de Créditos",
    "F":  "Financiera",
    "FO": "Fondo",
    "S":  "Seguros",
}


def scrape_historico_completo(periodos: list = None, tipo_entidad_valor: str = "",
                               headless: bool = True, pausa_entre_periodos: float = 2.0) -> pd.DataFrame:
    """
    Recorre TODOS los periodos disponibles (o los que le pases en `periodos`)
    y arma un único DataFrame con el histórico completo de clasificaciones,
    sin necesidad de ir corriendo el script periodo a periodo.

    Como cada periodo abre y cierra su propio navegador (dentro de
    scrape_tabla_clasificaciones), esto es más lento pero más robusto ante
    errores puntuales de un periodo específico.
    """
    if periodos is None:
        periodos = PERIODOS_DISPONIBLES

    partes = []
    for periodo in periodos:
        try:
            print(f"Descargando tabla del periodo {periodo}...")
            df_periodo = scrape_tabla_clasificaciones(periodo, tipo_entidad_valor, headless=headless)
            partes.append(df_periodo)
        except Exception as e:
            print(f"  -> Error en periodo {periodo}: {e}")
        time.sleep(pausa_entre_periodos)

    if not partes:
        return pd.DataFrame()

    return pd.concat(partes, ignore_index=True)


# ------------------------------------------------------------------------------
def descargar_pdf(url_pdf: str, carpeta_destino: str, nombre_archivo: str) -> str:
    """
    Descarga un PDF de clasificación usando su URL directa (confirmado que
    NO requiere sesión de navegador, solo requests). Devuelve la ruta local.
    """
    import requests

    os.makedirs(carpeta_destino, exist_ok=True)
    ruta_local = os.path.join(carpeta_destino, nombre_archivo)

    resp = requests.get(url_pdf, timeout=30)
    resp.raise_for_status()
    with open(ruta_local, "wb") as f:
        f.write(resp.content)

    return ruta_local


def descargar_todos_los_pdfs(df_tabla: pd.DataFrame, carpeta_base: str = "/home/claude/pdfs_sbs") -> pd.DataFrame:
    """
    Recorre el DataFrame producido por scrape_tabla_clasificaciones y descarga
    cada PDF, organizándolos en subcarpetas por periodo. Agrega la columna
    'ruta_pdf_local' al DataFrame devuelto.

    Nombre de archivo: {entidad}__{clasificadora}__{periodo}.pdf
    (se limpia el texto para que sea un nombre de archivo válido)
    """
    rutas = []
    for _, fila in df_tabla.iterrows():
        if not fila["url_pdf"]:
            rutas.append(None)
            continue

        nombre_limpio = re.sub(r"[^\w\-]+", "_", f"{fila['entidad']}__{fila['clasificadora']}__{fila['periodo']}")
        nombre_archivo = f"{nombre_limpio}.pdf"
        carpeta_periodo = os.path.join(carpeta_base, re.sub(r"[^\w\-]+", "_", fila["periodo"]))

        try:
            ruta_local = descargar_pdf(fila["url_pdf"], carpeta_periodo, nombre_archivo)
            rutas.append(ruta_local)
        except Exception as e:
            print(f"Error descargando {fila['entidad']} ({fila['clasificadora']}): {e}")
            rutas.append(None)

    df_tabla = df_tabla.copy()
    df_tabla["ruta_pdf_local"] = rutas
    return df_tabla


# ------------------------------------------------------------------------------
# ETAPA 2: EXTRACCIÓN DE INDICADORES DESDE LOS PDF (uno por empresa/semestre)
# ------------------------------------------------------------------------------

# Diccionario de indicadores a buscar -> regex para capturar el número que sigue
# AJUSTAR estos nombres a como aparecen exactamente en tus PDFs.
INDICADORES_REGEX = {
    "ROE":                r"ROE[^\d\-]{0,15}(-?\d+[.,]?\d*)\s*%?",
    "ROA":                r"ROA[^\d\-]{0,15}(-?\d+[.,]?\d*)\s*%?",
    "Ratio_Capital_Global": r"Ratio\s+de\s+Capital\s+Global[^\d\-]{0,15}(-?\d+[.,]?\d*)\s*%?",
    "Morosidad":          r"Morosidad[^\d\-]{0,15}(-?\d+[.,]?\d*)\s*%?",
    "Liquidez_MN":        r"Liquidez\s+(?:en\s+)?MN[^\d\-]{0,15}(-?\d+[.,]?\d*)\s*%?",
    "Liquidez_ME":        r"Liquidez\s+(?:en\s+)?ME[^\d\-]{0,15}(-?\d+[.,]?\d*)\s*%?",
}


def extraer_indicadores_pdf(pdf_path: str) -> dict:
    """
    Extrae indicadores financieros de un PDF de clasificación de riesgo
    (uno por empresa, por semestre) usando expresiones regulares sobre el
    texto plano extraído con pdfplumber.

    Devuelve un diccionario {indicador: valor_float}.
    """
    import pdfplumber

    texto_completo = ""
    with pdfplumber.open(pdf_path) as pdf:
        for pagina in pdf.pages:
            texto_pagina = pagina.extract_text() or ""
            texto_completo += "\n" + texto_pagina

    resultado = {}
    for nombre, patron in INDICADORES_REGEX.items():
        match = re.search(patron, texto_completo, flags=re.IGNORECASE)
        if match:
            valor_str = match.group(1).replace(",", ".")
            try:
                resultado[nombre] = float(valor_str)
            except ValueError:
                resultado[nombre] = None
        else:
            resultado[nombre] = None

    return resultado


def procesar_carpeta_pdfs(carpeta_pdfs: str, empresa: str, periodo: str) -> pd.DataFrame:
    """
    Procesa todos los PDFs de una carpeta (se asume 1 PDF = 1 empresa = 1 periodo,
    o puedes adaptarlo a tu convención de nombres de archivo) y devuelve
    una fila de indicadores por PDF.
    """
    filas = []
    for pdf_path in glob.glob(os.path.join(carpeta_pdfs, "*.pdf")):
        indicadores = extraer_indicadores_pdf(pdf_path)
        indicadores["empresa"] = empresa
        indicadores["periodo"] = periodo
        indicadores["archivo"] = os.path.basename(pdf_path)
        filas.append(indicadores)
    return pd.DataFrame(filas)


# ------------------------------------------------------------------------------
# ETAPA 3: ARMADO DE HISTÓRICO ACUMULADO
# ------------------------------------------------------------------------------

HISTORICO_PATH = "/home/claude/historico_riesgo.csv"  # cámbialo a donde quieras guardar


def actualizar_historico(df_nuevo: pd.DataFrame, historico_path: str = HISTORICO_PATH) -> pd.DataFrame:
    """
    Agrega df_nuevo (clasificación + indicadores de un periodo) al histórico
    acumulado guardado en disco. Como la web de la SBS no ofrece histórico,
    ESTE archivo es el que construye el histórico corrida a corrida.
    """
    if os.path.exists(historico_path):
        historico = pd.read_csv(historico_path)
        historico = pd.concat([historico, df_nuevo], ignore_index=True)
        historico = historico.drop_duplicates(subset=["empresa", "periodo"], keep="last")
    else:
        historico = df_nuevo

    historico.to_csv(historico_path, index=False)
    return historico


# ------------------------------------------------------------------------------
# ETAPA 4: PROYECCIÓN DE RIESGO (ejemplo simple)
# ------------------------------------------------------------------------------

# Escala ordinal típica de clasificación de riesgo (ajusta según tu clasificadora:
# Equilibrium, Class & Asociados, Apoyo & Asociados, Pacific Credit Rating, etc.)
ESCALA_RIESGO = {
    "AAA": 1, "AA+": 2, "AA": 3, "AA-": 4,
    "A+": 5, "A": 6, "A-": 7,
    "BBB+": 8, "BBB": 9, "BBB-": 10,
    "BB+": 11, "BB": 12, "BB-": 13,
    "B+": 14, "B": 15, "B-": 16,
    "CCC": 17, "CC": 18, "C": 19, "D": 20,
}


def proyectar_riesgo(historico: pd.DataFrame, columna_clasificacion: str = "clasificacion"):
    """
    Ejemplo simple de proyección: convierte la clasificación letra -> número
    ordinal, y ajusta una regresión con los indicadores financieros como
    variables predictoras para estimar hacia dónde se mueve el riesgo el
    próximo periodo.

    Con pocos periodos históricos (típico al inicio) esto es más bien una
    referencia de tendencia, no un modelo estadísticamente robusto. Se
    vuelve más útil a medida que acumules más semestres en el histórico.
    """
    from sklearn.linear_model import LinearRegression

    df = historico.copy()
    df["riesgo_ordinal"] = df[columna_clasificacion].map(ESCALA_RIESGO)
    df = df.dropna(subset=["riesgo_ordinal"])

    columnas_indicadores = [c for c in INDICADORES_REGEX.keys() if c in df.columns]
    df_modelo = df.dropna(subset=columnas_indicadores)

    if len(df_modelo) < 5:
        print("Advertencia: muy pocos registros históricos para un modelo confiable "
              f"({len(df_modelo)} filas). Se recomienda acumular más periodos.")

    X = df_modelo[columnas_indicadores]
    y = df_modelo["riesgo_ordinal"]

    modelo = LinearRegression()
    modelo.fit(X, y)

    df_modelo = df_modelo.copy()
    df_modelo["riesgo_proyectado"] = modelo.predict(X)

    return modelo, df_modelo


# ------------------------------------------------------------------------------
# EJEMPLO DE USO COMPLETO
# ------------------------------------------------------------------------------

if __name__ == "__main__":
    # OPCIÓN A: histórico completo automático (2012 - 2026), recomendado para
    # el primer corrido — arma de una vez toda la serie de tiempo.
    # df_tabla = scrape_historico_completo(tipo_entidad_valor="B", headless=True)  # "B" = Banco
    # df_tabla.to_csv("/home/claude/tabla_historica_completa.csv", index=False)

    # OPCIÓN B: un solo periodo puntual (más rápido si solo necesitas el último)
    # df_tabla = scrape_tabla_clasificaciones("202601", tipo_entidad_valor="B")

    # 2) Descarga automática de TODOS los PDFs de la tabla obtenida
    # df_tabla = descargar_todos_los_pdfs(df_tabla, carpeta_base="/home/claude/pdfs_sbs")

    # 3) Extracción de indicadores de cada PDF descargado
    # indicadores_filas = []
    # for _, fila in df_tabla.dropna(subset=["ruta_pdf_local"]).iterrows():
    #     ind = extraer_indicadores_pdf(fila["ruta_pdf_local"])
    #     ind.update({
    #         "entidad": fila["entidad"],
    #         "clasificadora": fila["clasificadora"],
    #         "clasificacion": fila["clasificacion"],
    #         "periodo": fila["periodo"],
    #     })
    #     indicadores_filas.append(ind)
    # df_periodo = pd.DataFrame(indicadores_filas)

    # 4) Guardar en el histórico acumulado en CSV (útil también para correr
    #    el script después con SOLO el periodo más nuevo, sin rehacer todo)
    # historico = actualizar_historico(df_periodo, historico_path="/home/claude/historico_riesgo.csv")

    # 5) Proyectar riesgo con lo acumulado hasta ahora
    # modelo, resultado = proyectar_riesgo(historico, columna_clasificacion="clasificacion")
    # print(resultado[["entidad", "periodo", "riesgo_ordinal", "riesgo_proyectado"]])

    print("Script listo. Descomenta el bloque de ejemplo y ajusta selectores/rutas.")