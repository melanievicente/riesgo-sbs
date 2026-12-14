import re
import pdfplumber
import glob
import os
import pandas as pd

from parsers import parse_apoyo_asociados, parse_moodys_local, parse_pcr, parse_pcr_v2, parse_jcr


def extraer_texto_paginas(ruta_pdf, keywords_pagina_extra=None):
    """Devuelve el texto de la pagina 1, y opcionalmente el texto de la
    primera pagina que contenga alguno de los keywords dados."""
    with pdfplumber.open(ruta_pdf) as pdf:
        texto_p1 = pdf.pages[0].extract_text(x_tolerance=10) or ""
        texto_extra = None
        if keywords_pagina_extra:
            for pagina in pdf.pages:
                t = pagina.extract_text(x_tolerance=10) or ""
                if any(k in t for k in keywords_pagina_extra):
                    texto_extra = t
                    break
    return texto_p1, texto_extra


def procesar_pdf(ruta_pdf, entidad):
    """Detecta la clasificadora por el nombre del archivo y aplica el parser correcto."""
    nombre = os.path.basename(ruta_pdf)

    try:
        if "Apoyo_y_Asociados" in nombre:
            with pdfplumber.open(ruta_pdf) as pdf:
                texto = pdf.pages[0].extract_text(x_tolerance=10) or ""
            return parse_apoyo_asociados(texto, entidad)

        elif "Moodys" in nombre:
            texto_p1, texto_tabla = extraer_texto_paginas(ruta_pdf, ["Colocaciones Brutas"])
            if texto_tabla is None:
                print(f"  [AVISO] No se encontro tabla de indicadores en {nombre}")
                return []
            return parse_moodys_local(texto_p1, texto_tabla, entidad)

        elif "PCR" in nombre:
            with pdfplumber.open(ruta_pdf) as pdf:
                texto_p1 = pdf.pages[0].extract_text(x_tolerance=10) or ""
                texto_formato_v1 = None
                texto_formato_v2 = None
                for pagina in pdf.pages:
                    t = pagina.extract_text(x_tolerance=10) or ""
                    if texto_formato_v1 is None and re.search(r"dic-\d{2}\s+dic-\d{2}\s+dic-\d{2}\s+dic-\d{2}\s+dic-\d{2}", t, flags=re.IGNORECASE) and "Ratio de Capital Global" in t and "Dic-2021" not in t and "Dic-2022" not in t:
                        texto_formato_v1 = t
                    if texto_formato_v2 is None and "INDICADORES SBS" in t and "Dic-20" in t:
                        texto_formato_v2 = t
                    if texto_formato_v1 or texto_formato_v2:
                        break

            if texto_formato_v1 is not None:
                return parse_pcr(texto_p1, texto_formato_v1, entidad)
            elif texto_formato_v2 is not None:
                return parse_pcr_v2(texto_p1, texto_formato_v2, entidad)
            else:
                print(f"  [AVISO] No se encontro tabla de indicadores PCR en {nombre}")
                return []

        elif "JCR" in nombre:
            texto_p1, texto_ratios = extraer_texto_paginas(ruta_pdf, ["DATA CRITERIO SBS"])
            if texto_ratios is None:
                print(f"  [AVISO] No se encontro 'DATA CRITERIO SBS' en {nombre}")
                return []
            return parse_jcr(texto_p1, texto_ratios, entidad)

        else:
            print(f"  [AVISO] Clasificadora no reconocida para {nombre}")
            return []

    except Exception as e:
        print(f"  [ERROR] Fallo {nombre}: {e}")
        return []


def main():
    rutas = glob.glob("pdfs_sbs/**/*.pdf", recursive=True)
    print(f"Procesando {len(rutas)} PDFs...")

    todas_las_filas = []
    for ruta in rutas:
        nombre = os.path.basename(ruta)
        entidad = nombre.split("__")[0].replace("_", " ")

        filas = procesar_pdf(ruta, entidad)
        todas_las_filas.extend(filas)

    df = pd.DataFrame(todas_las_filas)
    print(f"\nTotal de filas (entidad x periodo x clasificadora): {len(df)}")
    print(f"Entidades unicas: {df['entidad'].nunique()}")
    print(f"\nDistribucion por clasificadora:")
    print(df["clasificadora"].value_counts())

    df.to_csv("dataset_riesgo_sbs_202601.csv", index=False)
    print("\nGuardado como dataset_riesgo_sbs_202601.csv")

    return df


if __name__ == "__main__":
    df = main()