"""
Extrae indicadores financieros oficiales de los Excel de la SBS (2012-2025)
para Bancos, Financieras, Cajas Municipales y Cajas Rurales.

Entrada:  carpeta excel_sbs/ (archivos *_diAAAA.xls)
Salida:   indicadores_sbs_2012_2025.csv
"""

import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

CARPETA = Path("excel_sbs")
SALIDA = Path("indicadores_sbs_2012_2025.csv")


def norm(txt):
    """Minúsculas, sin tildes y espacios colapsados."""
    if pd.isna(txt):
        return ""
    s = unicodedata.normalize("NFKD", str(txt)).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"\s+", " ", s.lower()).strip()


def clasificar_indicador(label):
    """Mapea el texto de la fila de la SBS a un nombre estándar."""
    s = norm(label)
    if not s:
        return None
    if "ratio de capital global" in s:
        return "capital_global"
    if ("creditos atrasados" in s or "cartera atrasada" in s) and "creditos directos" in s:
        if "90 dias" not in s and " mn" not in s and " me" not in s and "m.n." not in s and "m.e." not in s:
            return "mora_u"
    if "provisiones" in s and ("creditos atrasados" in s or "cartera atrasada" in s):
        return "cobertura_u"
    if "utilidad neta" in s and "patrimonio" in s:
        return "roe_u"
    if "utilidad neta" in s and "activo" in s:
        return "roa_u"
    if "ratio de liquidez" in s and ("m.n" in s or " mn" in s or "moneda nacional" in s):
        return "liquidez_mn"
    if "ratio de liquidez" in s and ("m.e" in s or " me" in s or "moneda extranjera" in s):
        return "liquidez_me"
    if "gastos de operacion" in s and "margen financiero" in s:
        return "eficiencia"
    return None


def parsear_excel(ruta):
    """Lee un Excel de la SBS manejando múltiples bloques horizontales."""
    m = re.search(r"^(.*?)_[BC]-\d+_di(\d{4})\.xls$", ruta.name, re.I)
    if not m:
        return []
    tipo_entidad = m.group(1).replace("_", " ")
    anio = int(m.group(2))

    df = pd.read_excel(ruta, header=None)
    nrows, ncols = df.shape

    # Encontrar columnas donde aparece "SOLVENCIA" (inicio de cada bloque horizontal)
    bloques = []
    for r in range(min(20, nrows)):
        for c in range(ncols):
            if norm(df.iat[r, c]) == "solvencia":
                bloques.append((r, c))
    if not bloques:
        return []

    # Ordenar bloques por columna y delimitar fin de cada bloque
    bloques = sorted(set(bloques), key=lambda x: x[1])
    registros = []

    for idx, (r_solv, c_ini) in enumerate(bloques):
        c_fin = bloques[idx + 1][1] if idx + 1 < len(bloques) else ncols

        # Buscar la fila de nombres de entidades (1 a 4 filas arriba de SOLVENCIA)
        r_head = None
        for r in range(max(0, r_solv - 5), r_solv):
            non_empty = sum(1 for c in range(c_ini + 1, c_fin) if pd.notna(df.iat[r, c]) and str(df.iat[r, c]).strip())
            if non_empty >= 2:
                r_head = r
                break
        if r_head is None:
            continue

        # Mapa columna -> nombre de entidad (excluyendo filas de Total)
        entidades = {}
        for c in range(c_ini + 1, c_fin):
            val = df.iat[r_head, c]
            if pd.isna(val):
                continue
            nombre = re.sub(r"\s+", " ", str(val)).strip()
            if not nombre or norm(nombre).startswith("total"):
                continue
            entidades[c] = nombre

        # Recorrer filas de indicadores debajo de SOLVENCIA
        datos_bloque = {ent: {"tipo_entidad": tipo_entidad, "entidad": ent, "anio": anio}
                        for ent in entidades.values()}

        for r in range(r_solv + 1, nrows):
            ind_name = clasificar_indicador(df.iat[r, c_ini])
            if not ind_name:
                continue
            for c, ent in entidades.items():
                raw = df.iat[r, c]
                val = pd.to_numeric(raw, errors="coerce")
                if pd.notna(val) and ind_name not in datos_bloque[ent]:
                    datos_bloque[ent][ind_name] = float(val)

        registros.extend(datos_bloque.values())

    return registros


def main():
    archivos = sorted(CARPETA.glob("*.xls"))
    if not archivos:
        print(f"No se encontraron archivos .xls en {CARPETA.resolve()}")
        return

    filas = []
    for ruta in archivos:
        try:
            filas.extend(parsear_excel(ruta))
        except Exception as e:
            print(f"ERROR en {ruta.name}: {e}")

    out = pd.DataFrame(filas)
    out.to_csv(SALIDA, index=False)

    print(f"Guardado: {SALIDA} | Filas: {len(out)} | Entidades unicas: {out['entidad'].nunique()}")
    print(f"Anios: {out['anio'].min()} - {out['anio'].max()}")
    print("\nFilas por tipo de entidad:")
    print(out["tipo_entidad"].value_counts().to_string())
    print("\nValores NO nulos por indicador:")
    cols = ["capital_global", "mora_u", "cobertura_u", "roe_u", "roa_u", "liquidez_mn", "liquidez_me", "eficiencia"]
    for c in cols:
        if c in out.columns:
            print(f"  {c:16s}: {out[c].notna().sum():4d} / {len(out)}")
        else:
            print(f"  {c:16s}: NO ENCONTRADA")


if __name__ == "__main__":
    main()