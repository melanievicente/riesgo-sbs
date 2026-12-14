"""
Descarga las clasificaciones de riesgo de la SBS para los 4 tipos de entidad
(Banco, Financiera, Caja Municipal, Caja Rural) en todos los periodos disponibles
(2012-2026) y las guarda en UN solo archivo: letras_historicas.csv

- Guarda el avance despues de cada (tipo, periodo). Si se corta (internet, navegador),
  vuelve a ejecutar el script y continua donde quedo.
- Los fallos se muestran al final para repetirlos.

Ejecutar:  python letras_historicas.py
"""

import time
from pathlib import Path

import pandas as pd

from riesgo_financiero_pipeline import PERIODOS_DISPONIBLES, scrape_tabla_clasificaciones

SALIDA = Path("letras_historicas.csv")
HEADLESS = True            # False si quieres ver el navegador
PAUSA = 2.0                # segundos entre consultas

# codigo del combo de la SBS -> nombre que se guarda en la columna tipo_entidad
TIPOS = {"B": "Banco", "F": "Financiera", "C": "Caja Municipal", "R": "Caja Rural"}

# Marzo (AAAA01) es lo que usa el modelo; septiembre (AAAA02) se baja tambien por completitud.
# Excluye el periodo 202602 si todavia no esta publicado.
PERIODOS = list(PERIODOS_DISPONIBLES)

if SALIDA.exists():
    historico = pd.read_csv(SALIDA, dtype={"periodo": str})
else:
    historico = pd.DataFrame()

ya_hechos = set()
if not historico.empty:
    ya_hechos = set(zip(historico["tipo_codigo"], historico["periodo"]))

fallos = []
for codigo, nombre in TIPOS.items():
    for periodo in PERIODOS:
        if (codigo, periodo) in ya_hechos:
            continue
        try:
            print(f"[{nombre}] periodo {periodo} ...")
            df = scrape_tabla_clasificaciones(periodo, codigo, headless=HEADLESS)
            if df is None or df.empty:
                print("   (sin filas)")
                df = pd.DataFrame(columns=["tipo_entidad", "entidad", "clasificadora",
                                           "clasificacion", "url_pdf", "periodo"])
            df = df.copy()
            df["tipo_entidad"] = nombre           # etiqueta uniforme
            df["tipo_codigo"] = codigo
            df["periodo"] = periodo
            df["fecha_extraccion"] = pd.Timestamp.today().strftime("%Y-%m-%d")
            historico = pd.concat([historico, df], ignore_index=True)
            historico.to_csv(SALIDA, index=False)  # guarda el avance
            ya_hechos.add((codigo, periodo))
        except Exception as e:
            print(f"   ERROR: {e}")
            fallos.append((nombre, periodo))
        time.sleep(PAUSA)

print("\nResumen (filas por tipo):")
if not historico.empty:
    print(historico.groupby("tipo_entidad").agg(
        entidades=("entidad", "nunique"), filas=("entidad", "size"),
        desde=("periodo", "min"), hasta=("periodo", "max")).to_string())
if fallos:
    print("\nFallaron (vuelve a ejecutar el script para reintentar):")
    for t, p in fallos:
        print(f"  {t} - {p}")
print(f"\nGuardado en {SALIDA}")