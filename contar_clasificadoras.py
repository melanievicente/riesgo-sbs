from pathlib import Path
import pandas as pd
import re

carpeta = Path("pdfs_sbs/202601")  # ajusta si tu subcarpeta de periodo es otra

archivos = list(carpeta.glob("*.pdf"))
print(f"Total de PDFs encontrados: {len(archivos)}")

registros = []
for archivo in archivos:
    match = re.match(r"(.+?)__(.+)__(\d+)\.pdf", archivo.name)
    if match:
        entidad, clasificadora, periodo = match.groups()
        registros.append({"entidad": entidad, "clasificadora": clasificadora, "periodo": periodo, "archivo": str(archivo)})
    else:
        print(f"No se pudo parsear el nombre: {archivo.name}")

df_pdfs = pd.DataFrame(registros)
print(df_pdfs["clasificadora"].value_counts())

# lo guardamos para no tener que rehacer esto cada vez
df_pdfs.to_csv("pdfs_sbs_202601_index.csv", index=False)
print("Guardado como pdfs_sbs_202601_index.csv")