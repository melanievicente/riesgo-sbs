import pdfplumber

archivos_y_paginas = {
    "pdfs_sbs/202601/BANK_OF_CHINA_PERU___PCR_Pacific_Credit_Rating___202601.pdf": "INDICADORES SBS",
    "pdfs_sbs/202601/BANCO_BCI__Moodys_Local_PE_Clasificadora_de_Riesgo__202601.pdf": "TABLA 1",
    "pdfs_sbs/202601/COMPARTAMOS_BANCO__JCR_Latino_America__202601.pdf": None,  # vamos a listar TODAS las páginas
}

for ruta, clave in archivos_y_paginas.items():
    print(f"\n{'='*100}\n{ruta}\n{'='*100}")
    with pdfplumber.open(ruta) as pdf:
        if clave:
            for i, pagina in enumerate(pdf.pages):
                texto = pagina.extract_text(x_tolerance=10) or ""
                if clave in texto:
                    print(f"\n--- Página {i+1} completa ---")
                    print(texto)
                    break
        else:
            # Para el caso JCR: listamos los títulos de todas las páginas para ubicar la de ratios
            for i, pagina in enumerate(pdf.pages):
                texto = pagina.extract_text(x_tolerance=10) or ""
                primera_linea = texto.split("\n")[1] if len(texto.split("\n")) > 1 else ""
                print(f"Página {i+1}: {primera_linea[:100]}")