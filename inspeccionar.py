import pdfplumber
import glob

rutas = glob.glob("pdfs_sbs/**/*.pdf", recursive=True)
ruta = [r for r in rutas if "BANCOM" in r and "PCR" in r][0]

with pdfplumber.open(ruta) as pdf:
    print(f"Total páginas: {len(pdf.pages)}")
    for i, pagina in enumerate(pdf.pages):
        texto = pagina.extract_text(x_tolerance=10) or ""
        if any(p in texto for p in ["INDICADORES", "Indicadores", "Ratio de Capital", "ROE", "ROA"]):
            print(f"\n--- Página {i+1} completa ---")
            print(texto)