import pdfplumber
from parsers import parse_jcr

ruta = "pdfs_sbs/202601/ALFIN_BANCO__JCR_Latino_America__202601.pdf"

with pdfplumber.open(ruta) as pdf:
    texto_p1 = pdf.pages[0].extract_text(x_tolerance=10)
    texto_ratios = None
    for pagina in pdf.pages:
        t = pagina.extract_text(x_tolerance=10) or ""
        if "DATA CRITERIO SBS" in t:
            texto_ratios = t
            break

if texto_ratios is None:
    print("No se encontró la página 'DATA CRITERIO SBS'")
else:
    filas = parse_jcr(texto_p1, texto_ratios, entidad="ALFIN BANCO")
    for f in filas:
        print(f)