from riesgo_financiero_pipeline import scrape_tabla_clasificaciones, descargar_todos_los_pdfs
df = scrape_tabla_clasificaciones("202601", tipo_entidad_valor="B", headless=False) 
print(df.head(10)) 
print(len(df), "filas encontradas")
print(df[["entidad", "clasificadora", "clasificacion", "url_pdf"]].head(10)) 
df_con_pdfs = descargar_todos_los_pdfs(df, carpeta_base="pdfs_sbs") 
print(df_con_pdfs[["entidad", "ruta_pdf_local"]].head(10))