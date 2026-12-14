# Panel de Riesgo Financiero SBS – Perú

Proyecto del curso Sistemas Inteligentes — UNMSM.

## 1. Requisitos e instalación

Se recomienda Python 3.11 de 64 bits. Para actualizar las fuentes en línea se necesita conexión a Internet y Google Chrome instalado. Extraiga el ZIP completo y abra PowerShell en la carpeta `riesgo_sbs` (donde está `app.py`).

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

No es necesario activar el entorno virtual. En Linux/macOS use `python3 -m venv .venv` y sustituya `.\.venv\Scripts\python.exe` por `.venv/bin/python` en los comandos.

## 2. Ejecutar el dashboard con los resultados entregados

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Abra http://localhost:8501 si el navegador no se abre automáticamente. Para detener el servidor presione Ctrl+C. El ZIP contiene los CSV y gráficos necesarios; no es obligatorio volver a descargar ni entrenar para consultar el panel.

## 3. Reproducir el procesamiento y entrenamiento

Desde la misma carpeta, ejecute en orden (cada comando debe terminar antes del siguiente):

```powershell
.\.venv\Scripts\python.exe procesar_sbs_excel.py
.\.venv\Scripts\python.exe construir_panel.py
.\.venv\Scripts\python.exe modelos_clasificacion.py
.\.venv\Scripts\python.exe predecir_letras_y_graficos.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```

| Etapa | Entrada | Resultado |
|---|---|---|
| Indicadores | 56 Excel de `excel_sbs/`, 2012–2025 | `indicadores_sbs_2012_2025.csv` |
| Panel de notas | `letras_historicas.csv` | `panel_letras_largo.csv`, `panel_letras_ancho.csv` |
| Dirección de cambio | Panel e indicadores | `resultados_modelos.csv`, `matrices_confusion.csv`, `proyeccion_cambio_2027.csv` |
| Clasificación ordinal | Panel e indicadores | `resultados_13_escalones.csv`, `verificacion_actual_letras.csv`, `proyeccion_letras_2027.csv`, cuatro PNG en `graficos/` |

Los scripts de modelado incluyen entrenamiento y evaluación temporal. El primero estudia la dirección del cambio; el segundo compara Ridge, Random Forest, LightGBM y MLP frente a Persistencia en 13 escalones. Instale LightGBM para evitar que se utilice el sustituto de scikit-learn. Los índices de cambio no son probabilidades calibradas.

## 4. Actualizar o extraer las fuentes oficiales (opcional)

Conserve una copia del ZIP original antes de actualizar: las fuentes en línea pueden cambiar.

```powershell
.\.venv\Scripts\python.exe excel_sbs/descargar_sbs.py
.\.venv\Scripts\python.exe letras_historicas.py
```

El primer script omite Excel existentes de más de 1000 bytes; el segundo continúa a partir de los pares tipo-periodo ya guardados. Para una extracción desde cero, trabaje en una copia y retire los Excel y `letras_historicas.csv` existentes antes de ejecutar. Revise los fallos que imprimen los scripts y reintente si es necesario. Después repita la sección 3. La descarga histórica depende de la disponibilidad y estructura del portal SBS y de Chrome.

`riesgo_financiero_pipeline.py` contiene funciones auxiliares utilizadas por `letras_historicas.py`; no es necesario ejecutarlo directamente. `armar_dataset.py`, `limpiar_y_modelar.py` y los demás scripts exploratorios no son requisitos del flujo principal del dashboard.

## 5. Comprobación de resultados

- En Desempeño de modelos, revise el acierto exacto, dentro de un escalón y Macro-F1 de dirección.
- En Verificación, contraste el corte septiembre de 2026: los resultados entregados reportan 40 de 44 coincidencias exactas y 44 dentro de un escalón.
- En Predicciones 2027, revise las notas proyectadas; en Riesgo de desaparición, revise las señales de alerta.
- Compruebe que los cuatro gráficos y los CSV de la tabla se hayan generado. Las versiones de bibliotecas y cambios en las fuentes pueden modificar resultados.

## 6. Solución de problemas

- `ModuleNotFoundError`: repita la instalación usando el mismo intérprete del entorno virtual.
- `FileNotFoundError`: confirme que está en la carpeta raíz y que extrajo todos los archivos.
- Error de Chrome o Selenium: compruebe Chrome, conexión y acceso al portal; para reproducir el entrenamiento use los datos incluidos sin actualizar fuentes.
- Si el puerto 8501 está ocupado, agregue `--server.port 8502` al comando de Streamlit.

## 7. Alcance de reproducibilidad

El paquete incluye código y datos históricos, con dependencias mínimas declaradas. La guía se basa en la inspección de los scripts; no certifica una ejecución integral en un entorno limpio ni la disponibilidad actual de la SBS. Las alertas son experimentales y no constituyen calificaciones oficiales.
