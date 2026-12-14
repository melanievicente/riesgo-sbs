import re

def _num(token):
    """Convierte '5,118' -> 5118.0, '(3)' -> -3.0, '1.0%' -> 1.0"""
    if token is None:
        return None
    t = token.strip().replace(",", "").replace("%", "")
    negativo = t.startswith("(") and t.endswith(")")
    t = t.strip("()")
    try:
        val = float(t)
        return -val if negativo else val
    except ValueError:
        return None

def parse_apoyo_asociados(texto, entidad):
    """Parsea un PDF de Apoyo y Asociados (Fitch) y devuelve una lista de dicts,
    uno por cada periodo (normalmente 3 años)."""

    # 1. Periodos del encabezado de la tabla, ej: Dic-25 Dic-24 Dic-23
    periodos_match = re.search(r"(\w{3}-\d{2})\s+(\w{3}-\d{2})\s+(\w{3}-\d{2})", texto)
    if not periodos_match:
        return []
    periodos = list(periodos_match.groups())

    # 2. Indicadores financieros de la tabla
    campos = {
        "total_activos": r"Total Activos\s+([\(\-]?[\d,\.]+\)?)\s+([\(\-]?[\d,\.]+\)?)\s+([\(\-]?[\d,\.]+\)?)",
        "patrimonio":     r"Patrimonio\s+([\(\-]?[\d,\.]+\)?)\s+([\(\-]?[\d,\.]+\)?)\s+([\(\-]?[\d,\.]+\)?)",
        "resultado":      r"Resultado\s+([\(\-]?[\d,\.]+\)?)\s+([\(\-]?[\d,\.]+\)?)\s+([\(\-]?[\d,\.]+\)?)",
        "roa":            r"ROA\s*\(Prom\)\s+([\(\-]?[\d\.]+%?\)?)\s+([\(\-]?[\d\.]+%?\)?)\s+([\(\-]?[\d\.]+%?\)?)",
        "roe":            r"ROE\s*\(Prom\)\s+([\(\-]?[\d\.]+%?\)?)\s+([\(\-]?[\d\.]+%?\)?)\s+([\(\-]?[\d\.]+%?\)?)",
        "capital_global": r"Capital Global\s+([\(\-]?[\d\.]+%?\)?)\s+([\(\-]?[\d\.]+%?\)?)\s+([\(\-]?[\d\.]+%?\)?)",
    }

    valores = {}  # campo -> [v_periodo1, v_periodo2, v_periodo3]
    for campo, patron in campos.items():
        m = re.search(patron, texto)
        valores[campo] = [_num(x) for x in m.groups()] if m else [None, None, None]

    # 3. Rating (solo aplica al periodo más reciente, "Actual" y "Anterior")
    rating_match = re.search(r"Fortaleza Financiera\d?\s+([A-Za-z\+\-]+)\s+([A-Za-z\+\-]+)", texto)
    rating_actual = rating_match.group(1) if rating_match else None
    rating_anterior = rating_match.group(2) if rating_match else None

    # 4. Perspectiva (Estable / Positiva / Negativa)
    perspectiva_match = re.search(r"\n(Estable|Positiva|Negativa)\n", texto)
    perspectiva = perspectiva_match.group(1) if perspectiva_match else None

    # 5. Armamos filas en formato "long": una fila por periodo
    filas = []
    for i, periodo in enumerate(periodos):
        fila = {
            "entidad": entidad,
            "clasificadora": "Apoyo_y_Asociados",
            "periodo_dato": periodo,
            "total_activos": valores["total_activos"][i],
            "patrimonio": valores["patrimonio"][i],
            "resultado": valores["resultado"][i],
            "roa": valores["roa"][i],
            "roe": valores["roe"][i],
            "capital_global": valores["capital_global"][i],
        }
        # el rating/perspectiva solo aplica al periodo más reciente (i==0)
        if i == 0:
            fila["rating"] = rating_actual
            fila["perspectiva"] = perspectiva
        else:
            fila["rating"] = None
            fila["perspectiva"] = None
        filas.append(fila)

    return filas

def parse_moodys_local(texto_pagina1, texto_pagina_tabla, entidad):
    """Parsea un PDF de Moody's Local PE. Necesita el texto de la página 1
    (para el rating) y el texto de la página que contiene 'TABLA 1 Indicadores
    Clave' (normalmente cerca del final del PDF)."""

    # 1. Rating de "Entidad" (categoría + perspectiva), desde la página 1
    rating_match = re.search(r"Entidad\s+([A-Za-z0-9\.\-]+)\s+(Estable|Positiva|Negativa)", texto_pagina1)
    rating_actual = rating_match.group(1) if rating_match else None
    perspectiva = rating_match.group(2) if rating_match else None

    # 2. Periodos del encabezado de la tabla, ej: Dic-25 Dic-24 Dic-23 Dic-22
    periodos_match = re.search(r"(\w{3}-\d{2})\s+(\w{3}-\d{2})\s+(\w{3}-\d{2})\s+(\w{3}-\d{2})", texto_pagina_tabla)
    if not periodos_match:
        return []
    periodos = list(periodos_match.groups())
    n = len(periodos)

    # 3. Indicadores de la tabla (4 columnas cada uno)
    patron_4 = lambda etiqueta: (
        rf"{etiqueta}\s+" + r"\s+".join([r"([\(\-]?[\d,\.]+%?\)?)"] * n)
    )
    campos = {
        "colocaciones_brutas":  patron_4(r"Colocaciones Brutas \(S/ Millones\)"),
        "capital_global":       patron_4(r"Ratio de Capital Global"),
        "liquidez_mn":          patron_4(r"Ratio de Liquidez en M\.N\."),
        "liquidez_me":          patron_4(r"Ratio de Liquidez en M\.E\."),
        "cartera_problema":     patron_4(r"Cartera Problema / Colocaciones Brutas"),
        "cobertura_provisiones": patron_4(r"Provisiones / Cartera Problema"),
        "roae":                 patron_4(r"ROAE\*?"),
    }

    valores = {}
    for campo, patron in campos.items():
        m = re.search(patron, texto_pagina_tabla)
        valores[campo] = [_num(x) for x in m.groups()] if m else [None] * n

    # 4. Armamos filas "long"
    filas = []
    for i, periodo in enumerate(periodos):
        fila = {
            "entidad": entidad,
            "clasificadora": "Moodys_Local",
            "periodo_dato": periodo,
            "colocaciones_brutas": valores["colocaciones_brutas"][i],
            "capital_global": valores["capital_global"][i],
            "liquidez_mn": valores["liquidez_mn"][i],
            "liquidez_me": valores["liquidez_me"][i],
            "cartera_problema": valores["cartera_problema"][i],
            "cobertura_provisiones": valores["cobertura_provisiones"][i],
            "roae": valores["roae"][i],
            "rating": rating_actual if i == 0 else None,
            "perspectiva": perspectiva if i == 0 else None,
        }
        filas.append(fila)

    return filas
def _num_pcr(token):
    """Convierte '9.0x' -> 9.0, '-295.6%' -> -295.6, '14.5%' -> 14.5"""
    if token is None:
        return None
    t = token.strip().replace("%", "").replace("x", "")
    try:
        return float(t)
    except ValueError:
        return None


def parse_pcr(texto_pagina1, texto_pagina_anexo, entidad):
    """Parsea un PDF de PCR (Pacific Credit Rating) usando la tabla anexa
    de indicadores (5 años) que suele estar cerca del final del PDF."""

    # 1. Periodos del encabezado, ej: dic-21 dic-22 dic-23 dic-24 dic-25
    periodos_match = re.search(
        r"(dic-\d{2})\s+(dic-\d{2})\s+(dic-\d{2})\s+(dic-\d{2})\s+(dic-\d{2})",
        texto_pagina_anexo, flags=re.IGNORECASE
    )
    if not periodos_match:
        return []
    periodos = list(periodos_match.groups())
    n = len(periodos)

    valor_patron = r"(-?\d+\.?\d*%?x?)"
    def patron_linea(etiqueta):
        # ^etiqueta (+ sufijo opcional "- eje izq./der.") seguido de exactamente
        # n valores y fin de línea (así evitamos matchear la fila "(Sector)")
        valores = r"\s+".join([valor_patron] * n)
        return rf"^{etiqueta}(?:\s*-\s*eje\s*(?:izq|der)\.?)?\s+{valores}\s*$"

    campos = {
        "cartera_atrasada":       r"Cartera Atrasada / Créditos Directos",
        "cartera_alto_riesgo":    r"Cartera de Alto Riesgo / Créditos Directos",
        "cartera_pesada":         r"Cartera Pesada / Créditos Directos",
        "provisiones_atrasada":   r"Provisiones / Cartera Atrasada",
        "liquidez_mn":            r"Ratio de Liquidez MN",
        "liquidez_me":            r"Ratio de Liquidez ME",
        "capital_global":         r"Ratio de Capital Global",
        "endeudamiento_patrimonial": r"Endeudamiento Patrimonial \(veces\)",
        "roae":                   r"ROAE 12M",
        "roaa":                   r"ROAA 12M",
    }

    valores = {}
    for campo, etiqueta in campos.items():
        m = re.search(patron_linea(etiqueta), texto_pagina_anexo, flags=re.MULTILINE)
        valores[campo] = [_num_pcr(x) for x in m.groups()] if m else [None] * n

    # 2. Rating (best-effort: el layout de 2 columnas en la página 1 se mezcla al extraer texto)
    rating_match = re.search(r"Fortaleza Financiera\s+Racionalidad\s*\n(\S+)", texto_pagina1)
    rating_actual = rating_match.group(1) if rating_match else None

    # 3. Armamos filas "long"
    filas = []
    for i, periodo in enumerate(periodos):
        fila = {"entidad": entidad, "clasificadora": "PCR", "periodo_dato": periodo}
        for campo in campos:
            fila[campo] = valores[campo][i]
        fila["rating"] = rating_actual if i == n - 1 else None  # el último periodo (dic-25) es el más reciente
        filas.append(fila)

    return filas

def parse_jcr(texto_pagina1, texto_pagina_ratios, entidad):
    """Parsea un PDF de JCR Latino América usando la página 'DATA CRITERIO SBS'
    (ratios ya limpios, sin % ni x) que suele estar cerca del final del PDF."""

    # 1. Periodos del encabezado, ej: Dic-21 Dic-22 Dic-23 Dic-24 Dic-25
    periodos_match = re.search(
        r"(Dic-\d{2})\s+(Dic-\d{2})\s+(Dic-\d{2})\s+(Dic-\d{2})\s+(Dic-\d{2})",
        texto_pagina_ratios
    )
    if not periodos_match:
        return []
    periodos = list(periodos_match.groups())
    n = len(periodos)

    valor_patron = r"(-?\d+\.?\d*)"
    def patron_linea(etiqueta):
        valores = r"\s+".join([valor_patron] * n)
        return rf"{etiqueta}\s+{valores}"

    campos = {
        "liquidez_mn":              r"Ratio de Liquidez MN",
        "liquidez_me":              r"Ratio de Liquidez ME",
        "capital_global":           r"Ratio de Capital Global",
        "endeudamiento_patrimonial": r"Endeudamiento Patrimonial \(1\)",
        "cartera_atrasada":         r"Cartera Atrasada \(CA\)",
        "cartera_alto_riesgo":      r"Cartera de Alto Riesgo \(CAR\) \(3\)",
        "cartera_pesada":           r"Cartera Pesada \(CP\) \(4\)",
        "cobertura_ca":             r"Cobertura CA(?!R)",
        "roae":                     r"ROAE \(SBS\)",
        "roaa":                     r"ROAA \(SBS\)",
    }

    valores = {}
    for campo, etiqueta in campos.items():
        m = re.search(patron_linea(etiqueta), texto_pagina_ratios)
        valores[campo] = [float(x) for x in m.groups()] if m else [None] * n

    # 2. Rating actual: ancla en "Rating Actual...Anterior...Fortaleza" (única
    # aparición, justo antes de los valores reales de la tabla)
    rating_match = re.search(
        r"Rating\s+Actual.*?Anterior.*?Fortaleza\s*\n?(\S+)\s+(\S+)",
        texto_pagina1, flags=re.DOTALL
    )
    rating_actual = rating_match.group(1) if rating_match else None

    # 3. Perspectiva
    perspectiva_match = re.search(r"Perspectiva\s+(Estable|Positiva|Negativa)", texto_pagina1)
    perspectiva = perspectiva_match.group(1) if perspectiva_match else None

    # 4. Armamos filas "long"
    filas = []
    for i, periodo in enumerate(periodos):
        fila = {"entidad": entidad, "clasificadora": "JCR", "periodo_dato": periodo}
        for campo in campos:
            fila[campo] = valores[campo][i]
        if i == n - 1:  # Dic-25 = periodo más reciente
            fila["rating"] = rating_actual
            fila["perspectiva"] = perspectiva
        else:
            fila["rating"] = None
            fila["perspectiva"] = None
        filas.append(fila)

    return filas

def parse_pcr_v2(texto_pagina1, texto_pagina_indicadores, entidad):
    """Variante de PCR en MAYÚSCULAS con años de 4 dígitos (ej. Dic-2021)
    y una fila de comparación sectorial '(Total BM)' tras cada indicador."""

    periodos_match = re.search(
        r"(Dic-\d{4})\s+(Dic-\d{4})\s+(Dic-\d{4})\s+(Dic-\d{4})\s+(Dic-\d{4})",
        texto_pagina_indicadores
    )
    if not periodos_match:
        return []
    periodos = list(periodos_match.groups())
    n = len(periodos)

    valor_patron = r"(-?\d+\.?\d*)%?"
    def patron_linea(etiqueta):
        valores = r"\s+".join([valor_patron] * n)
        return rf"^{etiqueta}\s+{valores}\s*$"

    campos = {
        "cartera_atrasada":          r"CARTERA ATRASADA / CRÉDITOS DIRECTOS",
        "cartera_alto_riesgo":       r"CARTERA ALTO RIESGO / CRÉDITOS DIRECTOS",
        "cartera_pesada":            r"CARTERA PESADA",
        "provisiones_atrasada":      r"PROVISIONES / CARTERA ATRASADA",
        "liquidez_mn":               r"RATIO DE LIQUIDEZ MN \(SBS\)",
        "liquidez_me":               r"RATIO DE LIQUIDEZ ME \(SBS\)",
        "capital_global":            r"RATIO DE CAPITAL GLOBAL",
        "endeudamiento_patrimonial": r"ENDEUDAMIENTO PATRIMONIAL \(VECES\)",
        "roe": r"ROE",
        "roa": r"ROA",
    }

    valores = {}
    for campo, etiqueta in campos.items():
        m = re.search(patron_linea(etiqueta), texto_pagina_indicadores, flags=re.MULTILINE)
        valores[campo] = [_num_pcr(x) for x in m.groups()] if m else [None] * n

    rating_match = re.search(r"Fortaleza Financiera:?\s*\n?(\S+)", texto_pagina1)
    rating_actual = rating_match.group(1) if rating_match else None

    filas = []
    for i, periodo in enumerate(periodos):
        fila = {"entidad": entidad, "clasificadora": "PCR", "periodo_dato": periodo}
        for campo in campos:
            fila[campo] = valores[campo][i]
        fila["rating"] = rating_actual if i == n - 1 else None
        filas.append(fila)

    return filas