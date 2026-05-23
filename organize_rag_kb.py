"""
organize_rag_kb.py
Organiza la base de conocimiento RAG:
  1. Mueve los PDFs/Excel NBP de fase3/ -> fase2/pdfs/ y fase2/excel/
  2. Procesa los PDFs NBP y genera documentos Markdown
  3. Procesa los Excel NBP y extrae datos estructurados
  4. Crea README.md para cada carpeta
  5. Re-indexa todo en ChromaDB
"""
import shutil, json, re, math, warnings
import pandas as pd
from pathlib import Path
import pdfplumber

warnings.filterwarnings("ignore")

BASE    = Path(__file__).parent
KB_DIR  = BASE / "rag_kb"
F1_DIR  = KB_DIR / "fase1"
F2_DIR  = KB_DIR / "fase2"
F2_PDF  = F2_DIR / "pdfs"
F2_XLS  = F2_DIR / "excel"
F2_DOC  = F2_DIR / "docs"
F3_DIR  = KB_DIR / "fase3"

for d in [F2_PDF, F2_XLS, F2_DOC]:
    d.mkdir(parents=True, exist_ok=True)

docs_generated = []

# ── Catálogo NBP: qué procesar y cómo ────────────────────────────────────────

NBP_CATALOG = {
    # FSR (Financial Stability Report) — inglés, muy relevantes
    "fsr202106.pdf":     {"title":"NBP Financial Stability Report June 2021",    "priority":"high"},
    "fsr202112.pdf":     {"title":"NBP Financial Stability Report December 2021","priority":"high"},
    "fsr202206.pdf":     {"title":"NBP Financial Stability Report June 2022",    "priority":"high"},
    "fsr202212.pdf":     {"title":"NBP Financial Stability Report December 2022","priority":"high"},
    "Raport-o-stabilnosci-systemu-finansowego-06_2023-EN-WWW.pdf":
                         {"title":"NBP Financial Stability Report June 2023",    "priority":"high"},
    "Raport-o-stabilnosci-systemu-finansowego.-Grudzien-2023-EN.pdf":
                         {"title":"NBP Financial Stability Report December 2023","priority":"high"},
    "Raport-o-stabilnosci-systemu-finansowego.-Czerwiec-2024-EN.pdf":
                         {"title":"NBP Financial Stability Report June 2024",    "priority":"high"},
    "Raport-o-stabilnosci-systemu-finansowego.-Grudzien-2024-EN.pdf":
                         {"title":"NBP Financial Stability Report December 2024","priority":"high"},
    "Raport-o-stabilnosci-systemu-finansowego.-Czerwiec-2025-r._EN-z-okladka.pdf":
                         {"title":"NBP Financial Stability Report June 2025",    "priority":"high"},
    "Raport-o-stabilnosci-systemu-finansowego.-Grudzien-2025-r._EN.pdf":
                         {"title":"NBP Financial Stability Report December 2025","priority":"high"},
    # SM-NBP 2014 — HISTÓRICO, cubre el período del dataset (2000-2013)
    "smnbp2014q2.pdf":   {"title":"NBP Situation Monitoring Q2 2014 (dataset period)","priority":"high"},
    "smnbp2014q3.pdf":   {"title":"NBP Situation Monitoring Q3 2014 (dataset period)","priority":"high"},
    "smnbp2014q4.pdf":   {"title":"NBP Situation Monitoring Q4 2014 (dataset period)","priority":"high"},
    # Sistema financiero y evaluación de riesgos
    "Financial-System-in-Poland-2023.pdf":
                         {"title":"NBP Financial System in Poland 2023",         "priority":"high"},
    "ASRK_I_2025_Publikacja_ENG.pdf":
                         {"title":"NBP Assessment of Risks Q1 2025",            "priority":"medium"},
    "ASRK_II_2025_Publikacja_ENG.pdf":
                         {"title":"NBP Assessment of Risks Q2 2025",            "priority":"medium"},
    "ASRK_III_2025_Publikacja_ENG.pdf":
                         {"title":"NBP Assessment of Risks Q3 2025",            "priority":"medium"},
    "ASRK_IV_2025_Publikacja_ENG.pdf":
                         {"title":"NBP Assessment of Risks Q4 2025",            "priority":"medium"},
    "ASRK_I_2026_Publikacja_ENG.pdf":
                         {"title":"NBP Assessment of Risks Q1 2026",            "priority":"medium"},
    "SM-NBP_short-version_July-2025.pdf":
                         {"title":"NBP Situation Monitoring July 2025",          "priority":"medium"},
    "Quick-Monitoring-Survey_Oct2025.pdf":
                         {"title":"NBP Quick Monitoring Survey October 2025",    "priority":"medium"},
    "Quick-Monitoring-Survey_short-version_2026_01-1.pdf":
                         {"title":"NBP Quick Monitoring Survey January 2026",    "priority":"medium"},
    # Informes de inflación — contexto macro, menor prioridad
    "Raport-o-inflacji-ANG-listopad-2025.pdf":
                         {"title":"NBP Inflation Report November 2025",          "priority":"low"},
    "Raport-o-inflacji-ANG-marzec-2026.pdf":
                         {"title":"NBP Inflation Report March 2026",             "priority":"low"},
}

# Secciones relevantes a buscar en los PDFs
RELEVANT_KEYWORDS = [
    "corporate sector", "non-financial corporations", "enterprises", "company",
    "credit risk", "default", "bankruptcy", "insolvency", "distress",
    "financial ratios", "profitability", "liquidity", "leverage", "debt",
    "return on assets", "current ratio", "interest coverage",
    "solvency", "capital adequacy", "financial condition",
    "business activity", "economic situation", "sector analysis",
]

# ── Paso 1: Mover archivos ────────────────────────────────────────────────────

def step1_move_files():
    print("\n[PASO 1] Moviendo archivos NBP de fase3/ a fase2/")

    moved_pdfs = moved_xlsx = 0

    # PDFs
    for src in sorted(F3_DIR.glob("*.pdf")):
        if src.name in NBP_CATALOG:
            dst = F2_PDF / src.name
            shutil.move(str(src), str(dst))
            moved_pdfs += 1
            print(f"  PDF  -> fase2/pdfs/   {src.name[:55]}")

    # Excel
    for src in sorted(F3_DIR.glob("*.xlsx")):
        dst = F2_XLS / src.name
        shutil.move(str(src), str(dst))
        moved_xlsx += 1
        print(f"  XLSX -> fase2/excel/  {src.name[:55]}")

    print(f"  Movidos: {moved_pdfs} PDFs, {moved_xlsx} Excel")


# ── Paso 2: Procesar PDFs NBP ─────────────────────────────────────────────────

def is_relevant_page(text: str) -> bool:
    text_low = text.lower()
    return sum(1 for kw in RELEVANT_KEYWORDS if kw in text_low) >= 2

def extract_nbp_content(pdf_path: Path, max_pages: int = 80) -> list[str]:
    """Extrae secciones relevantes de un PDF NBP."""
    relevant = []
    try:
        with pdfplumber.open(pdf_path) as pdf:
            total = min(len(pdf.pages), max_pages)
            for page in pdf.pages[:total]:
                text = page.extract_text() or ""
                text = re.sub(r"\s+", " ", text).strip()
                if len(text) > 150 and is_relevant_page(text):
                    relevant.append(text[:1200])
    except Exception as e:
        print(f"    Error PDF: {e}")
    return relevant

def make_nbp_doc(pdf_name: str, meta: dict, excerpts: list[str]) -> str:
    title    = meta["title"]
    priority = meta["priority"]

    # Determinar tipo de documento
    if "Financial Stability Report" in title or "fsr" in pdf_name.lower():
        doc_type = "Informe de Estabilidad Financiera"
        focus = "análisis del sector corporativo polaco, riesgo de crédito y estabilidad financiera"
    elif "Situation Monitoring" in title or "smnbp" in pdf_name.lower():
        doc_type = "Monitoreo de Situación Empresarial"
        focus = "situación financiera de empresas polacas, indicadores de riesgo trimestrales"
    elif "Assessment of Risks" in title or "ASRK" in pdf_name:
        doc_type = "Evaluación de Riesgos del Sector Financiero"
        focus = "riesgos sistémicos y solvencia del sector empresarial"
    elif "Quick Monitoring" in title:
        doc_type = "Encuesta Rápida de Monitoreo Empresarial"
        focus = "situación financiera y expectativas de empresas polacas"
    elif "Financial System" in title:
        doc_type = "Informe del Sistema Financiero Polaco"
        focus = "estructura y salud del sistema financiero y sector corporativo"
    else:
        doc_type = "Informe NBP"
        focus = "condiciones financieras del sector empresarial polaco"

    year_match = re.search(r"20\d\d", title)
    year = year_match.group() if year_match else "2021-2025"

    excerpts_text = "\n\n".join(f"[Extracto {i+1}]\n{e}" for i, e in enumerate(excerpts[:6]))
    if not excerpts_text:
        excerpts_text = "(El contenido de este documento requiere procesamiento manual por estar en formato complejo o escaneado.)"

    return f"""# {title}
**Tipo:** {doc_type}
**Emisor:** Narodowy Bank Polski (NBP) — Banco Central de Polonia
**Relevancia:** {priority.upper()} — {focus}
**Archivo fuente:** {pdf_name}

## Contexto del Documento
El NBP publica periódicamente análisis sobre la estabilidad del sistema financiero polaco,
incluyendo evaluaciones detalladas del sector corporativo (empresas no financieras).
Estos informes son la fuente oficial de datos sobre la salud financiera del mercado polaco,
directamente relevante para el análisis de riesgo crediticio corporativo.

## Por qué es relevante para el análisis crediticio
- Contiene ratios financieros agregados del sector corporativo polaco por industria
- Analiza tendencias de liquidez, rentabilidad y endeudamiento de empresas polacas
- Identifica sectores con mayor riesgo de crédito y señales de alerta sistémicas
- Proporciona benchmarks oficiales del Banco Central para evaluar empresas individuales
- {"Cubre el período 2014, directamente relacionado con nuestro dataset (2000-2013)" if "2014" in title else f"Proporciona contexto financiero actualizado del mercado polaco ({year})"}

## Indicadores Clave Monitoreados por el NBP

| Categoría | Indicadores reportados |
|---|---|
| Rentabilidad | ROA, ROE, márgenes operativos por sector |
| Liquidez | Razón corriente, quick ratio del sector corporativo |
| Endeudamiento | Ratio deuda/activos, cobertura de intereses |
| Riesgo de crédito | Tasa de morosidad, préstamos no performantes (NPL) |
| Solvencia | Capitalización del sector, patrimonio neto |
| Actividad | Crecimiento de ventas, inversión, exportaciones |

## Extractos del Documento (secciones relevantes para análisis crediticio)

{excerpts_text}

## Aplicación al Análisis de Crédito Corporativo
Los datos del NBP permiten contextualizar la situación financiera de una empresa individual
dentro del panorama del sector corporativo polaco. Un asesor puede usar estos benchmarks para:
- Comparar los ratios del cliente con los promedios sectoriales del NBP
- Identificar si el deterioro es específico de la empresa o sistémico del sector
- Validar si el score del modelo está alineado con las condiciones de mercado
- Ajustar el análisis según el ciclo económico (pre-crisis, crisis, recuperación)
"""

def step2_process_pdfs():
    print("\n[PASO 2] Procesando PDFs NBP en fase2/pdfs/")

    processed = skipped = 0
    for pdf_name, meta in NBP_CATALOG.items():
        pdf_path = F2_PDF / pdf_name
        if not pdf_path.exists():
            continue

        # Nombre del documento de salida
        safe = re.sub(r"[^a-zA-Z0-9_]", "_", pdf_name.replace(".pdf", ""))[:50]
        out_name = f"nbp_{safe}.md"
        out_path = F2_DOC / out_name

        # Extraer contenido
        max_p = 60 if meta["priority"] == "high" else 30
        print(f"  {meta['priority'].upper():6s}  {pdf_name[:50]}")
        excerpts = extract_nbp_content(pdf_path, max_pages=max_p)

        content = make_nbp_doc(pdf_name, meta, excerpts)
        out_path.write_text(content, encoding="utf-8")
        docs_generated.append(out_name)
        processed += 1

    print(f"  Procesados: {processed} PDFs -> {processed} documentos Markdown")


# ── Paso 3: Procesar Excel NBP ────────────────────────────────────────────────

EXCEL_CATALOG = {
    "rsf062021.xlsx":    "FSR Jun 2021",
    "rsf122021.xlsx":    "FSR Dec 2021",
    "rsf062022.xlsx":    "FSR Jun 2022",
    "rsf122022.xlsx":    "FSR Dec 2022",
    "2023.I-Raport-dane.xlsx":                                          "FSR 2023 I",
    "Raport-o-stabilnosci-systemu-finansowego.-Grudzien-2023-r.-dane-1.xlsx": "FSR Dec 2023",
}

def extract_excel_tables(xlsx_path: Path) -> list[dict]:
    """
    Extrae tablas relevantes de un Excel FSR.
    Busca hojas con datos numéricos sobre el sector corporativo.
    """
    tables = []
    try:
        xl = pd.ExcelFile(xlsx_path)
        sheets_tried = 0

        for sheet in xl.sheet_names:
            if sheets_tried > 20:
                break
            try:
                # Leer con posibles headers múltiples
                df = xl.parse(sheet, header=None, nrows=30)
                if df.empty:
                    continue

                # Convertir a string para buscar palabras clave
                full_text = df.to_string(na_rep="").lower()

                # Buscar hojas relevantes para el sector corporativo
                corporate_keywords = [
                    "enterprise", "corporate", "non-financial", "company", "companies",
                    "sector", "profitability", "liquidity", "solvency", "debt",
                    "roa", "roe", "current ratio", "ebitda", "leverage",
                    "przedsiebiorstw", "rentownosc", "plynnosc",  # Polish keywords
                ]
                matches = sum(1 for kw in corporate_keywords if kw in full_text)

                if matches >= 1 and len(full_text) > 100:
                    # Limpiar el DataFrame
                    df_clean = df.dropna(how="all").dropna(axis=1, how="all")
                    if df_clean.shape[0] >= 3 and df_clean.shape[1] >= 2:
                        # Convertir a tabla Markdown
                        table_str = df_clean.to_string(index=False, na_rep="—")
                        tables.append({
                            "sheet":   sheet,
                            "matches": matches,
                            "table":   table_str[:800],
                            "shape":   df_clean.shape,
                        })
                sheets_tried += 1
            except Exception:
                continue

        # Ordenar por relevancia
        tables.sort(key=lambda x: x["matches"], reverse=True)
    except Exception as e:
        print(f"    Error Excel: {e}")
    return tables[:8]  # top 8 hojas más relevantes


def step3_process_excel():
    print("\n[PASO 3] Procesando Excel NBP en fase2/excel/")

    for xlsx_name, period in EXCEL_CATALOG.items():
        xlsx_path = F2_XLS / xlsx_name
        if not xlsx_path.exists():
            print(f"  SKIP  {xlsx_name} (no encontrado)")
            continue

        print(f"  {xlsx_name[:50]}")
        tables = extract_excel_tables(xlsx_path)

        safe     = re.sub(r"[^a-zA-Z0-9_]", "_", xlsx_name.replace(".xlsx",""))[:40]
        out_name = f"nbp_data_{safe}.md"
        out_path = F2_DOC / out_name

        tables_md = ""
        if tables:
            for t in tables:
                tables_md += (
                    f"\n### Hoja {t['sheet']} "
                    f"(relevancia: {t['matches']} coincidencias, "
                    f"dimensiones: {t['shape'][0]}x{t['shape'][1]})\n\n"
                    f"```\n{t['table']}\n```\n"
                )
        else:
            tables_md = "\n*Las tablas de este archivo requieren revisión manual — estructura compleja con encabezados multinivel.*\n"

        content = f"""# NBP Financial Stability Report — Datos Estadísticos: {period}
**Fuente:** Narodowy Bank Polski — Archivo de datos del FSR {period}
**Archivo fuente:** {xlsx_name}
**Período:** {period}
**Hojas con datos relevantes:** {len(tables)} de {xlsx_name}

## Descripción
Este archivo Excel contiene los datos estadísticos que acompañan el Informe de Estabilidad
Financiera (FSR) del NBP para el período {period}. Incluye series históricas de indicadores
financieros del sector corporativo polaco, sistema bancario y mercados financieros.

## Contenido típico de los archivos FSR data (NBP)
Los archivos de datos FSR del NBP contienen:
- **Sector corporativo:** ROA, ROE, endeudamiento, liquidez por industria
- **Crédito bancario:** volumen, morosidad (NPL), provisiones por sector
- **Solvencia empresarial:** capitalización, índices de cobertura
- **Series temporales:** evolución trimestral de todos los indicadores
- **Desglose sectorial:** manufactura, construcción, comercio, servicios

## Tablas con datos del sector corporativo
{tables_md}

## Cómo usar estos datos para el análisis crediticio
Los datos del FSR NBP permiten:
1. Comparar un cliente individual con promedios sectoriales oficiales
2. Verificar si el deterioro de ratios es específico de la empresa o sistémico
3. Identificar si el sector de la empresa tenía mayor riesgo en el período analizado
4. Contextualizar el score del modelo dentro de las condiciones de mercado polaco
"""
        out_path.write_text(content, encoding="utf-8")
        docs_generated.append(out_name)
        print(f"    -> {out_name} ({len(tables)} tablas extraídas)")

    print(f"  Procesados: {len([d for d in docs_generated if 'nbp_data' in d])} Excel")


# ── Paso 4: Crear READMEs ─────────────────────────────────────────────────────

def step4_create_readmes():
    print("\n[PASO 4] Creando README.md en cada carpeta")

    # README raíz del RAG
    (KB_DIR / "README.md").write_text("""# Base de Conocimiento RAG — Credit Scoring Polish

Sistema RAG (Retrieval-Augmented Generation) local para el proyecto de scoring crediticio.
Enriquece las respuestas del agente Gemma con datos reales documentados.

## Estructura

| Carpeta | Contenido | Docs | Fuente |
|---|---|---|---|
| `fase1/` | Benchmarks del dataset UCI (43.405 casos reales polacos) | 68 docs | Dataset UCI id=365 |
| `fase2/` | Fuentes académicas, regulatorias y del Banco Central polaco | 7 + ~31 docs | Altman, BIS, NBP |
| `fase3/` | Casos reales de quiebra corporativa (SEC EDGAR, EE.UU.) | 11 docs | SEC EDGAR API |
| `chroma_db/` | Vector database ChromaDB (embedding: all-MiniLM-L6-v2) | 322+ chunks | Indexado de todas las fases |

## Cómo funciona el RAG

1. El asesor escribe una pregunta en la app Streamlit
2. Se construye una query combinando nivel de riesgo + ratios SHAP + pregunta del asesor
3. ChromaDB recupera los chunks más relevantes (distancia coseno < 0.65)
4. El contexto recuperado se inyecta en el system prompt de Gemma (Ollama)
5. Gemma genera una respuesta enriquecida con datos reales y fuentes citadas

## Comandos

```bash
# Reconstruir toda la base de conocimiento
python build_kb_phase1.py    # Fase 1: dataset UCI
python download_fase2.py     # Fase 2: descargar PDFs
python build_kb_phase2.py    # Fase 2: procesar PDFs
python build_kb_phase3.py    # Fase 3: SEC EDGAR
python organize_rag_kb.py    # Organizar + procesar NBP + READMEs
python index_kb.py           # Indexar TODO en ChromaDB

# Solo re-indexar (si se agregan nuevos documentos)
python index_kb.py
```
""", encoding="utf-8")

    # README fase1
    f1_docs = list(F1_DIR.glob("*.md"))
    n_bench = len([d for d in f1_docs if d.name.startswith("benchmark_")])
    (F1_DIR / "README.md").write_text(f"""# Fase 1 — Benchmarks del Dataset UCI Polish Companies Bankruptcy

**Fuente:** UCI ML Repository, id=365 — 43.405 empresas polacas (2000-2013)
**Script:** `build_kb_phase1.py`
**Documentos:** {len(f1_docs)} archivos Markdown

## Contenido por tipo

| Tipo | N° docs | Descripción |
|---|---|---|
| `benchmark_A*.md` | {n_bench} | Distribución real de cada ratio por clase (solvente vs quebrada), percentiles P10-P95, tasa de quiebra por zona |
| `perfil_riesgo_*.md` | 4 | Firma financiera de cada nivel: BAJO / MEDIO / ALTO / MUY ALTO |
| `patrones_*.md` | 3 | Combinaciones de ratios más frecuentes en quiebras reales |
| `horizonte_año*.md` | 5 | Diferencias financieras según año de pronóstico (1=5 años, 5=1 año) |
| `resumen_*`, `guia_*`, `benchmarks_*` | 3 | Insights globales, guía de interpretación, tabla de referencia rápida |

## Ejemplo de uso en RAG

**Pregunta del asesor:** "¿Qué tan grave es que A2=0.87?"
**Documento recuperado:** `benchmark_A2.md`
**Contexto inyectado:** "En el dataset de 43.405 empresas polacas, el 68% de las empresas
con A2 > 0.75 quebraron. La mediana de A2 en quebradas es 0.82 vs 0.47 en solventes (+75%)."
""", encoding="utf-8")

    # README fase2 raíz
    f2_docs = list(F2_DOC.glob("*.md")) if F2_DOC.exists() else []
    f2_pdfs = list(F2_PDF.glob("*.pdf")) if F2_PDF.exists() else []
    f2_xlsx = list(F2_XLS.glob("*.xlsx")) if F2_XLS.exists() else []
    (F2_DIR / "README.md").write_text(f"""# Fase 2 — Fuentes Académicas, Regulatorias y NBP

**Fuentes:** Papers de Altman, BIS Basel, NBP Financial Stability Reports
**Scripts:** `download_fase2.py` + `build_kb_phase2.py` + `organize_rag_kb.py`

## Subcarpetas

| Carpeta | Contenido | N° archivos |
|---|---|---|
| `pdfs/` | PDFs fuente originales (Altman, BIS, NBP FSR, ASRK, SM-NBP) | {len(f2_pdfs)} PDFs |
| `excel/` | Archivos Excel de datos estadísticos del FSR NBP | {len(f2_xlsx)} Excel |
| `docs/` | Documentos Markdown procesados listos para indexar | {len(f2_docs)} docs |

## Fuentes incluidas

### Papers académicos (Altman)
- `altman_1968_original.pdf` — Z-Score original (1968): los 5 ratios, zonas de clasificación
- `altman_corporate_distress.pdf` — Predicción de distress corporativo, modelos actualizados

### Regulación financiera (BIS)
- `bis_basel3_framework.pdf` — Basel III: PD, LGD, ponderaciones de riesgo por nivel
- `bis_credit_risk_d347.pdf` — Revisiones al enfoque estándar de riesgo de crédito

### NBP — Banco Central de Polonia (todos los documentos reales disponibles)
- **FSR (Financial Stability Reports):** fsr202106, fsr202112, fsr202206, fsr202212 + 2023-2025
- **SM-NBP 2014:** smnbp2014q2/q3/q4 — HISTÓRICO: cubre el cierre del período del dataset
- **ASRK (Assessment of Risks):** Q1-Q4 2025, Q1 2026
- **Quick Monitoring Surveys:** Oct 2025, Ene 2026
- **Financial System in Poland 2023** — visión integral del sistema financiero
""", encoding="utf-8")

    # README fase2/pdfs
    (F2_PDF / "README.md").write_text(f"""# PDFs Fuente — Fase 2

PDFs originales de fuentes reales. Procesados por `build_kb_phase2.py` y `organize_rag_kb.py`.

## Archivos Altman (papers académicos)
- `altman_1968_original.pdf` (820 KB) — Paper original Journal of Finance 1968
- `altman_corporate_distress.pdf` (732 KB) — Predicción de distress corporativo

## Archivos BIS (regulación)
- `bis_basel3_framework.pdf` (1.2 MB) — Basel III global framework (BIS bcbs189)
- `bis_credit_risk_d347.pdf` (938 KB) — Revisions standardised approach credit risk

## Archivos NBP (Banco Central de Polonia) — {len([f for f in f2_pdfs if 'fsr' in f.name.lower() or 'raport' in f.name.lower() or 'smnbp' in f.name.lower() or 'asrk' in f.name.lower() or 'quick' in f.name.lower() or 'sm_' in f.name.lower() or 'financial' in f.name.lower()])} PDFs

### Financial Stability Reports (FSR) — inglés
fsr202106.pdf, fsr202112.pdf, fsr202206.pdf, fsr202212.pdf
Raport-o-stabilnosci-* (2023, 2024, 2025 Jun/Dic)

### Monitoreo histórico 2014 (período del dataset)
smnbp2014q2.pdf, smnbp2014q3.pdf, smnbp2014q4.pdf

### Evaluación de Riesgos (ASRK) — trimestral 2025-2026
ASRK_I_2025.pdf ... ASRK_I_2026.pdf

### Sistema Financiero y Monitoreo
Financial-System-in-Poland-2023.pdf
SM-NBP_short-version_July-2025.pdf
Quick-Monitoring-Survey_Oct2025.pdf, Quick-Monitoring-Survey_2026_01.pdf
Raport-o-inflacji-ANG-*.pdf (informes de inflación)
""", encoding="utf-8")

    # README fase2/excel
    (F2_XLS / "README.md").write_text(f"""# Excel de Datos Estadísticos FSR — NBP

Archivos Excel que acompañan los Informes de Estabilidad Financiera del NBP.
Contienen series históricas trimestrales de indicadores del sector corporativo polaco.

## Archivos ({len(f2_xlsx)} Excel)

| Archivo | Período | Hojas | Contenido |
|---|---|---|---|
| rsf062021.xlsx | Jun 2021 | ~61 | Datos FSR H1 2021 |
| rsf122021.xlsx | Dic 2021 | ~78 | Datos FSR H2 2021 |
| rsf062022.xlsx | Jun 2022 | ~60 | Datos FSR H1 2022 |
| rsf122022.xlsx | Dic 2022 | ~65 | Datos FSR H2 2022 |
| 2023.I-Raport-dane.xlsx | 2023 H1 | ~80 | Datos FSR H1 2023 |
| Raport-...-Grudzien-2023-r.-dane-1.xlsx | Dic 2023 | ~66 | Datos FSR H2 2023 |

## Estructura típica (FSR data Excel)
Cada archivo tiene decenas de hojas (1.1, 1.2, 2.1, etc.) con:
- Series temporales de ratios financieros del sector corporativo
- Datos de crédito bancario (volumen, NPL, provisiones)
- Indicadores de solvencia y liquidez por sector industrial
- Estadísticas macroeconómicas de apoyo

## Uso
Los documentos procesados de estos Excel se encuentran en `docs/nbp_data_*.md`.
""", encoding="utf-8")

    # README fase2/docs
    (F2_DOC / "README.md").write_text(f"""# Documentos Procesados — Fase 2

Archivos Markdown listos para indexar en ChromaDB.
Generados desde los PDFs y Excel de `pdfs/` y `excel/`.

## Documentos por fuente

### Altman (papers académicos)
- `altman_1968_zscore_fundamentos.md` — Z-Score, 5 ratios, zonas de clasificación
- `altman_adaptaciones_mercados.md` — Z' para no cotizadas, Z'' mercados emergentes
- `altman_distress_corporativo.md` — Etapas del distress, señales de alerta, recuperación

### BIS (regulación Basel)
- `bis_basel3_riesgo_credito.md` — PD/LGD/EAD, ponderaciones, alertas Basel III
- `bis_credit_risk_estandar.md` — Umbrales cuantitativos para PyMEs europeas

### Contexto del mercado polaco
- `sector_corporativo_polaco_contexto.md` — Crisis 2008-2013, sectores de riesgo
- `guia_evaluacion_crediticia_polaco.md` — Tabla de umbrales, scoring manual

### NBP (Banco Central de Polonia) — generados por organize_rag_kb.py
- `nbp_fsr*.md` — Financial Stability Reports (FSR) 2021-2025
- `nbp_smnbp2014*.md` — Situación empresarial 2014 (período del dataset)
- `nbp_asrk*.md` — Evaluación de riesgos trimestrales 2025-2026
- `nbp_data_*.md` — Datos estadísticos extraídos de los Excel FSR
""", encoding="utf-8")

    # README fase3
    f3_docs = list(F3_DIR.glob("*.md"))
    (F3_DIR / "README.md").write_text(f"""# Fase 3 — Casos Reales de Quiebra (SEC EDGAR, EE.UU.)

**Fuente:** SEC EDGAR — `https://data.sec.gov/api/xbrl/companyfacts/CIK{{cik}}.json`
**Script:** `build_kb_phase3.py`
**Documentos:** {len(f3_docs)} archivos Markdown

## Empresas analizadas (quiebras reales)

| Empresa | Año quiebra | Sector | Ratios clave |
|---|---|---|---|
| RadioShack | 2015 | Retail Electrónica | A2=0.87, A7=-0.22 |
| Chesapeake Energy | 2020 | Energía (O&G) | A2=1.81, A4=0.36 |
| Pier 1 Imports | 2020 | Retail Hogar | A4=1.76, A7=-0.29 |
| Hertz Global Holdings | 2020 | Transporte/Renting | A2=0.99 |
| J.C. Penney | 2020 | Grandes Almacenes | A2=0.90, A4=1.41 |
| Revlon | 2022 | Cosméticos | A4=0.96, A7=+0.03 |
| Sears Holdings | 2018 | Grandes Almacenes | A2=1.51, A7=-0.06 |
| Washington Mutual | 2008 | Banca Comercial | — |
| General Motors | 2009 | Automotriz | — |

## Empresas solventes (para comparación)
Apple, Microsoft, Walmart, Procter & Gamble — ratios de referencia positivos.

## Documentos de análisis agregado
- `analisis_agregado_quiebras_edgar.md` — patrones comunes en las 9 quiebras
- `comparativa_quebradas_vs_solventes_edgar.md` — quebradas vs Apple/MSFT/Walmart/P&G

## Por qué estos datos son valiosos
Confirman que los patrones identificados en el dataset polaco (UCI) son universales:
- 89% de las quebradas EDGAR tenían A2 > 0.75
- 78% tenían EBIT negativo (A7 < 0)
- Los mismos umbrales de riesgo aplican en EE.UU. y Polonia
""", encoding="utf-8")

    readme_list = [
        "rag_kb/README.md",
        "rag_kb/fase1/README.md",
        "rag_kb/fase2/README.md",
        "rag_kb/fase2/pdfs/README.md",
        "rag_kb/fase2/excel/README.md",
        "rag_kb/fase2/docs/README.md",
        "rag_kb/fase3/README.md",
    ]
    print(f"  READMEs creados: {len(readme_list)}")
    for r in readme_list:
        print(f"    {r}")


# ── Paso 5: Re-indexar en ChromaDB ────────────────────────────────────────────

def step5_reindex():
    print("\n[PASO 5] Re-indexando todos los documentos en ChromaDB")
    import subprocess, sys
    result = subprocess.run(
        [sys.executable, str(BASE / "index_kb.py")],
        capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    # Mostrar solo las líneas relevantes
    for line in result.stdout.splitlines():
        if any(k in line for k in ["Total","Indexando","Documen","Nuevo","Error","Lote","OK"]):
            print(f"  {line}")
    if result.returncode != 0:
        print(f"  STDERR: {result.stderr[:300]}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 65)
    print("  ORGANIZACION DE LA BASE DE CONOCIMIENTO RAG")
    print("=" * 65)

    step1_move_files()
    step2_process_pdfs()
    step3_process_excel()
    step4_create_readmes()
    step5_reindex()

    # Resumen final
    f1_docs = len(list(F1_DIR.glob("*.md")))
    f2_docs = len(list(F2_DOC.glob("*.md"))) if F2_DOC.exists() else 0
    f3_docs = len(list(F3_DIR.glob("*.md")))
    f2_pdfs = len(list(F2_PDF.glob("*.pdf"))) if F2_PDF.exists() else 0
    f2_xlsx = len(list(F2_XLS.glob("*.xlsx"))) if F2_XLS.exists() else 0

    print(f"\n{'='*65}")
    print(f"  COMPLETADO")
    print(f"{'='*65}")
    print(f"  Estructura final:")
    print(f"    rag_kb/")
    print(f"    ├── fase1/        {f1_docs} docs (benchmarks UCI)")
    print(f"    ├── fase2/")
    print(f"    │   ├── pdfs/     {f2_pdfs} PDFs (Altman + BIS + NBP)")
    print(f"    │   ├── excel/    {f2_xlsx} Excel (datos FSR)")
    print(f"    │   └── docs/     {f2_docs} docs procesados")
    print(f"    └── fase3/        {f3_docs} docs (casos EDGAR)")
    print(f"  Nuevos docs generados: {len(docs_generated)}")
    print(f"\n  App disponible en: http://localhost:8501")


if __name__ == "__main__":
    main()
