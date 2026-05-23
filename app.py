"""
app.py — Credit Advisor AI v4
Modelo: XGBoost v3-tuned (53 ratios, sin year ni duplicados)
Mejoras v4:
  - RAG local (ChromaDB + all-MiniLM-L6-v2) con 322 chunks de 3 fuentes:
      Fase 1: 43.405 casos reales polacos (benchmarks, patrones, perfiles)
      Fase 2: Altman Z-Score papers + Basel III (BIS) + sector polaco
      Fase 3: 9 quiebras reales de SEC EDGAR (GM, RadioShack, Sears...)
  - Context guard, Fortalezas/Debilidades, Recomendaciones, NLU, historial completo
"""
import re
import warnings
from datetime import datetime
from pathlib import Path

import mlflow
import mlflow.xgboost
import numpy as np
import ollama
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st

warnings.filterwarnings("ignore")

# Importar configuración central — modificar config.py para personalizar
from config import (
    MLFLOW_TRACKING_URI, MODEL_URI, CLIENTS_CSV, OLLAMA_MODEL,
    MAX_CLIENTS, RAG_CHROMA_DIR, RAG_EMBED_MODEL, RAG_COLLECTION,
    RAG_THRESHOLD, RAG_N_RESULTS, RISK_THRESHOLDS,
)

APP_DIR = Path(__file__).parent

# Features usadas en v3 (excluidas: year, A55, A46, A14, A8, A20, A38, A19, A43, A53, A51, A31)
FEATURE_DESC = {
    "A1":  "utilidad neta / activos totales",
    "A2":  "pasivos totales / activos totales",
    "A3":  "capital de trabajo / activos totales",
    "A4":  "activos corrientes / pasivos corrientes (liquidez)",
    "A5":  "ciclo de caja en días",
    "A6":  "utilidades retenidas / activos totales",
    "A7":  "EBIT / activos totales",
    "A9":  "ventas / activos totales (rotación)",
    "A10": "patrimonio / activos totales",
    "A11": "utilidad bruta + gastos financieros / activos totales",
    "A12": "utilidad bruta / pasivos corrientes",
    "A13": "margen bruto + depreciación / ventas",
    "A15": "días para pagar pasivos totales",
    "A16": "utilidad bruta + depreciación / pasivos totales",
    "A17": "activos totales / pasivos totales",
    "A18": "utilidad bruta / activos totales",
    "A21": "crecimiento de ventas",
    "A22": "utilidad operativa / activos totales",
    "A23": "utilidad neta / ventas (margen neto)",
    "A24": "utilidad bruta 3 años / activos totales",
    "A25": "(patrimonio - capital social) / activos totales",
    "A26": "(utilidad neta + depreciación) / pasivos totales",
    "A27": "utilidad operativa / gastos financieros (cobertura intereses)",
    "A28": "capital de trabajo / activos fijos",
    "A29": "logaritmo de activos totales (tamaño empresa)",
    "A30": "(pasivos totales - caja) / ventas",
    "A32": "días de pasivos corrientes sobre costo de ventas",
    "A33": "gastos operativos / pasivos corrientes",
    "A34": "gastos operativos / pasivos totales",
    "A35": "utilidad en ventas / activos totales",
    "A36": "ventas totales / activos totales",
    "A37": "(activos corrientes - inventarios) / pasivos a largo plazo",
    "A39": "margen de utilidad en ventas",
    "A40": "prueba ácida (sin inventarios)",
    "A41": "días para pagar pasivos con EBITDA",
    "A42": "margen operativo",
    "A44": "días de cobro (cuentas por cobrar / ventas × 365)",
    "A45": "utilidad neta / inventarios",
    "A47": "días de inventario (costo de ventas)",
    "A48": "EBITDA / activos totales",
    "A49": "EBITDA / ventas",
    "A50": "activos corrientes / pasivos totales",
    "A52": "días de pasivos corrientes sobre costo de ventas",
    "A54": "capital constante / activos fijos",
    "A56": "margen bruto (ventas - costos) / ventas",
    "A57": "índice de liquidez ajustada",
    "A58": "costos totales / ventas totales",
    "A59": "deuda a largo plazo / patrimonio",
    "A60": "rotación de inventarios (ventas / inventario)",
    "A61": "rotación de cuentas por cobrar",
    "A62": "días de pasivos corrientes sobre ventas",
    "A63": "ventas / pasivos corrientes",
    "A64": "ventas / activos fijos",
}

RISK_CFG = {
    "BAJO":     {"emoji": "🟢", "color": "#2ecc71", "bg": "#d5f5e3"},
    "MEDIO":    {"emoji": "🟡", "color": "#d4ac0d", "bg": "#fef9e7"},
    "ALTO":     {"emoji": "🟠", "color": "#e67e22", "bg": "#fdebd0"},
    "MUY ALTO": {"emoji": "🔴", "color": "#e74c3c", "bg": "#fadbd8"},
}

# Recomendaciones financieras accionables por ratio
RECOMMENDATIONS = {
    "A2":  "Reducir el ratio de endeudamiento — refinanciar deuda de corto plazo a largo plazo y evaluar capitalización",
    "A4":  "Mejorar la liquidez corriente — acelerar el ciclo de cobro e implementar política de gestión de inventario",
    "A7":  "Mejorar rentabilidad operativa (EBIT) — revisar estructura de costos fijos y política de precios",
    "A23": "Mejorar el margen neto — identificar y eliminar gastos no operativos; revisar eficiencia fiscal",
    "A27": "Mejorar la cobertura de intereses — renegociar tasas de deuda financiera o amortizar deuda cara",
    "A3":  "Fortalecer el capital de trabajo — capitalizar la empresa o reducir el ciclo de conversión de efectivo",
    "A9":  "Optimizar la rotación de activos — evaluar activos improductivos y desinvertir en los subutilizados",
    "A10": "Aumentar el patrimonio — política de retención de utilidades o aporte de nuevos accionistas",
    "A17": "Reducir la deuda total — plan de amortización acelerada y restricción de nuevo endeudamiento",
    "A22": "Mejorar la eficiencia operativa — reducir costos variables y optimizar procesos productivos",
    "A48": "Mejorar el EBITDA — enfocarse en márgenes operativos; revisar rentabilidad por línea de negocio",
    "A1":  "Mejorar la rentabilidad neta — reducir costos o aumentar ingresos por unidad de activo",
    "A6":  "Incrementar utilidades retenidas — política de dividendos conservadora para capitalizar internamente",
    "A25": "Fortalecer las reservas patrimoniales — política de retención de utilidades sostenida",
    "A26": "Mejorar cobertura de deuda con flujo de caja libre — generar más caja operativa",
    "A15": "Reducir pasivos totales o mejorar el flujo de caja para disminuir los días de deuda",
    "A30": "Reducir la deuda neta — gestión activa de efectivo y programa de amortización",
    "A41": "Reducir deuda total o mejorar EBITDA para disminuir los meses de cobertura de deuda",
    "A59": "Reducir la deuda de largo plazo en relación al patrimonio — equilibrar estructura de capital",
    "A18": "Mejorar el margen bruto sobre activos — optimizar el uso productivo de activos",
    "A35": "Mejorar la eficiencia de ventas en relación a activos totales",
    "A49": "Mejorar el margen EBITDA — foco en eficiencia operativa y control de costos",
    "A56": "Mejorar el margen bruto — revisar estrategia de precios o reducir costos de producción",
    "A44": "Reducir los días de cobro — implementar políticas de crédito más estrictas y descuentos por pronto pago",
    "A47": "Reducir los días de inventario — mejorar gestión de stock y optimizar la cadena de suministro",
    "A52": "Gestionar el ciclo de pago a proveedores — mejorar negociación de plazos y condiciones",
    "A62": "Reducir pasivos corrientes en relación a ventas — mejorar ciclo de conversión de deuda",
    "A64": "Mejorar la productividad de activos fijos — evaluar capacidad instalada y plan de inversión",
    "A63": "Aumentar ventas o reducir pasivos corrientes para mejorar la cobertura operativa",
    "A60": "Mejorar la rotación de inventarios — reducir stock obsoleto y optimizar compras",
    "A21": "Revertir la contracción de ventas — plan comercial agresivo y diversificación de clientes",
    "A5":  "Mejorar el ciclo de liquidez operativa — reducir plazos de cobro y optimizar capital de trabajo",
    "A12": "Mejorar la cobertura de pasivos corrientes con utilidades brutas — reducir deuda de corto plazo",
    "A33": "Reducir los gastos operativos en relación a pasivos corrientes — eficiencia de costos",
    "A39": "Mejorar el margen de utilidad en ventas — revisión integral de precios y costos variables",
    "A42": "Mejorar el margen operativo — reducción de costos variables y aumento de eficiencia",
    "A50": "Mejorar activos corrientes o reducir pasivos totales para fortalecer la liquidez ampliada",
    "A58": "Reducir el ratio de costos totales sobre ventas — revisión integral de eficiencia operativa",
    "A61": "Acelerar la rotación de cuentas por cobrar — proceso de cobranza más ágil",
    "A36": "Mejorar la rotación de activos totales — mayor generación de ingresos por cada unidad de activo",
}

QUICK_Q = {
    "BAJO": [
        "¿Cuáles son las principales fortalezas financieras de este cliente?",
        "¿Existe algún riesgo latente que no refleja el score?",
        "¿Bajo qué condiciones y montos aprobarías el crédito?",
    ],
    "MEDIO": [
        "¿Qué factores están elevando el riesgo por encima del promedio?",
        "¿Qué garantías adicionales recomendarías exigir?",
        "¿Cuál es la debilidad financiera más urgente a atender?",
    ],
    "ALTO": [
        "¿Cuáles son las principales señales de alarma en este cliente?",
        "¿Podría aprobarse el crédito con garantías hipotecarias sólidas?",
        "¿Qué acción financiera mejoraría más rápido el perfil de riesgo?",
    ],
    "MUY ALTO": [
        "¿Por qué el riesgo de quiebra es tan elevado en este caso?",
        "¿Qué garantías extraordinarias se requerirían para mitigar el riesgo?",
        "¿Existe algún escenario donde el crédito podría aprobarse?",
    ],
}

WELCOME = """
Bienvenido al **Asistente de Riesgo Crediticio** 🏦

Puedo analizar el perfil financiero de cualquier empresa del dataset. Puedes consultarme de forma natural:

- *"Dame el score del cliente CLI-00019"*
- *"Analiza al cliente 29 y explícame su riesgo"*
- *"Ahora muéstrame el cliente 100"*
- *"¿Por qué tiene ese nivel de riesgo?"* — pregunta de seguimiento

Los IDs van de **CLI-00001** a **CLI-08681**. Escribe `ayuda` para más opciones.

> **Modelo activo:** XGBoost v3 · 53 ratios financieros · ROC-AUC 0.929
"""

HELP_TEXT = """**¿Cómo usar el asistente?**

| Lo que escribes | Lo que hace |
|---|---|
| `CLI-00418` o `418` | Analiza ese cliente |
| `Dame el score del cliente 19` | Lenguaje natural |
| `Analiza al cliente CLI-00029` | Con prefijo CLI |
| `Ahora el 100` | Cambio rápido de cliente |
| `¿Por qué tiene ese riesgo?` | Pregunta de seguimiento |
| `limpiar` | Reinicia la sesión |

El asistente solo responde preguntas sobre **análisis crediticio y ratios financieros** del cliente activo."""

# Pattern de consultas fuera del dominio crediticio (capa de detección rápida)
_OFF_TOPIC = re.compile(
    r"\bclima\b|\bdeporte[s]?\b|\bfútbol\b|\bfutbol\b|\bcomida\b|\breceta[s]?\b|"
    r"\bpelícula[s]?\b|\bpelicula[s]?\b|\bmúsica\b|\bmusica\b|\bpolítica\b|\bpolitica\b|"
    r"\bchiste[s]?\b|\bnoticia[s]?\b|\bhoróscopo\b|\bhoroscopo\b|\bjuego[s]?\b|"
    r"\bcocina\b|\bviaje[s]?\b|\bturismo\b|\bfarmacos?\b|\bmedicina\b|"
    r"\bactores?\b|\bserie[s]?\b|\bcine\b|\bfamoso[s]?\b|\btwitts?\b",
    re.IGNORECASE,
)

OFF_TOPIC_REPLY = (
    "Esta consulta está fuera del alcance del análisis crediticio. "
    "Solo puedo asistirte con preguntas sobre el perfil financiero y el riesgo de los "
    "clientes analizados — ratios de liquidez, endeudamiento, rentabilidad y similares."
)


# ── Recursos cacheados ────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="⚙️ Cargando modelo XGBoost v3...")
def load_model_and_explainer():
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    model     = mlflow.xgboost.load_model(MODEL_URI)
    explainer = shap.TreeExplainer(model)
    return model, explainer


@st.cache_data(show_spinner="📂 Cargando base de clientes...")
def load_clients() -> pd.DataFrame:
    return pd.read_csv(CLIENTS_CSV, index_col="id")


# ── RAG (Retrieval-Augmented Generation) ─────────────────────────────────────

@st.cache_resource(show_spinner=False)
def load_rag_collection():
    """Carga la colección ChromaDB. Retorna None si no está disponible."""
    try:
        import chromadb
        from chromadb.utils import embedding_functions
        client = chromadb.PersistentClient(path=str(RAG_CHROMA_DIR))
        ef     = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=RAG_EMBED_MODEL
        )
        return client.get_collection(RAG_COLLECTION, embedding_function=ef)
    except Exception:
        return None


def retrieve_context(query: str, n_results: int = RAG_N_RESULTS, col=None) -> tuple[str, list[str]]:
    """
    Recupera chunks relevantes de ChromaDB.
    Umbral de relevancia controlado por config.RAG_THRESHOLD.
    """
    if col is None:
        return "", []
    try:
        results = col.query(query_texts=[query], n_results=n_results)
        chunks  = results["documents"][0]
        metas   = results["metadatas"][0]
        dists   = results["distances"][0]

        parts, sources = [], []
        for doc, meta, dist in zip(chunks, metas, dists):
            if dist < RAG_THRESHOLD:
                title = meta.get("title", meta.get("source", ""))[:70]
                parts.append(f"[{title}]\n{doc[:700]}")
                if title not in sources:
                    sources.append(title)

        return "\n\n---\n\n".join(parts), sources
    except Exception:
        return "", []


def build_rag_query(nivel: str, drivers: list[dict], user_question: str = "") -> str:
    """Construye una consulta enriquecida para el retrieval RAG."""
    top_ratios = " ".join(d["feature"] for d in drivers[:4])
    top_descs  = " ".join(d["desc"][:25] for d in drivers[:2])
    base = f"empresa riesgo {nivel} ratios {top_ratios} {top_descs} quiebra analisis credito"
    if user_question:
        return f"{user_question} {base}"
    return base


def inject_rag(base_prompt: str, rag_text: str) -> str:
    """Inyecta el contexto RAG en el system prompt antes de las REGLAS."""
    if not rag_text:
        return base_prompt
    rag_block = (
        "CONOCIMIENTO REAL DE REFERENCIA (usa estos datos para enriquecer y fundamentar "
        "tu análisis — son estadísticas y casos reales documentados):\n"
        + rag_text + "\n\n"
    )
    return base_prompt.replace("REGLAS ESTRICTAS", rag_block + "REGLAS ESTRICTAS")


# ── Lógica de análisis ────────────────────────────────────────────────────────

def classify_risk(p: float) -> str:
    """Clasifica el score según umbrales definidos en config.RISK_THRESHOLDS."""
    for nivel, (lo, hi) in RISK_THRESHOLDS.items():
        if lo <= p < hi:
            return nivel
    return "MUY ALTO"


def get_drivers(shap_vals, feats_df, n: int = 8) -> list[dict]:
    impact = pd.Series(shap_vals, index=feats_df.columns)
    top    = impact.abs().sort_values(ascending=False).head(n).index
    return [
        {
            "feature": f,
            "desc":    FEATURE_DESC.get(f, f),
            "valor":   float(feats_df[f].values[0]),
            "shap":    float(impact[f]),
            "up":      impact[f] > 0,
        }
        for f in top
    ]


def get_fd_analysis(shap_vals, feats_df, top_n: int = 4) -> tuple[list[dict], list[dict]]:
    """
    Separa los factores SHAP en Fortalezas (shap < 0) y Debilidades (shap > 0).
    Retorna (fortalezas, debilidades) ordenadas por magnitud descendente.
    """
    impact = pd.Series(shap_vals, index=feats_df.columns)

    fortalezas = []
    debilidades = []

    for feat in impact.abs().sort_values(ascending=False).index:
        item = {
            "feature": feat,
            "desc":    FEATURE_DESC.get(feat, feat),
            "valor":   float(feats_df[feat].values[0]),
            "shap":    float(impact[feat]),
        }
        if impact[feat] < 0:
            fortalezas.append(item)
        else:
            debilidades.append(item)

    return fortalezas[:top_n], debilidades[:top_n]


def get_recommendations(debilidades: list[dict], nivel: str) -> list[str]:
    """
    Genera hasta 3 recomendaciones accionables basadas en las debilidades SHAP.
    Solo para clientes de riesgo MEDIO, ALTO o MUY ALTO.
    """
    if nivel == "BAJO":
        return []
    recs = []
    for d in debilidades:
        rec = RECOMMENDATIONS.get(d["feature"])
        if rec and rec not in recs:
            recs.append(rec)
        if len(recs) == 3:
            break
    return recs


# ── Gráficos ──────────────────────────────────────────────────────────────────

def make_gauge(proba: float, nivel: str) -> go.Figure:
    color = RISK_CFG[nivel]["color"]
    fig   = go.Figure(go.Indicator(
        mode  = "gauge+number",
        value = proba * 100,
        number= {"suffix": "%", "font": {"size": 40, "color": color}},
        gauge = {
            "axis": {"range": [0, 100]},
            "bar":  {"color": color, "thickness": 0.28},
            "steps": [
                {"range": [0,  20],  "color": "#d5f5e3"},
                {"range": [20, 50],  "color": "#fef9e7"},
                {"range": [50, 75],  "color": "#fdebd0"},
                {"range": [75, 100], "color": "#fadbd8"},
            ],
            "threshold": {
                "line": {"color": color, "width": 4},
                "thickness": 0.80,
                "value": proba * 100,
            },
        },
        title={"text": f"Score de Quiebra<br><b style='color:{color}'>{nivel}</b>", "font": {"size": 13}},
    ))
    fig.update_layout(height=230, margin=dict(l=20, r=20, t=10, b=10), paper_bgcolor="rgba(0,0,0,0)")
    return fig


def make_shap_bar(drivers: list[dict]) -> go.Figure:
    vals   = [d["shap"] for d in drivers]
    labels = [f"<b>{d['feature']}</b>  {d['desc'][:42]}" for d in drivers]
    colors = ["#e74c3c" if v > 0 else "#2ecc71" for v in vals]

    fig = go.Figure(go.Bar(
        x=vals, y=labels, orientation="h",
        marker_color=colors,
        text=[f"{v:+.4f}" for v in vals],
        textposition="outside",
        hovertemplate="%{y}<br>Impacto: %{x:+.4f}<extra></extra>",
    ))
    fig.add_vline(x=0, line_width=1.5, line_color="#555")
    fig.update_layout(
        title="Factores que impulsan el score",
        xaxis_title="← Reduce riesgo  ·  Aumenta riesgo →",
        yaxis={"autorange": "reversed"},
        height=340, margin=dict(l=10, r=75, t=40, b=20),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        font=dict(size=10),
    )
    return fig


# ── Ollama ────────────────────────────────────────────────────────────────────

def make_system_prompt(client_id: str, score_pct: float, nivel: str,
                       drivers: list[dict], fortalezas: list[dict],
                       debilidades: list[dict], clase_real: int) -> str:
    driver_lines = [
        f"  • {d['feature']} ({d['desc'][:50]}): {d['valor']:.4f} → "
        f"{'AUMENTA' if d['up'] else 'REDUCE'} riesgo"
        for d in drivers
    ]
    f_lines = [f"  ✅ {f['feature']} ({f['desc'][:45]}): {f['valor']:.4f}" for f in fortalezas]
    d_lines = [f"  ⚠️  {d['feature']} ({d['desc'][:45]}): {d['valor']:.4f}" for d in debilidades]

    return (
        f"Eres un analista senior de riesgo crediticio corporativo.\n"
        f"Asistes a un asesor analizando al cliente '{client_id}'.\n\n"
        f"EVALUACIÓN DEL MODELO:\n"
        f"• Probabilidad de quiebra: {score_pct:.1f}%\n"
        f"• Nivel de riesgo: {nivel}\n"
        f"• Resultado real del dataset: "
        f"{'La empresa quebró' if clase_real == 1 else 'La empresa sobrevivió'}\n\n"
        f"FACTORES DE MAYOR IMPACTO EN EL SCORE:\n" + "\n".join(driver_lines) + "\n\n"
        f"FORTALEZAS FINANCIERAS IDENTIFICADAS:\n" + "\n".join(f_lines) + "\n\n"
        f"DEBILIDADES FINANCIERAS IDENTIFICADAS:\n" + "\n".join(d_lines) + "\n\n"
        "REGLAS ESTRICTAS DE RESPUESTA:\n"
        "- Responde SIEMPRE en español\n"
        "- NO menciones términos de ML: SHAP, XGBoost, features, modelo ML, algoritmo\n"
        "- Usa terminología financiera profesional\n"
        "- Máximo 220 palabras por respuesta\n"
        "- Tono formal de comité de crédito\n"
        "- TEMAS QUE SÍ DEBES RESPONDER (todos son parte del análisis crediticio):\n"
        "  * Ratios financieros y su interpretación\n"
        "  * Riesgo crediticio, quiebra, insolvencia, distress financiero\n"
        "  * Fortalezas y debilidades financieras del cliente\n"
        "  * Casos similares de empresas o comparativas de mercado\n"
        "  * Recomendaciones para mejorar el perfil financiero\n"
        "  * Regulación financiera (Basel, Altman, NBP) aplicada al cliente\n"
        "  * Benchmarks, promedios del sector, umbrales de referencia\n"
        "  * Condiciones para aprobar o rechazar el crédito\n"
        "  * Cualquier pregunta relacionada con la salud financiera de esta empresa\n"
        "- SOLO rechaza preguntas completamente ajenas al contexto financiero-crediticio "
        "(clima, deportes, entretenimiento, política, cocina, etc.). En ese caso responde: "
        "'Esta consulta está fuera del alcance del análisis crediticio.'"
    )


def call_ollama(messages: list[dict], system_prompt: str) -> str:
    full        = ""
    placeholder = st.empty()
    try:
        stream = ollama.chat(
            model=OLLAMA_MODEL,
            messages=[{"role": "system", "content": system_prompt}] + messages,
            stream=True,
        )
        for chunk in stream:
            full += chunk["message"]["content"]
            placeholder.markdown(full + "▌")
        placeholder.markdown(full)
    except Exception as e:
        full = f"*⚠️ Ollama no disponible. Ejecuta `ollama serve` en una terminal.*\n\n`{e}`"
        placeholder.markdown(full)
    return full


# ── NLU ───────────────────────────────────────────────────────────────────────

_ANALYZE_SIGNALS = re.compile(
    r"analiza|dame|muestra|consulta|evalúa|evalua|score|riesgo|quiebra|"
    r"revisa|explica|ahora|ver|busca|cliente|perfil|reporte|trae|carga",
    re.IGNORECASE,
)


def extract_client_id(text: str) -> str | None:
    m = re.search(r"\bCLI[- ]?0*(\d+)\b", text, re.IGNORECASE)
    if m:
        return f"CLI-{int(m.group(1)):05d}"
    m = re.search(r"\bclientes?\s+(?:n[úu]?mero\s+)?0*(\d{1,5})\b", text, re.IGNORECASE)
    if m:
        num = int(m.group(1))
        if 1 <= num <= MAX_CLIENTS:
            return f"CLI-{num:05d}"
    if _ANALYZE_SIGNALS.search(text):
        m = re.search(r"\b0*(\d{1,5})\b", text)
        if m:
            num = int(m.group(1))
            if 1 <= num <= MAX_CLIENTS:
                return f"CLI-{num:05d}"
    return None


def parse_intent(text: str) -> tuple[str, str | None]:
    t = text.strip().lower()
    if t in ("ayuda", "help", "?", "comandos"):
        return "help", None
    if t in ("limpiar", "clear", "reset", "nueva sesión", "nueva sesion"):
        return "clear", None
    cid = extract_client_id(text)
    if cid:
        return "analyze", cid
    # Detección rápida de off-topic (capa 1 del context guard)
    if _OFF_TOPIC.search(text):
        return "off_topic", None
    return "followup", None


# ── Renderizado ───────────────────────────────────────────────────────────────

def render_fd_panel(fortalezas: list[dict], debilidades: list[dict], idx: int = 0) -> None:
    """Panel de Fortalezas y Debilidades basado en valores SHAP."""
    col_f, col_d = st.columns(2)

    with col_f:
        st.markdown("**✅ Fortalezas financieras**")
        if fortalezas:
            for item in fortalezas:
                desc_short = item["desc"][:40]
                st.markdown(
                    f"<div style='background:#d5f5e3;border-radius:8px;padding:8px 12px;"
                    f"margin-bottom:6px;border-left:3px solid #2ecc71'>"
                    f"<b>{item['feature']}</b> — {desc_short}<br>"
                    f"<span style='color:#1a7a40;font-size:0.85rem'>"
                    f"Valor: {item['valor']:.3f} · Reduce el riesgo</span></div>",
                    unsafe_allow_html=True,
                )
        else:
            st.caption("Sin fortalezas significativas identificadas")

    with col_d:
        st.markdown("**⚠️ Debilidades financieras**")
        if debilidades:
            for item in debilidades:
                desc_short = item["desc"][:40]
                st.markdown(
                    f"<div style='background:#fadbd8;border-radius:8px;padding:8px 12px;"
                    f"margin-bottom:6px;border-left:3px solid #e74c3c'>"
                    f"<b>{item['feature']}</b> — {desc_short}<br>"
                    f"<span style='color:#922b21;font-size:0.85rem'>"
                    f"Valor: {item['valor']:.3f} · Aumenta el riesgo</span></div>",
                    unsafe_allow_html=True,
                )
        else:
            st.caption("Sin debilidades significativas identificadas")


def render_recommendations(recs: list[str], nivel: str) -> None:
    """Sección de recomendaciones para mejorar el score (solo MEDIO+)."""
    if not recs:
        return
    color = RISK_CFG[nivel]["color"]
    bg    = RISK_CFG[nivel]["bg"]
    st.markdown(
        f"<div style='background:{bg};border-radius:10px;"
        f"padding:12px 16px;margin-top:8px;border-left:4px solid {color}'>"
        f"<b style='color:{color}'>💡 Plan de mejora — acciones para reducir el riesgo</b>"
        f"</div>",
        unsafe_allow_html=True,
    )
    for i, rec in enumerate(recs, 1):
        st.markdown(f"**{i}.** {rec}")


def render_analysis_card(msg: dict, idx: int) -> None:
    """Re-renderiza un análisis almacenado para el historial."""
    client_id   = msg["client_id"]
    proba       = msg["proba"]
    nivel       = msg["nivel"]
    cfg         = RISK_CFG[nivel]
    feats_df    = pd.DataFrame([msg["feats_dict"]])
    drivers     = msg["drivers"]
    clase_real  = msg["clase_real"]
    fortalezas  = msg.get("fortalezas", [])
    debilidades = msg.get("debilidades", [])
    recs        = msg.get("recs", [])

    st.markdown(f"### {cfg['emoji']} Análisis — `{client_id}`")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Score de quiebra", f"{proba*100:.1f}%")
    c2.metric("Nivel de riesgo",  f"{cfg['emoji']} {nivel}")
    c3.metric("Liquidez (A4)",    f"{feats_df['A4'].values[0]:.3f}")
    c4.metric("Resultado real",   "⚠️ Quebró" if clase_real == 1 else "✅ Solvente")

    cg, cs = st.columns([0.42, 0.58])
    with cg:
        st.plotly_chart(make_gauge(proba, nivel), use_container_width=True, key=f"gauge_{idx}")
    with cs:
        st.plotly_chart(make_shap_bar(drivers),   use_container_width=True, key=f"shap_{idx}")

    with st.expander("📋 Detalle completo de factores"):
        st.dataframe(pd.DataFrame([{
            "Ratio":       d["feature"],
            "Descripción": d["desc"][:55],
            "Valor":       f"{d['valor']:.4f}",
            "Impacto":     f"{d['shap']:+.4f}",
            "Efecto":      "↑ Aumenta riesgo" if d["up"] else "↓ Reduce riesgo",
        } for d in drivers]), hide_index=True, use_container_width=True)

    with st.expander("💪 Fortalezas y Debilidades"):
        render_fd_panel(fortalezas, debilidades, idx=idx)

    if recs:
        with st.expander("💡 Recomendaciones de mejora"):
            render_recommendations(recs, nivel)

    # Fuentes RAG consultadas (si las hay)
    rag_sources = msg.get("rag_sources", [])
    if rag_sources:
        with st.expander(f"📚 Fuentes consultadas ({len(rag_sources)})"):
            for s in rag_sources:
                st.caption(f"• {s}")

    st.markdown("---\n**Dictamen del Asistente IA:**")
    st.markdown(msg["dictamen"])


def render_history() -> None:
    for i, msg in enumerate(st.session_state.messages):
        if msg["role"] == "user":
            with st.chat_message("user", avatar="👔"):
                st.markdown(msg["content"])
        elif msg.get("type") == "analysis":
            with st.chat_message("assistant", avatar="🤖"):
                render_analysis_card(msg, idx=i)
        else:
            with st.chat_message("assistant", avatar="🤖"):
                st.markdown(msg.get("content", ""))


# ── Session state ─────────────────────────────────────────────────────────────

def init_state() -> None:
    for k, v in {
        "messages": [], "history": [], "current_client": None, "pending_action": None,
    }.items():
        if k not in st.session_state:
            st.session_state[k] = v


# ── Flujo de análisis ─────────────────────────────────────────────────────────

def do_analyze(client_id: str, user_text: str) -> None:
    clients          = load_clients()
    model, explainer = load_model_and_explainer()

    if client_id not in clients.index:
        reply = (f"⚠️ No encontré el cliente `{client_id}`. "
                 f"Los IDs válidos son `CLI-00001` a `CLI-{MAX_CLIENTS:05d}`.")
        with st.chat_message("assistant", avatar="🤖"):
            st.markdown(reply)
        st.session_state.messages.append({"role": "assistant", "type": "text", "content": reply})
        return

    row        = clients.loc[client_id]
    clase_real = int(row["class"])
    feat_cols  = [c for c in clients.columns if c != "class"]
    feats_df   = pd.DataFrame([row[feat_cols].values], columns=feat_cols)

    proba       = float(model.predict_proba(feats_df)[0][1])
    nivel       = classify_risk(proba)
    cfg         = RISK_CFG[nivel]
    shap_vals   = explainer.shap_values(feats_df)[0]
    drivers     = get_drivers(shap_vals, feats_df)
    fortalezas, debilidades = get_fd_analysis(shap_vals, feats_df)
    recs        = get_recommendations(debilidades, nivel)
    sys_prompt  = make_system_prompt(client_id, proba * 100, nivel, drivers,
                                     fortalezas, debilidades, clase_real)

    # ── RAG: recuperar contexto relevante para el dictamen inicial ──
    rag_col  = load_rag_collection()
    rag_query = build_rag_query(nivel, drivers)
    rag_text, rag_sources = retrieve_context(rag_query, n_results=4, col=rag_col)
    sys_prompt_rag = inject_rag(sys_prompt, rag_text)

    with st.chat_message("assistant", avatar="🤖"):
        st.markdown(f"### {cfg['emoji']} Análisis — `{client_id}`")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Score de quiebra", f"{proba*100:.1f}%")
        c2.metric("Nivel de riesgo",  f"{cfg['emoji']} {nivel}")
        c3.metric("Liquidez (A4)",    f"{feats_df['A4'].values[0]:.3f}")
        c4.metric("Resultado real",   "⚠️ Quebró" if clase_real == 1 else "✅ Solvente")

        cg, cs = st.columns([0.42, 0.58])
        with cg:
            st.plotly_chart(make_gauge(proba, nivel), use_container_width=True,
                            key=f"gauge_live_{client_id}")
        with cs:
            st.plotly_chart(make_shap_bar(drivers), use_container_width=True,
                            key=f"shap_live_{client_id}")

        with st.expander("📋 Detalle completo de factores"):
            st.dataframe(pd.DataFrame([{
                "Ratio":       d["feature"],
                "Descripción": d["desc"][:55],
                "Valor":       f"{d['valor']:.4f}",
                "Impacto":     f"{d['shap']:+.4f}",
                "Efecto":      "↑ Aumenta riesgo" if d["up"] else "↓ Reduce riesgo",
            } for d in drivers]), hide_index=True, use_container_width=True)

        with st.expander("💪 Fortalezas y Debilidades", expanded=True):
            render_fd_panel(fortalezas, debilidades)

        if recs:
            with st.expander("💡 Recomendaciones de mejora", expanded=(nivel in ("ALTO", "MUY ALTO"))):
                render_recommendations(recs, nivel)

        if rag_sources:
            with st.expander(f"📚 Fuentes consultadas ({len(rag_sources)})"):
                for s in rag_sources:
                    st.caption(f"• {s}")

        st.markdown("---\n**Dictamen del Asistente IA:**")
        dictamen = call_ollama(
            [{"role": "user", "content": (
                "Genera el dictamen crediticio inicial (máx 200 palabras). "
                "Usa el conocimiento de referencia proporcionado para incluir datos concretos "
                "(porcentajes reales, comparaciones con casos históricos, umbrales Basel/Altman). "
                "Incluye: nivel de riesgo, fortalezas y debilidades principales, y recomendación."
            )}],
            sys_prompt_rag,
        )

    st.session_state.current_client = {
        "id": client_id, "proba": proba, "nivel": nivel, "clase_real": clase_real,
        "feats_df": feats_df, "drivers": drivers,
        "fortalezas": fortalezas, "debilidades": debilidades, "recs": recs,
        "sys_prompt": sys_prompt,   # base sin RAG (RAG se inyecta en cada llamada)
        "ts": datetime.now().strftime("%H:%M"),
    }

    if not any(h["id"] == client_id for h in st.session_state.history):
        st.session_state.history.append({
            "id": client_id, "proba": proba, "nivel": nivel,
            "emoji": cfg["emoji"], "clase_real": clase_real,
            "ts": datetime.now().strftime("%H:%M"),
        })

    st.session_state.messages.append({
        "role": "assistant", "type": "analysis",
        "client_id": client_id, "proba": proba, "nivel": nivel,
        "clase_real": clase_real, "feats_dict": feats_df.iloc[0].to_dict(),
        "drivers": drivers, "fortalezas": fortalezas, "debilidades": debilidades,
        "recs": recs, "dictamen": dictamen, "rag_sources": rag_sources,
    })


def do_followup(user_text: str) -> None:
    """Responde preguntas de seguimiento con context guard activo."""
    cc = st.session_state.current_client

    # Context guard capa 1: off-topic por regex
    if _OFF_TOPIC.search(user_text):
        with st.chat_message("assistant", avatar="🤖"):
            st.markdown(OFF_TOPIC_REPLY)
        st.session_state.messages.append({"role": "assistant", "type": "text", "content": OFF_TOPIC_REPLY})
        return

    if cc is None:
        reply = ("No hay ningún cliente cargado. "
                 "Escribe un ID como `CLI-00418` o `418` para comenzar el análisis.")
        with st.chat_message("assistant", avatar="🤖"):
            st.markdown(reply)
        st.session_state.messages.append({"role": "assistant", "type": "text", "content": reply})
        return

    ollama_msgs: list[dict] = []
    for m in st.session_state.messages[-16:]:
        if m["role"] == "user":
            ollama_msgs.append({"role": "user", "content": m["content"]})
        elif m.get("type") == "analysis":
            ollama_msgs.append({"role": "assistant", "content": m["dictamen"]})
        elif m.get("content"):
            ollama_msgs.append({"role": "assistant", "content": m["content"]})
    ollama_msgs.append({"role": "user", "content": user_text})

    # ── RAG: contexto específico para esta pregunta ──
    rag_col  = load_rag_collection()
    rag_query = build_rag_query(cc["nivel"], cc["drivers"], user_text)
    rag_text, rag_sources = retrieve_context(rag_query, n_results=4, col=rag_col)
    sys_prompt_rag = inject_rag(cc["sys_prompt"], rag_text)

    with st.chat_message("assistant", avatar="🤖"):
        reply = call_ollama(ollama_msgs, sys_prompt_rag)
        if rag_sources:
            src_list = " · ".join(s[:40] for s in rag_sources[:3])
            st.caption(f"📚 Fuentes: {src_list}")

    st.session_state.messages.append({"role": "assistant", "type": "text", "content": reply})


# ── Sidebar ───────────────────────────────────────────────────────────────────

def render_sidebar() -> None:
    with st.sidebar:
        st.markdown("## 🏦 Credit Advisor AI")
        st.caption("Análisis de Riesgo Crediticio Corporativo")
        st.divider()

        st.markdown("#### 📊 Modelo v3 — Rendimiento")
        c1, c2 = st.columns(2)
        c1.metric("ROC-AUC",   "0.929")
        c2.metric("Avg Prec.", "0.609")
        c1.metric("Recall",    "0.52")
        c2.metric("Precisión", "0.52")
        st.caption("XGBoost v3 · SMOTE · **53 ratios** (sin sesgos temporales)")
        st.divider()

        st.markdown("#### 📋 Historial de Consultas")
        if st.session_state.history:
            for h in reversed(st.session_state.history):
                lbl = (f"{h['emoji']} {h['id']}\n"
                       f"   {h['proba']*100:.1f}% · {h['nivel']} · {h['ts']}")
                if st.button(lbl, key=f"hist_{h['id']}", use_container_width=True):
                    user_msg = f"Analiza al cliente {h['id']}"
                    st.session_state.messages.append({"role": "user", "content": user_msg})
                    st.session_state.pending_action = {
                        "type": "analyze", "client_id": h["id"], "user_msg": user_msg,
                    }
                    st.rerun()
        else:
            st.caption("Sin consultas en esta sesión")

        if len(st.session_state.history) >= 2:
            st.divider()
            st.markdown("#### 📈 Estadísticas de Sesión")
            hist   = st.session_state.history
            scores = [h["proba"] * 100 for h in hist]
            high   = sum(1 for h in hist if h["nivel"] in ("ALTO", "MUY ALTO"))
            c1, c2 = st.columns(2)
            c1.metric("Consultas",   len(hist))
            c2.metric("Alto Riesgo", high)
            st.metric("Score Promedio", f"{np.mean(scores):.1f}%")

        st.divider()
        st.markdown("#### ⚙️ Estado del Sistema")
        st.markdown(f"{'✅' if CLIENTS_CSV.exists() else '❌'} Base de clientes ({MAX_CLIENTS:,} empresas)")
        try:
            mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
            mlflow.MlflowClient().get_registered_model("credit-scoring-polish")
            st.markdown("✅ MLflow Registry (v3-tuned)")
        except Exception:
            st.markdown("⚠️ MLflow Registry")
        try:
            ollama.list()
            st.markdown(f"✅ Ollama ({OLLAMA_MODEL})")
        except Exception:
            st.markdown("❌ Ollama — ejecuta `ollama serve`")
        # Estado del RAG
        rag_db = APP_DIR / "rag_kb" / "chroma_db"
        if rag_db.exists():
            st.markdown("✅ RAG local (322 chunks · 3 fases)")
        else:
            st.markdown("⚠️ RAG no indexado — ejecuta `python index_kb.py`")

        if st.session_state.messages:
            st.divider()
            if st.button("🗑️ Limpiar sesión", use_container_width=True):
                st.session_state.messages       = []
                st.session_state.history        = []
                st.session_state.current_client = None
                st.session_state.pending_action = None
                st.rerun()


# ── Panel de cliente actual ───────────────────────────────────────────────────

def render_client_header() -> None:
    cc = st.session_state.current_client
    if not cc:
        return
    cfg   = RISK_CFG[cc["nivel"]]
    df    = cc["feats_df"]
    proba = cc["proba"]

    st.markdown(f"""
    <div style="background:linear-gradient(135deg,#1e3a5f,#2d5a8e);border-radius:12px;
         padding:14px 20px;margin-bottom:10px;border-left:5px solid {cfg['color']}">
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px">
            <div>
                <h3 style="margin:0;color:white">🏢 {cc['id']}</h3>
                <span style="color:#a8c8e8;font-size:0.85rem">
                    Consultado: {cc['ts']} &nbsp;·&nbsp;
                    Clase real: {'⚠️ Quebró' if cc['clase_real']==1 else '✅ Solvente'}
                </span>
            </div>
            <span style="background:{cfg['color']};color:white;padding:8px 18px;
                 border-radius:20px;font-weight:bold;font-size:1.05rem;white-space:nowrap">
                {cfg['emoji']} {cc['nivel']} — {proba*100:.1f}%
            </span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("💧 Liquidez (A4)",        f"{df['A4'].values[0]:.3f}")
    m2.metric("⚖️ Apalancam. (A2)",      f"{df['A2'].values[0]:.3f}")
    m3.metric("📈 EBIT/Activos (A7)",    f"{df['A7'].values[0]:.3f}")
    m4.metric("💰 Margen Neto (A23)",    f"{df['A23'].values[0]:.3f}")
    m5.metric("🔒 Cob. Intereses (A27)", f"{df['A27'].values[0]:.3f}")


def render_quick_questions() -> None:
    cc = st.session_state.current_client
    if not cc:
        return
    qs = QUICK_Q.get(cc["nivel"], [])
    st.caption("💡 Preguntas rápidas sugeridas:")
    cols = st.columns(len(qs))
    for i, q in enumerate(qs):
        label = q[:46] + ("…" if len(q) > 46 else "")
        if cols[i].button(label, key=f"qq_{cc['id']}_{i}", use_container_width=True):
            st.session_state.messages.append({"role": "user", "content": q})
            st.session_state.pending_action = {"type": "followup", "question": q}
            st.rerun()


# ── App principal ─────────────────────────────────────────────────────────────

def main() -> None:
    st.set_page_config(
        page_title="Credit Advisor AI",
        page_icon="🏦",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown("""<style>
    [data-testid="stSidebar"] { background: #0f1c2e; }
    [data-testid="stSidebar"] h1,[data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,[data-testid="stSidebar"] h4,
    [data-testid="stSidebar"] p, [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] span { color: #d8e8f5 !important; }
    [data-testid="stSidebar"] .stButton > button {
        background: #1a3355; color: #d8e8f5 !important;
        border: 1px solid #2d5a8e; border-radius: 8px;
        font-size: 0.75rem; text-align: left; white-space: pre-wrap; line-height: 1.45;
    }
    [data-testid="stSidebar"] .stButton > button:hover { background: #2d5a8e; }
    [data-testid="stSidebar"] [data-testid="stMetricValue"] { color: #60a5fa !important; }
    [data-testid="stSidebar"] [data-testid="stMetricLabel"] { color: #94b4d0 !important; }
    </style>""", unsafe_allow_html=True)

    init_state()

    if not CLIENTS_CSV.exists():
        st.error("No se encontró `clients.csv`. Ejecuta: `python generate_clients_db.py`")
        st.stop()

    load_clients()
    load_model_and_explainer()

    render_sidebar()

    st.title("🤖 Credit Advisor AI")
    st.caption("Asistente de riesgo crediticio · Modelo v3 (53 ratios, sin sesgos temporales)")

    render_client_header()
    render_quick_questions()

    # ── Resolver acción pendiente ──
    pending = st.session_state.pending_action
    if pending:
        st.session_state.pending_action = None
        render_history()
        if pending["type"] == "analyze":
            do_analyze(pending["client_id"], pending["user_msg"])
        elif pending["type"] == "followup":
            do_followup(pending["question"])
        return

    # ── Historial o bienvenida ──
    if not st.session_state.messages:
        with st.chat_message("assistant", avatar="🤖"):
            st.markdown(WELCOME)
    else:
        render_history()

    # ── Input ──
    user_input = st.chat_input("Escribe un ID de cliente o pregunta en lenguaje natural…")
    if not user_input:
        return

    with st.chat_message("user", avatar="👔"):
        st.markdown(user_input)
    st.session_state.messages.append({"role": "user", "content": user_input})

    intent, client_id = parse_intent(user_input)

    if intent == "help":
        with st.chat_message("assistant", avatar="🤖"):
            st.markdown(HELP_TEXT)
        st.session_state.messages.append({"role": "assistant", "type": "text", "content": HELP_TEXT})

    elif intent == "clear":
        st.session_state.messages = []
        st.session_state.history  = []
        st.session_state.current_client = None
        st.rerun()

    elif intent == "off_topic":
        with st.chat_message("assistant", avatar="🤖"):
            st.markdown(OFF_TOPIC_REPLY)
        st.session_state.messages.append({"role": "assistant", "type": "text", "content": OFF_TOPIC_REPLY})

    elif intent == "analyze":
        do_analyze(client_id, user_input)

    else:
        do_followup(user_input)


if __name__ == "__main__":
    main()
