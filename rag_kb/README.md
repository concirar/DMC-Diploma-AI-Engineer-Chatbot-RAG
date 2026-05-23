# Base de Conocimiento RAG — Credit Scoring Polish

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
