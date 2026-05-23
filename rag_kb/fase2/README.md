# Fase 2 — Fuentes Académicas, Regulatorias y NBP

**Fuentes:** Papers de Altman, BIS Basel, NBP Financial Stability Reports
**Scripts:** `download_fase2.py` + `build_kb_phase2.py` + `organize_rag_kb.py`

## Subcarpetas

| Carpeta | Contenido | N° archivos |
|---|---|---|
| `pdfs/` | PDFs fuente originales (Altman, BIS, NBP FSR, ASRK, SM-NBP) | 28 PDFs |
| `excel/` | Archivos Excel de datos estadísticos del FSR NBP | 6 Excel |
| `docs/` | Documentos Markdown procesados listos para indexar | 34 docs |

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
