"""
download_fase2.py — Descarga PDFs de fuentes reales para la base de conocimiento RAG.

Fuentes objetivo:
  1. NBP (Narodowy Bank Polski) — Financial Stability Reports (inglés)
  2. BIS — Basel II/III framework documents
  3. Altman Z-Score paper (NYU Stern public copy)
  4. WorldBank — Enterprise finance notes

Las descargas fallidas se registran con instrucciones de descarga manual.
"""

import os
import time
import json
import requests
from pathlib import Path

BASE_DIR = Path(__file__).parent
PDF_DIR  = BASE_DIR / "rag_kb" / "fase2" / "pdfs"
PDF_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "application/pdf,application/octet-stream,*/*",
}

TIMEOUT = 60

# ── Catálogo de fuentes ───────────────────────────────────────────────────────
SOURCES = [

    # ── NBP: Financial Stability Reports (inglés) ─────────────────────────────
    # Cubre el período del dataset (2000-2013) y contexto reciente
    {
        "id":       "nbp_stability_2023",
        "filename": "nbp_stability_2023.pdf",
        "urls": [
            "https://www.nbp.pl/en/systemfinansowy/stability2023.pdf",
            "https://nbp.pl/en/systemfinansowy/stability2023.pdf",
        ],
        "source": "Narodowy Bank Polski (NBP)",
        "topic":  "Corporate sector financial stability Poland 2023",
        "lang":   "en",
        "manual": "https://www.nbp.pl/en/systemfinansowy/stabilnosc.html",
    },
    {
        "id":       "nbp_stability_2022",
        "filename": "nbp_stability_2022.pdf",
        "urls": [
            "https://www.nbp.pl/en/systemfinansowy/stability2022.pdf",
            "https://nbp.pl/en/systemfinansowy/stability2022.pdf",
        ],
        "source": "Narodowy Bank Polski (NBP)",
        "topic":  "Corporate sector financial stability Poland 2022",
        "lang":   "en",
        "manual": "https://www.nbp.pl/en/systemfinansowy/stabilnosc.html",
    },
    {
        "id":       "nbp_stability_2020",
        "filename": "nbp_stability_2020.pdf",
        "urls": [
            "https://www.nbp.pl/en/systemfinansowy/stability2020.pdf",
            "https://nbp.pl/en/systemfinansowy/stability2020.pdf",
        ],
        "source": "Narodowy Bank Polski (NBP)",
        "topic":  "Corporate sector financial stability Poland 2020",
        "lang":   "en",
        "manual": "https://www.nbp.pl/en/systemfinansowy/stabilnosc.html",
    },
    {
        "id":       "nbp_stability_2018",
        "filename": "nbp_stability_2018.pdf",
        "urls": [
            "https://www.nbp.pl/en/systemfinansowy/stability2018.pdf",
            "https://nbp.pl/en/systemfinansowy/stability2018.pdf",
        ],
        "source": "Narodowy Bank Polski (NBP)",
        "topic":  "Corporate sector financial stability Poland 2018",
        "lang":   "en",
        "manual": "https://www.nbp.pl/en/systemfinansowy/stabilnosc.html",
    },
    {
        "id":       "nbp_stability_2016",
        "filename": "nbp_stability_2016.pdf",
        "urls": [
            "https://www.nbp.pl/en/systemfinansowy/stability2016.pdf",
            "https://nbp.pl/en/systemfinansowy/stability2016.pdf",
        ],
        "source": "Narodowy Bank Polski (NBP)",
        "topic":  "Corporate sector financial stability Poland 2016",
        "lang":   "en",
        "manual": "https://www.nbp.pl/en/systemfinansowy/stabilnosc.html",
    },

    # ── BIS — Basel II/III ────────────────────────────────────────────────────
    {
        "id":       "bis_basel3_framework",
        "filename": "bis_basel3_framework.pdf",
        "urls": [
            "https://www.bis.org/publ/bcbs189.pdf",
        ],
        "source": "Bank for International Settlements (BIS)",
        "topic":  "Basel III: A global regulatory framework for more resilient banks — credit risk",
        "lang":   "en",
        "manual": "https://www.bis.org/publ/bcbs189.htm",
    },
    {
        "id":       "bis_credit_risk_standards",
        "filename": "bis_credit_risk_standards.pdf",
        "urls": [
            "https://www.bis.org/publ/bcbs347.pdf",
        ],
        "source": "Bank for International Settlements (BIS)",
        "topic":  "Revisions to the standardised approach for credit risk — Basel Committee",
        "lang":   "en",
        "manual": "https://www.bis.org/publ/bcbs347.htm",
    },

    # ── Altman Z-Score ────────────────────────────────────────────────────────
    {
        "id":       "altman_zscores_2000",
        "filename": "altman_zscores_2000.pdf",
        "urls": [
            "https://pages.stern.nyu.edu/~ealtman/Zscores.pdf",
            "https://www.stern.nyu.edu/~ealtman/Zscores.pdf",
        ],
        "source": "Edward I. Altman, NYU Stern",
        "topic":  "Predicting Financial Distress of Companies: Revisiting the Z-Score and ZETA Models (2000)",
        "lang":   "en",
        "manual": "https://pages.stern.nyu.edu/~ealtman/Zscores.pdf",
    },
    {
        "id":       "altman_emerging_markets_2005",
        "filename": "altman_emerging_markets_2005.pdf",
        "urls": [
            "https://pages.stern.nyu.edu/~ealtman/EmergingMarket.pdf",
        ],
        "source": "Edward I. Altman, NYU Stern",
        "topic":  "An Emerging Market Credit Scoring System for Corporate Bonds — Altman",
        "lang":   "en",
        "manual": "https://pages.stern.nyu.edu/~ealtman/EmergingMarket.pdf",
    },

    # ── WorldBank ─────────────────────────────────────────────────────────────
    {
        "id":       "worldbank_corporate_distress",
        "filename": "worldbank_corporate_distress.pdf",
        "urls": [
            "https://documents1.worldbank.org/curated/en/099350305122022549/pdf/P17748204c636c0d60b66f01b34a7f6e85d.pdf",
        ],
        "source": "World Bank",
        "topic":  "Corporate financial distress, restructuring and insolvency around the world",
        "lang":   "en",
        "manual": "https://www.worldbank.org/en/topic/financialsector",
    },

    # ── Eurostat: European corporate sector ───────────────────────────────────
    {
        "id":       "eurostat_sme_finance",
        "filename": "eurostat_sme_finance.pdf",
        "urls": [
            "https://ec.europa.eu/eurostat/documents/3217494/7604195/KS-05-16-001-EN-N.pdf",
        ],
        "source": "Eurostat — European Commission",
        "topic":  "SME access to finance and financial ratios in Europe including Poland",
        "lang":   "en",
        "manual": "https://ec.europa.eu/eurostat/web/structural-business-statistics",
    },
]


def try_download(source: dict) -> dict:
    """Intenta descargar un PDF de las URLs definidas. Retorna resultado."""
    filename = source["filename"]
    out_path = PDF_DIR / filename

    # Ya existe
    if out_path.exists() and out_path.stat().st_size > 50_000:
        return {"status": "already_exists", "path": str(out_path), "size": out_path.stat().st_size}

    for url in source["urls"]:
        try:
            resp = requests.get(url, headers=HEADERS, timeout=TIMEOUT, stream=True)
            if resp.status_code == 200 and "pdf" in resp.headers.get("Content-Type", "").lower():
                total = 0
                with open(out_path, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=8192):
                        f.write(chunk)
                        total += len(chunk)
                if total > 50_000:
                    return {"status": "downloaded", "path": str(out_path), "size": total, "url": url}
                else:
                    out_path.unlink(missing_ok=True)
            elif resp.status_code == 200:
                # Verificar si es un PDF real (empieza con %PDF)
                content = resp.content
                if content[:4] == b"%PDF":
                    with open(out_path, "wb") as f:
                        f.write(content)
                    if len(content) > 50_000:
                        return {"status": "downloaded", "path": str(out_path),
                                "size": len(content), "url": url}
                    else:
                        out_path.unlink(missing_ok=True)
        except Exception as e:
            continue

    return {"status": "failed", "manual": source.get("manual", ""), "error": "No URL responded"}


def main():
    print("=" * 65)
    print("  FASE 2 — Descarga de fuentes reales")
    print("=" * 65)
    print(f"  Destino: {PDF_DIR}")
    print(f"  Fuentes: {len(SOURCES)}\n")

    results = {"downloaded": [], "already_exists": [], "failed": []}
    manual_instructions = []

    for i, src in enumerate(SOURCES, 1):
        print(f"[{i:02d}/{len(SOURCES)}] {src['id']}")
        print(f"        Fuente: {src['source']}")

        result = try_download(src)
        status = result["status"]

        if status == "downloaded":
            size_mb = result["size"] / 1_048_576
            print(f"        OK  Descargado: {src['filename']} ({size_mb:.1f} MB)")
            results["downloaded"].append({**src, **result})

        elif status == "already_exists":
            size_mb = result["size"] / 1_048_576
            print(f"        OK  Ya existe: {src['filename']} ({size_mb:.1f} MB)")
            results["already_exists"].append(src)

        elif status == "failed":
            print(f"        FAIL  No descargado — descarga manual requerida")
            print(f"        URL manual: {result['manual']}")
            results["failed"].append({**src, "manual_url": result["manual"]})
            manual_instructions.append({
                "archivo":   src["filename"],
                "fuente":    src["source"],
                "tema":      src["topic"],
                "url":       result["manual"],
                "guardar_en": str(PDF_DIR / src["filename"]),
            })

        time.sleep(1)   # pausa entre requests

    # ── Resumen ───────────────────────────────────────────────────────────────
    print(f"\n{'='*65}")
    print(f"  RESULTADO")
    print(f"{'='*65}")
    print(f"  Descargados:       {len(results['downloaded'])}")
    print(f"  Ya existían:       {len(results['already_exists'])}")
    print(f"  Requieren manual:  {len(results['failed'])}")

    total_ok = len(results["downloaded"]) + len(results["already_exists"])
    print(f"  PDFs disponibles:  {total_ok} de {len(SOURCES)}")

    # Guardar instrucciones de descarga manual
    if manual_instructions:
        manual_path = PDF_DIR.parent / "descarga_manual.json"
        manual_path.write_text(
            json.dumps(manual_instructions, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        print(f"\n  INSTRUCCIONES DE DESCARGA MANUAL")
        print(f"  (guardadas en: descarga_manual.json)")
        print(f"  {'─'*55}")
        for inst in manual_instructions:
            print(f"\n  Archivo: {inst['archivo']}")
            print(f"  Fuente:  {inst['fuente']}")
            print(f"  URL:     {inst['url']}")
            print(f"  Guardar: {inst['guardar_en']}")

    # Guardar resultados
    results_path = PDF_DIR.parent / "download_results.json"
    results_path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )

    print(f"\n  Siguiente paso: python build_kb_phase2.py")


if __name__ == "__main__":
    main()
