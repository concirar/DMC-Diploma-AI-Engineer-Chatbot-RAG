"""
run_pipeline.py — Punto de entrada único del proyecto Credit Scoring Polish
============================================================================
Ejecuta todos los pasos en orden desde cero o desde un paso específico.

Uso:
    python run_pipeline.py              # ejecuta TODOS los pasos (1-8)
    python run_pipeline.py --step 1    # solo el paso 1
    python run_pipeline.py --step 3-5  # pasos 3, 4 y 5
    python run_pipeline.py --from 4    # desde el paso 4 en adelante
    python run_pipeline.py --list      # muestra todos los pasos disponibles
    python run_pipeline.py --app       # solo lanza el servidor Streamlit

Prerrequisitos:
    pip install -r requirements.txt
    ollama pull gemma4:e2b
    ollama serve  (en terminal separada)
"""

import sys
import time
import argparse
import subprocess
from pathlib import Path
from datetime import datetime

BASE_DIR = Path(__file__).parent

# ── Definicion de pasos ───────────────────────────────────────────────────────

STEPS = [
    {
        "num":    1,
        "name":   "train",
        "label":  "Reentrenar modelo XGBoost v3-tuned",
        "script": "retrain.py",
        "desc":   "Descarga dataset UCI, aplica feature selection (53 ratios), "
                  "entrena XGBoost con SMOTE, registra en MLflow.",
        "output": "_model_meta.json + mlflow_credit.db",
        "time":   "~30 min",
    },
    {
        "num":    2,
        "name":   "clients",
        "label":  "Generar base de clientes (clients.csv)",
        "script": "generate_clients_db.py",
        "desc":   "Genera clients.csv con los 8.681 clientes del test set "
                  "con IDs CLI-XXXXX. Mismas transformaciones que el modelo.",
        "output": "clients.csv",
        "time":   "~3 min",
    },
    {
        "num":    3,
        "name":   "rag1",
        "label":  "RAG Fase 1 — Minería del dataset UCI",
        "script": "build_kb_phase1.py",
        "desc":   "Calcula estadísticas reales de los 43.405 casos polacos. "
                  "Genera 68 docs: benchmarks, perfiles, patrones, horizontes.",
        "output": "rag_kb/fase1/ (68 docs)",
        "time":   "~3 min",
    },
    {
        "num":    4,
        "name":   "rag2dl",
        "label":  "RAG Fase 2 — Descargar fuentes externas",
        "script": "download_fase2.py",
        "desc":   "Descarga PDFs de Altman (1968), BIS Basel III, BIS d347. "
                  "Los PDFs del NBP se descargan manualmente.",
        "output": "rag_kb/fase2/pdfs/ (4 PDFs auto + NBP manual)",
        "time":   "~2 min",
    },
    {
        "num":    5,
        "name":   "rag2",
        "label":  "RAG Fase 2 — Procesar PDFs y Excel",
        "script": "build_kb_phase2.py",
        "desc":   "Procesa los PDFs con pdfplumber y genera documentos Markdown "
                  "de Altman, Basel, NBP y guías de evaluación crediticia.",
        "output": "rag_kb/fase2/docs/ (7 docs)",
        "time":   "~1 min",
    },
    {
        "num":    6,
        "name":   "rag3",
        "label":  "RAG Fase 3 — Casos reales SEC EDGAR",
        "script": "build_kb_phase3.py",
        "desc":   "Extrae datos financieros de quiebras reales vía SEC EDGAR API. "
                  "Genera 11 docs: 9 casos + análisis agregado + comparativa.",
        "output": "rag_kb/fase3/ (11 docs)",
        "time":   "~5 min",
    },
    {
        "num":    7,
        "name":   "organize",
        "label":  "Organizar archivos y crear READMEs",
        "script": "organize_rag_kb.py",
        "desc":   "Mueve archivos NBP a fase2, procesa PDFs NBP (24 docs nuevos), "
                  "extrae tablas de Excel, crea READMEs en todas las carpetas.",
        "output": "rag_kb/ organizado + 30 docs adicionales NBP",
        "time":   "~10 min",
    },
    {
        "num":    8,
        "name":   "index",
        "label":  "Indexar todo en ChromaDB",
        "script": "index_kb.py",
        "desc":   "Indexa todos los Markdown de las 3 fases en ChromaDB usando "
                  "all-MiniLM-L6-v2 embeddings. Incremental (solo lo nuevo).",
        "output": "rag_kb/chroma_db/ (800+ chunks)",
        "time":   "~2 min",
    },
]


# ── Utilidades ────────────────────────────────────────────────────────────────

def banner():
    print("=" * 65)
    print("  CREDIT SCORING POLISH — Pipeline de Ejecucion Completo")
    print(f"  Directorio: {BASE_DIR}")
    print(f"  Inicio:     {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 65)


def print_steps():
    print("\nPasos disponibles:")
    print(f"  {'#':>2}  {'Nombre':<12}  {'Tiempo':<10}  Descripcion")
    print("  " + "-" * 60)
    for s in STEPS:
        print(f"  {s['num']:>2}  {s['name']:<12}  {s['time']:<10}  {s['label']}")
    print()
    print("Uso:")
    print("  python run_pipeline.py              # todos los pasos")
    print("  python run_pipeline.py --step 1    # solo paso 1")
    print("  python run_pipeline.py --step 3-5  # pasos 3 al 5")
    print("  python run_pipeline.py --from 4    # desde paso 4")
    print("  python run_pipeline.py --app       # lanzar Streamlit")


def run_script(step: dict) -> bool:
    """Ejecuta un script y retorna True si tuvo éxito."""
    script = BASE_DIR / step["script"]
    if not script.exists():
        print(f"\n  ERROR: {step['script']} no encontrado")
        return False

    print(f"\n{'─'*65}")
    print(f"  Paso {step['num']}: {step['label']}")
    print(f"  Script:  {step['script']}")
    print(f"  Output:  {step['output']}")
    print(f"  Tiempo:  {step['time']}")
    print(f"{'─'*65}")

    t_start = time.time()
    result  = subprocess.run(
        [sys.executable, str(script)],
        cwd=str(BASE_DIR),
    )
    elapsed = time.time() - t_start

    if result.returncode == 0:
        print(f"\n  OK Paso {step['num']} completado en {elapsed:.0f}s")
        return True
    else:
        print(f"\n  ERROR en paso {step['num']} (exit code {result.returncode})")
        return False


def launch_app():
    """Lanza la app Streamlit."""
    from config import APP_PORT
    print(f"\n{'='*65}")
    print(f"  Lanzando Streamlit en http://localhost:{APP_PORT}")
    print(f"  Ctrl+C para detener")
    print(f"{'='*65}\n")
    subprocess.run([
        sys.executable, "-m", "streamlit", "run",
        str(BASE_DIR / "app.py"),
        f"--server.port={APP_PORT}",
        "--server.headless=true",
    ], cwd=str(BASE_DIR))


def parse_step_range(arg: str) -> list[int]:
    """Convierte '3-5' en [3,4,5] o '2' en [2]."""
    if "-" in arg:
        lo, hi = arg.split("-")
        return list(range(int(lo), int(hi) + 1))
    return [int(arg)]


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Pipeline completo — Credit Scoring Polish"
    )
    parser.add_argument("--step",  type=str, help="Paso o rango (ej: 1 o 3-5)")
    parser.add_argument("--from",  type=int, dest="from_step",
                        help="Ejecutar desde este paso en adelante")
    parser.add_argument("--list",  action="store_true", help="Listar pasos")
    parser.add_argument("--app",   action="store_true", help="Solo lanzar Streamlit")
    args = parser.parse_args()

    banner()

    if args.list:
        print_steps()
        return

    if args.app:
        launch_app()
        return

    # Determinar qué pasos ejecutar
    if args.step:
        nums = parse_step_range(args.step)
    elif args.from_step:
        nums = list(range(args.from_step, len(STEPS) + 1))
    else:
        nums = [s["num"] for s in STEPS]  # todos

    steps_to_run = [s for s in STEPS if s["num"] in nums]

    if not steps_to_run:
        print(f"  ERROR: no se encontraron pasos para el argumento dado.")
        print_steps()
        return

    print(f"\n  Pasos a ejecutar: {[s['num'] for s in steps_to_run]}")
    total_time = sum(
        int(s["time"].replace("~","").replace(" min","")) for s in steps_to_run
    )
    print(f"  Tiempo estimado total: ~{total_time} minutos\n")

    # Ejecutar
    results = {}
    t_total = time.time()

    for step in steps_to_run:
        ok = run_script(step)
        results[step["num"]] = ok
        if not ok:
            print(f"\n  Pipeline detenido en paso {step['num']}.")
            print(f"  Revisa el error arriba y ejecuta:")
            print(f"    python run_pipeline.py --from {step['num']}")
            break

    # Resumen
    elapsed = time.time() - t_total
    print(f"\n{'='*65}")
    print(f"  RESUMEN DEL PIPELINE")
    print(f"{'='*65}")
    for num, ok in results.items():
        step = next(s for s in STEPS if s["num"] == num)
        status = "OK" if ok else "ERROR"
        print(f"  [{status:5s}] Paso {num}: {step['label']}")
    print(f"\n  Tiempo total: {elapsed:.0f}s ({elapsed/60:.1f} min)")

    if all(results.values()):
        print("\n  Todos los pasos completados exitosamente.")
        print(f"  Para lanzar la app: python run_pipeline.py --app")
        print(f"  O directamente:     streamlit run app.py")
    print("=" * 65)


if __name__ == "__main__":
    main()
