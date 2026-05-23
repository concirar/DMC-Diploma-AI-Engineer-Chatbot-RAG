"""
config.py — Configuración central del proyecto Credit Scoring Polish
==========================================================================
ÚNICO ARCHIVO QUE NECESITAS MODIFICAR para personalizar el proyecto.
Todos los scripts importan sus parámetros desde aquí.

Cambios frecuentes:
  - MODEL_ALIAS       → si registras una nueva versión del modelo
  - OLLAMA_MODEL      → si usas un LLM diferente (llama3.2:3b, qwen2.5:3b)
  - MODEL_PARAMS      → para ajustar hiperparámetros del XGBoost
  - SMOTE_RATIO       → para cambiar el balance de clases en entrenamiento
  - RAG_THRESHOLD     → para ser más/menos restrictivo en el retrieval
"""
from pathlib import Path

# ── Rutas del proyecto ────────────────────────────────────────────────────────
# Se calculan automáticamente desde la ubicación de este archivo.
# No cambiar a menos que muevas la carpeta del proyecto.

BASE_DIR    = Path(__file__).parent                    # raíz del proyecto
DATA_DIR    = BASE_DIR                                 # donde viven los datos generados
RAG_DIR     = BASE_DIR / "rag_kb"                      # base de conocimiento RAG
MLFLOW_DB   = BASE_DIR / "mlflow_credit.db"            # base de datos MLflow
CLIENTS_CSV = BASE_DIR / "clients.csv"                 # clientes generados para la app

# ── MLflow ────────────────────────────────────────────────────────────────────
# MLFLOW_TRACKING_URI usa ruta absoluta para evitar el error
# "Registered Model not found" cuando se lanza desde otro directorio.

MLFLOW_TRACKING_URI = f"sqlite:///{MLFLOW_DB.as_posix()}"
EXPERIMENT_NAME     = "credit-scoring-polish"
MODEL_NAME          = "credit-scoring-polish"
MODEL_ALIAS         = "production_v3_clean"       # ← cambiar si creas una nueva versión
MODEL_URI           = f"models:/{MODEL_NAME}@{MODEL_ALIAS}"

# ── Dataset UCI ───────────────────────────────────────────────────────────────
UCI_DATASET_ID = 365     # Polish Companies Bankruptcy (no cambiar)
TEST_SIZE      = 0.20    # proporción del test set (80/20)
RANDOM_STATE   = 42      # semilla — NO cambiar: afecta IDs del clients.csv

# ── Feature Selection ─────────────────────────────────────────────────────────
# 12 variables excluidas del modelo (de 65 originales → 53 usadas).
# Ver Sección 14 del notebook para justificación detallada de cada exclusión.
# IMPORTANTE: Si modificas esta lista debes:
#   1. Reentrenar el modelo: python retrain.py
#   2. Regenerar clientes:   python generate_clients_db.py
#   3. Reconstruir RAG fase1: python build_kb_phase1.py

FEATURES_TO_DROP = [
    "year",   # metadato temporal: sesgo de supervivencia (tasa quiebra 3.86→6.94%)
    "A55",    # único valor en moneda absoluta — introduce sesgo de tamaño de empresa
    "A46",    # duplicado exacto de A4  (correlación = 1.000)
    "A14",    # duplicado exacto de A7  (correlación = 1.000)
    "A8",     # inversa matemática de A17 (correlación = 1.000)
    "A20",    # duplicado exacto de A56  (correlación = 1.000)
    "A38",    # cuasi-duplicado de A10   (correlación = 0.999)
    "A19",    # cuasi-duplicado de A23   (correlación = 0.999)
    "A43",    # contiene a A44 — suma de A44+rotación (correlación = 0.999)
    "A53",    # cuasi-duplicado de A54   (correlación = 0.999)
    "A51",    # inversa algebraica de A3 (correlación = 0.998)
    "A31",    # cuasi-duplicado de A23 y A13 (correlación > 0.99)
]

# ── Hiperparámetros del modelo XGBoost ───────────────────────────────────────
# Versión v3-tuned: ajustados para datos sin 'year' (señal financiera más sutil).
# Para optimizar: cambiar estos valores y reejecutar python retrain.py

MODEL_PARAMS = {
    "n_estimators":     500,    # más árboles para capturar patrones sutiles
    "max_depth":        6,      # mayor profundidad (señal más compleja sin year)
    "learning_rate":    0.03,   # aprendizaje lento y estable
    "subsample":        0.8,    # muestreo de filas por árbol (regularización)
    "colsample_bytree": 0.75,   # muestreo de features por árbol
    "min_child_weight": 3,      # mínimo muestras por hoja (anti-overfitting)
    "gamma":            0.05,   # mínima reducción de loss para hacer un split
    "reg_alpha":        0.1,    # regularización L1
    "reg_lambda":       1.5,    # regularización L2
    "scale_pos_weight": 1,      # 1 porque SMOTE ya balancea (no cambiar con SMOTE)
    "eval_metric":      "auc",  # métrica durante entrenamiento
    "random_state":     RANDOM_STATE,
    "n_jobs":           -1,     # usar todos los núcleos disponibles
}

SMOTE_RATIO = 0.5    # la clase minoritaria llega al 50% de la mayoritaria
                     # (más conservador que 1.0 = 100%)
RUN_NAME    = "xgboost_v3_tuned"  # nombre del run en MLflow

# ── LLM local (Ollama) ────────────────────────────────────────────────────────
# Para cambiar el modelo: ollama pull <nuevo_modelo>
# Alternativas probadas: gemma2:2b, llama3.2:3b, qwen2.5:3b
OLLAMA_MODEL = "gemma4:e2b"

# ── RAG (Retrieval-Augmented Generation) ─────────────────────────────────────
RAG_CHROMA_DIR    = RAG_DIR / "chroma_db"
RAG_EMBED_MODEL   = "all-MiniLM-L6-v2"   # ~90MB, se descarga automáticamente
RAG_COLLECTION    = "credit_kb"
RAG_CHUNK_SIZE    = 800    # caracteres por chunk
RAG_CHUNK_OVERLAP = 100    # solapamiento entre chunks
RAG_THRESHOLD     = 0.65   # distancia coseno máxima — solo chunks muy relevantes
                           # bajar (ej: 0.55) para ser más estricto
                           # subir (ej: 0.75) para incluir más contexto
RAG_N_RESULTS     = 4      # chunks recuperados por consulta

# ── Streamlit App ─────────────────────────────────────────────────────────────
MAX_CLIENTS = 8681    # total de clientes en clients.csv (no cambiar manualmente)
APP_PORT    = 8501

# ── Imputación y preprocesamiento ─────────────────────────────────────────────
IMPUTER_STRATEGY  = "median"   # estrategia de imputación de nulos
OUTLIER_CLIP_LOW  = 0.01       # percentil inferior para clip de outliers
OUTLIER_CLIP_HIGH = 0.99       # percentil superior para clip de outliers

# ── Clasificación de riesgo (umbrales del score) ──────────────────────────────
# Cambiar estos umbrales ajusta cuándo se considera BAJO/MEDIO/ALTO/MUY ALTO.
# Afecta solo el dashboard — no requiere reentrenar el modelo.
RISK_THRESHOLDS = {
    "BAJO":     (0.00, 0.20),
    "MEDIO":    (0.20, 0.50),
    "ALTO":     (0.50, 0.75),
    "MUY ALTO": (0.75, 1.00),
}
