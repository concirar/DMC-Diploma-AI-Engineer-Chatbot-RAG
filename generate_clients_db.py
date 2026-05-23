"""
generate_clients_db.py — Genera clients.csv para la app Streamlit
==================================================================
Descarga el dataset UCI, aplica el mismo preprocesamiento del modelo
entrenado y asigna IDs CLI-XXXXX al test set.

IMPORTANTE: Debe ejecutarse DESPUÉS de retrain.py.
Los parámetros (features, random_state, test_size) deben coincidir
exactamente con los usados en el entrenamiento.

Uso:
    python generate_clients_db.py

Salida:
    clients.csv — 8681 filas x 55 cols (id + 53 features + class)
    Rango: CLI-00001 a CLI-08681
"""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from ucimlrepo import fetch_ucirepo

# Importar configuración central — modificar config.py para personalizar
from config import (
    BASE_DIR, CLIENTS_CSV, UCI_DATASET_ID,
    FEATURES_TO_DROP, TEST_SIZE, RANDOM_STATE,
    IMPUTER_STRATEGY, OUTLIER_CLIP_LOW, OUTLIER_CLIP_HIGH,
)

print("=" * 55)
print("  GENERATE_CLIENTS_DB.PY")
print(f"  UCI dataset id={UCI_DATASET_ID} | Features a excluir: {len(FEATURES_TO_DROP)}")
print("=" * 55)

# 1. Descargar dataset
print("\n[1/5] Descargando dataset...")
dataset = fetch_ucirepo(id=UCI_DATASET_ID)
X = dataset.data.features
y = dataset.data.targets.iloc[:, 0]
print(f"      Shape original: {X.shape}")

# 2. Feature selection — mismas variables excluidas del modelo
print(f"\n[2/5] Feature selection ({len(FEATURES_TO_DROP)} excluidas)...")
cols_drop = [c for c in FEATURES_TO_DROP if c in X.columns]
X = X.drop(columns=cols_drop)
print(f"      Features resultantes: {X.shape[1]}")

# 3. Split PRIMERO (mismo seed y tamaño que el entrenamiento)
print(f"\n[3/5] Split train/test ({int((1-TEST_SIZE)*100)}/{int(TEST_SIZE*100)}, seed={RANDOM_STATE})...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y,
)
print(f"      Test set: {X_test.shape[0]} empresas ({y_test.sum()} quiebras)")

# 4. Imputar — fit SOLO en train (sin leakage)
print(f"\n[4/5] Imputacion por {IMPUTER_STRATEGY} (fit en train)...")
imputer = SimpleImputer(strategy=IMPUTER_STRATEGY)
imputer.fit(X_train)
X_train_imp = pd.DataFrame(imputer.transform(X_train),
                            columns=X_train.columns, index=X_train.index)
X_test_imp  = pd.DataFrame(imputer.transform(X_test),
                            columns=X_test.columns,  index=X_test.index)

# 5. Clip de outliers — percentiles calculados en train (sin leakage)
print(f"\n[5/5] Clip outliers (p{OUTLIER_CLIP_LOW*100:.0f}-p{OUTLIER_CLIP_HIGH*100:.0f} del train)...")
for col in X_train_imp.columns:
    q_low  = X_train_imp[col].quantile(OUTLIER_CLIP_LOW)
    q_high = X_train_imp[col].quantile(OUTLIER_CLIP_HIGH)
    X_test_imp[col] = X_test_imp[col].clip(q_low, q_high)

# 6. Asignar IDs secuenciales y guardar
X_test_imp = X_test_imp.reset_index(drop=True)
y_test     = y_test.reset_index(drop=True)
ids        = [f"CLI-{i+1:05d}" for i in range(len(X_test_imp))]

clients = X_test_imp.copy()
clients.insert(0, "id", ids)
clients["class"] = y_test.values
clients.to_csv(CLIENTS_CSV, index=False)

print("\n" + "=" * 55)
print(f"  clients.csv guardado: {len(clients)} filas x {clients.shape[1]} cols")
print(f"  Rango de IDs:        CLI-00001 a CLI-{len(clients):05d}")
print(f"  Features del modelo: {X_test_imp.shape[1]}")
print(f"  Quiebras reales:     {y_test.sum()} ({y_test.mean()*100:.2f}%)")
print("=" * 55)
print(f"\n  Siguiente paso: python run_pipeline.py --from 3")
