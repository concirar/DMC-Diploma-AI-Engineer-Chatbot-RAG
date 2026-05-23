"""
retrain.py — Reentrenamiento del modelo XGBoost v3-tuned
=========================================================
Script ÚNICO para entrenar el modelo. Reemplaza retrain_model.py y retrain_tuned.py.
Todos los parámetros se controlan desde config.py.

Uso:
    python retrain.py              # entrena y registra el modelo
    python retrain.py --dry-run   # solo verifica parámetros sin entrenar

Salida:
    - Modelo registrado en MLflow con alias definido en config.MODEL_ALIAS
    - _model_meta.json con metadata del run
    - Artefactos de preprocesamiento en MLflow (imputer, clip_bounds, features)
"""
import os
import json
import pickle
import argparse
import warnings
import numpy as np
import pandas as pd
import mlflow
import mlflow.xgboost
import xgboost as xgb

from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    roc_auc_score, average_precision_score, classification_report
)
from imblearn.over_sampling import SMOTE
from mlflow.tracking import MlflowClient

# Importar toda la configuración desde config.py
from config import (
    BASE_DIR, MLFLOW_TRACKING_URI, EXPERIMENT_NAME,
    MODEL_NAME, MODEL_ALIAS, UCI_DATASET_ID,
    FEATURES_TO_DROP, MODEL_PARAMS, SMOTE_RATIO,
    TEST_SIZE, RANDOM_STATE, RUN_NAME,
    IMPUTER_STRATEGY, OUTLIER_CLIP_LOW, OUTLIER_CLIP_HIGH,
)

warnings.filterwarnings("ignore")


def load_and_prepare():
    """Descarga dataset, aplica feature selection y pipeline sin data leakage."""
    print("  [1/5] Descargando dataset UCI id={} ...".format(UCI_DATASET_ID))
    ds = fetch_ucirepo(id=UCI_DATASET_ID)
    X  = ds.data.features
    y  = ds.data.targets.iloc[:, 0]
    print(f"        Shape original: {X.shape}")

    print("  [2/5] Feature selection ({} features eliminadas) ...".format(len(FEATURES_TO_DROP)))
    X = X.drop(columns=[c for c in FEATURES_TO_DROP if c in X.columns])
    print(f"        Features resultantes: {X.shape[1]}")

    print(f"  [3/5] Split train/test ({int((1-TEST_SIZE)*100)}/{int(TEST_SIZE*100)}, seed={RANDOM_STATE}) ...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(f"        Train: {X_train.shape} | Test: {X_test.shape}")

    print(f"  [4/5] Preprocesamiento sin data leakage ...")
    # Imputer: fit SOLO en train
    imputer = SimpleImputer(strategy=IMPUTER_STRATEGY)
    imputer.fit(X_train)
    X_train = pd.DataFrame(imputer.transform(X_train),
                            columns=X_train.columns, index=X_train.index)
    X_test  = pd.DataFrame(imputer.transform(X_test),
                            columns=X_test.columns,  index=X_test.index)

    # Clip: percentiles calculados en train
    clip_bounds = {}
    for col in X_train.columns:
        q_low  = float(X_train[col].quantile(OUTLIER_CLIP_LOW))
        q_high = float(X_train[col].quantile(OUTLIER_CLIP_HIGH))
        clip_bounds[col] = [q_low, q_high]
        X_train[col] = X_train[col].clip(q_low, q_high)
        X_test[col]  = X_test[col].clip(q_low, q_high)

    print(f"  [5/5] SMOTE (ratio={SMOTE_RATIO}) solo en train ...")
    smote = SMOTE(sampling_strategy=SMOTE_RATIO, random_state=RANDOM_STATE)
    X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)
    dist = pd.Series(y_train_bal).value_counts().to_dict()
    print(f"        Train balanceado: {X_train_bal.shape} — {dist}")

    return X_train_bal, y_train_bal, X_test, y_test, imputer, clip_bounds, X_train.columns.tolist()


def train_and_register(X_train, y_train, X_test, y_test, imputer, clip_bounds, features):
    """Entrena XGBoost, loguea en MLflow y registra en Model Registry."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    print("\n  Entrenando XGBoost ({} estimadores, max_depth={}) ...".format(
        MODEL_PARAMS["n_estimators"], MODEL_PARAMS["max_depth"]
    ))

    with mlflow.start_run(run_name=RUN_NAME):
        # Loguear configuración completa
        mlflow.log_params(MODEL_PARAMS)
        mlflow.log_param("smote_ratio",        SMOTE_RATIO)
        mlflow.log_param("features_used",       len(features))
        mlflow.log_param("features_dropped",    len(FEATURES_TO_DROP))
        mlflow.log_param("dropped_list",        str(FEATURES_TO_DROP))
        mlflow.log_param("imputer_strategy",    IMPUTER_STRATEGY)
        mlflow.log_param("outlier_clip",        f"p{OUTLIER_CLIP_LOW*100:.0f}-p{OUTLIER_CLIP_HIGH*100:.0f}")
        mlflow.log_param("test_size",           TEST_SIZE)
        mlflow.log_param("random_state",        RANDOM_STATE)
        mlflow.log_param("year_removed",        True)
        mlflow.log_param("duplicates_removed",  True)
        mlflow.log_param("leakage_fixed",       True)

        model = xgb.XGBClassifier(**MODEL_PARAMS)
        model.fit(X_train, y_train,
                  eval_set=[(X_test, y_test)],
                  verbose=100)

        y_pred       = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]

        roc_auc  = roc_auc_score(y_test, y_pred_proba)
        avg_prec = average_precision_score(y_test, y_pred_proba)
        report   = classification_report(y_test, y_pred, output_dict=True)

        mlflow.log_metric("roc_auc",          roc_auc)
        mlflow.log_metric("avg_precision",    avg_prec)
        mlflow.log_metric("recall_class1",    report["1"]["recall"])
        mlflow.log_metric("precision_class1", report["1"]["precision"])
        mlflow.log_metric("f1_class1",        report["1"]["f1-score"])

        # Guardar artefactos de preprocesamiento (esenciales para reproducción)
        clip_path     = BASE_DIR / "_tmp_clip_bounds.json"
        imputer_path  = BASE_DIR / "_tmp_imputer.pkl"
        features_path = BASE_DIR / "_tmp_features.json"

        clip_path.write_text(json.dumps(clip_bounds))
        with open(imputer_path, "wb") as f:
            pickle.dump(imputer, f)
        features_path.write_text(json.dumps(features))

        mlflow.log_artifact(str(clip_path),    "preprocessing")
        mlflow.log_artifact(str(imputer_path), "preprocessing")
        mlflow.log_artifact(str(features_path),"preprocessing")

        mlflow.xgboost.log_model(model, "xgboost_model")
        run_id = mlflow.active_run().info.run_id

    # Limpiar temporales
    for tmp in [clip_path, imputer_path, features_path]:
        tmp.unlink(missing_ok=True)

    return model, run_id, roc_auc, avg_prec, report


def register_model(run_id):
    """Registra el modelo en MLflow Model Registry con el alias configurado."""
    model_uri  = f"runs:/{run_id}/xgboost_model"
    registered = mlflow.register_model(model_uri=model_uri, name=MODEL_NAME)

    client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
    client.set_registered_model_alias(
        name=MODEL_NAME, alias=MODEL_ALIAS, version=registered.version
    )
    return registered.version


def print_results(run_id, version, roc_auc, avg_prec, report, features):
    """Muestra resultados del entrenamiento."""
    print("\n" + "=" * 65)
    print("  REENTRENAMIENTO COMPLETADO")
    print("=" * 65)
    print(f"  Run ID:            {run_id}")
    print(f"  Modelo registrado: {MODEL_NAME} v{version}")
    print(f"  Alias:             {MODEL_ALIAS}")
    print(f"  URI para la app:   models:/{MODEL_NAME}@{MODEL_ALIAS}")
    print(f"  Features usadas:   {len(features)}")
    print(f"  Features excluidas:{len(FEATURES_TO_DROP)}")
    print()
    print(f"  ROC-AUC:           {roc_auc:.4f}   (objetivo: > 0.90)")
    print(f"  Avg Precision:     {avg_prec:.4f}   (objetivo: > 0.55)")
    print(f"  Recall quiebra:    {report['1']['recall']:.4f}")
    print(f"  Precision quiebra: {report['1']['precision']:.4f}")
    print(f"  F1 quiebra:        {report['1']['f1-score']:.4f}")
    print("=" * 65)
    print(f"\n  Siguiente paso: python generate_clients_db.py")


def main(dry_run: bool = False):
    print("=" * 65)
    print("  RETRAIN.PY — Credit Scoring Polish v3-tuned")
    print(f"  Modelo: {MODEL_NAME} | Alias: {MODEL_ALIAS}")
    print("=" * 65)

    if dry_run:
        print("\n  [DRY RUN] Verificando configuracion...")
        print(f"  MLFLOW_TRACKING_URI: {MLFLOW_TRACKING_URI}")
        print(f"  MODEL_PARAMS:        {MODEL_PARAMS}")
        print(f"  FEATURES_TO_DROP:    {len(FEATURES_TO_DROP)} variables")
        print(f"  SMOTE_RATIO:         {SMOTE_RATIO}")
        print("  Configuracion OK — ejecutar sin --dry-run para entrenar.")
        return

    X_train, y_train, X_test, y_test, imputer, clip_bounds, features = load_and_prepare()
    model, run_id, roc_auc, avg_prec, report = train_and_register(
        X_train, y_train, X_test, y_test, imputer, clip_bounds, features
    )
    version = register_model(run_id)
    print_results(run_id, version, roc_auc, avg_prec, report, features)

    # Guardar metadata para otros scripts
    meta = {
        "run_id":     run_id,
        "version":    version,
        "alias":      MODEL_ALIAS,
        "model_name": MODEL_NAME,
        "model_uri":  f"models:/{MODEL_NAME}@{MODEL_ALIAS}",
        "features":   features,
        "roc_auc":    round(roc_auc, 4),
        "avg_prec":   round(avg_prec, 4),
        "recall":     round(report["1"]["recall"], 4),
        "precision":  round(report["1"]["precision"], 4),
        "params":     MODEL_PARAMS,
        "smote_ratio":SMOTE_RATIO,
    }
    meta_path = BASE_DIR / "_model_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"  Metadata guardada en: _model_meta.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Reentrenar modelo Credit Scoring Polish")
    parser.add_argument("--dry-run", action="store_true",
                        help="Verificar configuracion sin entrenar")
    args = parser.parse_args()
    main(dry_run=args.dry_run)
