"""Candidatos (XGBoost y regresión logística): walk-forward, búsqueda y entrenamiento final.

Aquí vive TODO el código para entrenar el modelo. El guardado en MLflow se
hace en tracking.py y la promoción a champion en registry.py.

Cada familia expone la misma pareja de funciones (entrenar_trial* y
entrenar_candidato*) y devuelve un ResultadoModelo; experiments.py las elige
según la familia. Ambas usan los datos de todas las ligas del consolidado.

Selección: el número de árboles y los hiperparámetros se eligen SOLO con la
métrica de validación (log loss promedio del walk-forward). El test se calcula
una vez, con el modelo final, y es únicamente de reporte.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import config
from src.modeling.metrics import (
    aplanar_por_clase,
    calcular_metricas,
    calcular_metricas_por_clase,
    con_prefijo,
    promediar_metricas,
)
from src.modeling.validation import ContextoModelado, dividir_fold, matriz


@dataclass
class ResultadoModelo:
    """Resultado común de baselines, trials y candidatos (lo consume tracking.py)."""

    model_name: str
    metrics: dict
    parameters: dict
    artifacts: list
    fold_metrics: list = field(default_factory=list)
    estimator: Any = None
    input_example: pd.DataFrame | None = None


# ============================================================
# 1. MODELO Y GRILLA
# ============================================================

def crear_xgb(params: dict, n_estimators: int) -> xgb.XGBClassifier:
    return xgb.XGBClassifier(
        objective="multi:softprob",
        eval_metric="mlogloss",
        tree_method="hist",
        learning_rate=config.XGB_LEARNING_RATE,
        n_estimators=n_estimators,
        random_state=config.RANDOM_STATE,
        n_jobs=-1,
        **params,
    )


# ============================================================
# 2. WALK-FORWARD
# ============================================================

def evaluar_walk_forward_xgb(ctx: ContextoModelado, params: dict) -> dict:
    """
    Entrena un modelo por fold con el tope de árboles y guarda la curva de
    log loss de validación. El número de árboles elegido minimiza el promedio
    de las curvas de TODOS los folds (no se ajusta a uno solo). Las métricas
    por fold se calculan con ese número de árboles, sin reentrenar.
    """

    modelos, curvas = [], []

    for fold in ctx.folds:
        train, val = dividir_fold(ctx.pool, fold)

        modelo = crear_xgb(params, config.XGB_N_ESTIMATORS_MAX)
        modelo.fit(
            matriz(train, ctx.columnas), train["target"].values,
            eval_set=[(matriz(val, ctx.columnas), val["target"].values)],
            verbose=False,
        )

        curvas.append(modelo.evals_result()["validation_0"]["mlogloss"])
        modelos.append((fold, modelo, val))

    curva = np.mean(curvas, axis=0)
    mejor = int(np.argmin(curva)) + 1

    por_fold = []
    for fold, modelo, val in modelos:
        proba = modelo.predict_proba(
            matriz(val, ctx.columnas), iteration_range=(0, mejor)
        )
        metricas = calcular_metricas(val["target"].values, proba)
        metricas["temporada_val"] = int(fold["val"])
        por_fold.append(metricas)

    return {
        "mejor_iteracion": mejor,
        "curva": curva,
        "por_fold": por_fold,
        "promedio": promediar_metricas(por_fold),
    }


def _guardar_validacion(wf: dict, output_dir: Path) -> list:
    """Curva de validación y métricas por fold como artefactos."""

    output_dir.mkdir(parents=True, exist_ok=True)

    curva_path = output_dir / "curva_validacion.csv"
    pd.DataFrame({
        "n_arboles": np.arange(1, len(wf["curva"]) + 1),
        "val_log_loss_promedio": wf["curva"],
    }).to_csv(curva_path, index=False)

    folds_path = output_dir / "validacion_por_fold.json"
    folds_path.write_text(
        json.dumps(wf["por_fold"], indent=2, ensure_ascii=False) + "\n"
    )

    return [curva_path, folds_path]


# ============================================================
# 3. TRIAL DE BÚSQUEDA (solo validación)
# ============================================================

def entrenar_trial(params: dict, ctx: ContextoModelado, output_dir: Path) -> ResultadoModelo:
    """Evalúa una combinación de hiperparámetros. No toca el test."""

    wf = evaluar_walk_forward_xgb(ctx, params)

    return ResultadoModelo(
        model_name=config.MODEL_NAME,
        metrics=con_prefijo(wf["promedio"], "validation_"),
        parameters={
            **params,
            "n_estimators": wf["mejor_iteracion"],
            "learning_rate": config.XGB_LEARNING_RATE,
        },
        artifacts=_guardar_validacion(wf, output_dir),
        fold_metrics=wf["por_fold"],
    )


# ============================================================
# 4. CANDIDATO FINAL
# ============================================================

def entrenar_candidato(params: dict, ctx: ContextoModelado, output_dir: Path) -> ResultadoModelo:
    """
    1. Walk-forward con los parámetros elegidos (métricas de validación).
    2. Reentrena con todo el pool y evalúa UNA vez en test (solo reporte).
    """

    output_dir.mkdir(parents=True, exist_ok=True)

    wf = evaluar_walk_forward_xgb(ctx, params)
    mejor = wf["mejor_iteracion"]

    modelo = crear_xgb(params, mejor)
    modelo.fit(
        matriz(ctx.pool, ctx.columnas), ctx.pool["target"].values, verbose=False
    )

    y_test = ctx.test["target"].values
    proba_test = modelo.predict_proba(matriz(ctx.test, ctx.columnas))

    test_global = calcular_metricas(y_test, proba_test)
    test_por_clase = calcular_metricas_por_clase(y_test, proba_test)

    metrics = {
        **con_prefijo(wf["promedio"], "validation_"),
        **con_prefijo(test_global, "test_"),            # solo reporte
        **aplanar_por_clase(test_por_clase, "test_"),
    }

    # ---- Artefactos ----
    artefactos = _guardar_validacion(wf, output_dir)

    importancia = (
        pd.Series(modelo.get_booster().get_score(importance_type="gain"), name="gain")
        .reindex(ctx.columnas, fill_value=0.0)
        .sort_values(ascending=False)
    )
    importancia_path = output_dir / "importancia_variables.csv"
    importancia.rename_axis("variable").reset_index().to_csv(importancia_path, index=False)

    clase_path = output_dir / "test_por_clase.json"
    clase_path.write_text(json.dumps(test_por_clase, indent=2, ensure_ascii=False) + "\n")

    features_path = output_dir / "features.json"
    features_path.write_text(
        json.dumps({"features": ctx.columnas}, indent=2, ensure_ascii=False) + "\n"
    )

    folds_path = output_dir / "folds.json"
    folds_path.write_text(json.dumps({
        "folds": ctx.folds,
        "temporada_test": config.TEMPORADA_TEST,
    }, indent=2) + "\n")

    return ResultadoModelo(
        model_name=config.MODEL_NAME,
        metrics=metrics,
        parameters={
            **params,
            "n_estimators": mejor,
            "learning_rate": config.XGB_LEARNING_RATE,
        },
        artifacts=[*artefactos, importancia_path, clase_path, features_path, folds_path],
        fold_metrics=wf["por_fold"],
        estimator=modelo,
        input_example=matriz(ctx.pool, ctx.columnas).head(5),
    )


# ============================================================
# 5. REGRESIÓN LOGÍSTICA
# ============================================================
# La regresión logística no tolera NaN y es sensible a la escala, por lo que el
# modelo es un Pipeline (imputación por mediana -> estandarización -> logit).
# Al ir todo dentro del pipeline, la mediana y la media/desviación se calculan
# SOLO con el train de cada fold (sin fuga hacia validación o test).
# No hay "número de árboles": el hiperparámetro principal es C.

def _matriz_logit(df: pd.DataFrame, columnas: list) -> pd.DataFrame:
    """Features como DataFrame float64 sin infinitos (el pipeline guarda los nombres)."""
    X = matriz(df, columnas)
    if not isinstance(X, pd.DataFrame):
        X = pd.DataFrame(X, columns=columnas, index=df.index)
    return X.astype("float64").replace([np.inf, -np.inf], np.nan)


def crear_logit(params: dict) -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scaler", StandardScaler()),
        ("logit", LogisticRegression(
            max_iter=config.LOGIT_MAX_ITER,
            random_state=config.RANDOM_STATE,
            **params,
        )),
    ])


def evaluar_walk_forward_logit(ctx: ContextoModelado, params: dict) -> dict:
    """Un modelo por fold (train expansivo -> validación en la temporada siguiente)."""

    por_fold = []
    for fold in ctx.folds:
        train, val = dividir_fold(ctx.pool, fold)

        modelo = crear_logit(params).fit(
            _matriz_logit(train, ctx.columnas), train["target"].values
        )
        proba = modelo.predict_proba(_matriz_logit(val, ctx.columnas))

        metricas = calcular_metricas(val["target"].values, proba)
        metricas["temporada_val"] = int(fold["val"])
        por_fold.append(metricas)

    return {"por_fold": por_fold, "promedio": promediar_metricas(por_fold)}


def _guardar_validacion_logit(wf: dict, output_dir: Path) -> list:
    output_dir.mkdir(parents=True, exist_ok=True)
    folds_path = output_dir / "validacion_por_fold.json"
    folds_path.write_text(
        json.dumps(wf["por_fold"], indent=2, ensure_ascii=False) + "\n"
    )
    return [folds_path]


def entrenar_trial_logit(params: dict, ctx: ContextoModelado, output_dir: Path) -> ResultadoModelo:
    """Evalúa un valor de hiperparámetros. No toca el test."""

    wf = evaluar_walk_forward_logit(ctx, params)

    return ResultadoModelo(
        model_name=config.LOGIT_MODEL_NAME,
        metrics=con_prefijo(wf["promedio"], "validation_"),
        parameters={**params, "max_iter": config.LOGIT_MAX_ITER},
        artifacts=_guardar_validacion_logit(wf, output_dir),
        fold_metrics=wf["por_fold"],
    )


def entrenar_candidato_logit(params: dict, ctx: ContextoModelado, output_dir: Path) -> ResultadoModelo:
    """
    1. Walk-forward con los parámetros elegidos (métricas de validación).
    2. Reentrena con todo el pool y evalúa UNA vez en test (solo reporte).
    """

    output_dir.mkdir(parents=True, exist_ok=True)

    wf = evaluar_walk_forward_logit(ctx, params)

    X_pool = _matriz_logit(ctx.pool, ctx.columnas)
    modelo = crear_logit(params).fit(X_pool, ctx.pool["target"].values)

    y_test = ctx.test["target"].values
    proba_test = modelo.predict_proba(_matriz_logit(ctx.test, ctx.columnas))

    test_global = calcular_metricas(y_test, proba_test)
    test_por_clase = calcular_metricas_por_clase(y_test, proba_test)

    metrics = {
        **con_prefijo(wf["promedio"], "validation_"),
        **con_prefijo(test_global, "test_"),            # solo reporte
        **aplanar_por_clase(test_por_clase, "test_"),
    }

    # ---- Artefactos ----
    artefactos = _guardar_validacion_logit(wf, output_dir)

    # Coeficientes sobre variables estandarizadas: comparables entre variables.
    coef = modelo.named_steps["logit"].coef_                      # (3, n_features)
    tabla = pd.DataFrame(
        coef.T,
        index=ctx.columnas,
        columns=[f"coef_{c.lower()}" for c in config.CLASES],
    )
    coef_path = output_dir / "coeficientes.csv"
    tabla.rename_axis("variable").reset_index().to_csv(coef_path, index=False)

    # Equivalente a importancia_variables.csv de XGBoost (columna distinta: no es "gain").
    importancia = tabla.abs().mean(axis=1).sort_values(ascending=False)
    importancia_path = output_dir / "importancia_variables.csv"
    importancia.rename("abs_coef_medio").rename_axis("variable").reset_index().to_csv(
        importancia_path, index=False
    )

    clase_path = output_dir / "test_por_clase.json"
    clase_path.write_text(json.dumps(test_por_clase, indent=2, ensure_ascii=False) + "\n")

    features_path = output_dir / "features.json"
    features_path.write_text(
        json.dumps({"features": ctx.columnas}, indent=2, ensure_ascii=False) + "\n"
    )

    folds_path = output_dir / "folds.json"
    folds_path.write_text(json.dumps({
        "folds": ctx.folds,
        "temporada_test": config.TEMPORADA_TEST,
    }, indent=2) + "\n")

    return ResultadoModelo(
        model_name=config.LOGIT_MODEL_NAME,
        metrics=metrics,
        parameters={**params, "max_iter": config.LOGIT_MAX_ITER},
        artifacts=[*artefactos, coef_path, importancia_path, clase_path,
                   features_path, folds_path],
        fold_metrics=wf["por_fold"],
        estimator=modelo,
        input_example=X_pool.head(5),
    )