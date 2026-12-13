"""Candidato XGBoost: construcción, walk-forward, búsqueda y entrenamiento final.

Aquí vive TODO el código para entrenar el modelo. El guardado en MLflow se
hace en tracking.py y la promoción a champion en registry.py.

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

    importancia = pd.Series(
        modelo.get_booster().get_score(importance_type="gain"), name="gain"
    ).sort_values(ascending=False)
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