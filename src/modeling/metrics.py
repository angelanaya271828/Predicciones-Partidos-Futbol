"""Métricas para clasificación 1X2 (local / empate / visitante).

- log_loss y rps evalúan la calidad de las probabilidades.
- roc_auc y pr_auc son one-vs-rest con promedio macro (usan probabilidades).
- accuracy, f1, precision y recall usan la clase predicha (argmax);
  f1, precision y recall son promedio macro.
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src import config

CLASES = config.CLASES


def _normalizar(proba) -> np.ndarray:
    """Convierte a float64 y fuerza que cada fila sume exactamente 1."""
    proba = np.asarray(proba, dtype=float)
    return proba / proba.sum(axis=1, keepdims=True)


def rps(y, proba) -> float:
    """Ranked Probability Score para resultados ordenados L < E < V."""
    real = np.eye(3)[y]
    acum_p = np.cumsum(proba, axis=1)[:, :2]
    acum_r = np.cumsum(real, axis=1)[:, :2]
    return float(np.mean(np.sum((acum_p - acum_r) ** 2, axis=1) / 2))


def calcular_metricas(y, proba) -> dict:
    """Métricas globales de las tres clases."""
    proba = _normalizar(proba)
    y = np.asarray(y)
    pred = proba.argmax(axis=1)
    real = np.eye(3)[y]

    pr_auc = np.mean(
        [average_precision_score(real[:, k], proba[:, k]) for k in range(3)]
    )

    return {
        "log_loss": float(log_loss(y, proba, labels=[0, 1, 2])),
        "rps": rps(y, proba),
        "accuracy": float(accuracy_score(y, pred)),
        "roc_auc": float(
            roc_auc_score(y, proba, multi_class="ovr", average="macro", labels=[0, 1, 2])
        ),
        "pr_auc": float(pr_auc),
        "f1": float(f1_score(y, pred, average="macro", labels=[0, 1, 2], zero_division=0)),
        "precision": float(
            precision_score(y, pred, average="macro", labels=[0, 1, 2], zero_division=0)
        ),
        "recall": float(
            recall_score(y, pred, average="macro", labels=[0, 1, 2], zero_division=0)
        ),
    }


def calcular_metricas_por_clase(y, proba) -> dict:
    """Las mismas métricas, desglosadas por clase."""
    proba = _normalizar(proba)
    y = np.asarray(y)
    pred = proba.argmax(axis=1)
    real = np.eye(3)[y]

    resultado = {}
    for k, nombre in enumerate(CLASES):
        resultado[nombre] = {
            "roc_auc": float(roc_auc_score(real[:, k], proba[:, k])),
            "pr_auc": float(average_precision_score(real[:, k], proba[:, k])),
            "f1": float(f1_score(real[:, k], pred == k, zero_division=0)),
            "precision": float(precision_score(real[:, k], pred == k, zero_division=0)),
            "recall": float(recall_score(real[:, k], pred == k, zero_division=0)),
            "soporte": int(real[:, k].sum()),
        }
    return resultado


def promediar_metricas(lista, ignorar=("temporada_val",)) -> dict:
    """Promedia una lista de diccionarios de métricas (p. ej. los folds)."""
    claves = [k for k in lista[0] if k not in ignorar]
    return {k: float(np.mean([m[k] for m in lista])) for k in claves}


def con_prefijo(metricas: dict, prefijo: str) -> dict:
    return {f"{prefijo}{k}": float(v) for k, v in metricas.items()}


def aplanar_por_clase(por_clase: dict, prefijo: str) -> dict:
    """{'Empate': {'f1': .2}} -> {'test_f1_empate': .2} (sin el soporte)."""
    plano = {}
    for clase, metricas in por_clase.items():
        for nombre, valor in metricas.items():
            if nombre == "soporte":
                continue
            plano[f"{prefijo}{nombre}_{clase.lower()}"] = float(valor)
    return plano