"""Pruebas rápidas de las piezas que no dependen de MLflow ni de XGBoost."""

import numpy as np
import pandas as pd
import pytest

from src import config
from src.modeling import metrics
from src.modeling.validation import dividir_fold, generar_folds


def _pool_sintetico():
    filas = []
    for season in range(2017, 2025):
        for i in range(30):
            filas.append({"season": season, "target": i % 3})
    return pd.DataFrame(filas)


def test_folds_son_cronologicos_y_sin_solape():
    pool = _pool_sintetico()
    folds = generar_folds(pool)

    assert len(folds) == 8 - config.MIN_TEMPORADAS_TRAIN
    for fold in folds:
        train, val = dividir_fold(pool, fold)
        assert train["season"].max() < val["season"].min()
        assert set(train["season"]).isdisjoint(set(val["season"]))
        assert val["season"].nunique() == 1


def test_primer_fold_respeta_minimo_de_temporadas():
    folds = generar_folds(_pool_sintetico())
    assert len(folds[0]["train"]) == config.MIN_TEMPORADAS_TRAIN
    assert folds[0]["val"] == 2017 + config.MIN_TEMPORADAS_TRAIN


def test_rps_prediccion_perfecta_es_cero():
    y = np.array([0, 1, 2, 1])
    proba = np.eye(3)[y]
    assert metrics.rps(y, proba) == pytest.approx(0.0)


def test_metricas_prediccion_perfecta():
    y = np.array([0, 1, 2, 0, 1, 2])
    proba = np.clip(np.eye(3)[y], 1e-6, 1)
    m = metrics.calcular_metricas(y, proba)

    assert m["accuracy"] == pytest.approx(1.0)
    assert m["roc_auc"] == pytest.approx(1.0)
    assert m["f1"] == pytest.approx(1.0)
    assert m["log_loss"] < 1e-3


def test_metricas_por_clase_tienen_soporte():
    y = np.array([0, 0, 1, 2, 2, 2])
    proba = np.full((6, 3), 1 / 3)
    por_clase = metrics.calcular_metricas_por_clase(y, proba)

    assert por_clase["Local"]["soporte"] == 2
    assert por_clase["Empate"]["soporte"] == 1
    assert por_clase["Visitante"]["soporte"] == 3


def test_aplanar_por_clase_omite_soporte():
    plano = metrics.aplanar_por_clase({"Empate": {"f1": 0.2, "soporte": 9}}, "test_")
    assert plano == {"test_f1_empate": 0.2}


def test_validar_alias():
    pytest.importorskip("mlflow")
    pytest.importorskip("typer")
    from src.modeling.registry import _validate_alias

    assert _validate_alias(" Champion ") == "champion"
    for malo in ("latest", "v3", "con espacio", ""):
        with pytest.raises(ValueError):
            _validate_alias(malo)


# ---------------- búsqueda de hiperparámetros ----------------

def test_grid_recorre_todas_las_combinaciones_y_termina():
    from src.modeling.search import BusquedaGrid

    grid = BusquedaGrid({"a": [1, 2], "b": [10, 20, 30]})
    vistos = []
    while (params := grid.ask()) is not None:
        vistos.append(params)

    assert grid.n_trials == len(vistos) == 6
    assert {"a": 1, "b": 10} in vistos
    assert {"a": 2, "b": 30} in vistos


def test_crear_buscador_valida_metodo_y_n_trials():
    from src.modeling.search import crear_buscador

    with pytest.raises(ValueError):
        crear_buscador("random")
    with pytest.raises(ValueError):
        crear_buscador("grid", n_trials=5)       # n_trials solo aplica a optuna


def test_optuna_respeta_el_espacio_de_busqueda():
    pytest.importorskip("optuna")
    from src.modeling.search import BusquedaOptuna

    espacio = {
        "max_depth": {"type": "int", "low": 1, "high": 4},
        "subsample": {"type": "float", "low": 0.5, "high": 1.0},
        "reg_lambda": {"type": "float", "low": 0.1, "high": 10.0, "log": True},
    }
    busqueda = BusquedaOptuna(n_trials=6, espacio=espacio, semilla=0)

    for i in range(busqueda.n_trials):
        params = busqueda.ask()
        assert 1 <= params["max_depth"] <= 4
        assert 0.5 <= params["subsample"] <= 1.0
        assert 0.1 <= params["reg_lambda"] <= 10.0
        busqueda.tell(params, 1.0 - 0.01 * i)