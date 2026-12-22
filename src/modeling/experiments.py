"""Orquestación de experimentos: baselines -> búsqueda -> candidato.

Une validation.py (datos y folds), candidates*.py/baselines.py (entrenamiento)
y tracking.py (MLflow). No contiene lógica de modelado propia. Los nombres
(experimento, modelo, familia, métrica de selección) salen de config.py.

Familias de candidatos: "xgboost" (por defecto) y "logit" (regresión logística).
Cada familia define su grilla, su espacio de Optuna, sus parámetros por defecto
y sus funciones de entrenamiento; el resto del flujo es idéntico.
"""

from dataclasses import dataclass
from typing import Callable

from src import config
from src.modeling.baselines import BASELINES, evaluar_baseline
from src.modeling.candidates import (
    entrenar_candidato,
    entrenar_candidato_logit,
    entrenar_trial,
    entrenar_trial_logit,
)
from src.modeling.respaldo import respaldar_sin_fallar
from src.modeling.search import crear_buscador
from src.modeling.tracking import RegistroExperimentos
from src.modeling.validation import ContextoModelado

CRITERIO = (config.SELECTION_METRIC, config.SELECTION_DIRECTION)


@dataclass(frozen=True)
class Familia:
    model_name: str
    model_family: str
    grid: dict
    espacio: dict
    params_defecto: dict
    entrenar_trial: Callable
    entrenar_candidato: Callable


FAMILIAS = {
    "xgboost": Familia(
        model_name=config.MODEL_NAME,
        model_family=config.MODEL_FAMILY,
        grid=config.XGB_PARAM_GRID,
        espacio=config.XGB_OPTUNA_SPACE,
        params_defecto=config.XGB_PARAMS_POR_DEFECTO,
        entrenar_trial=entrenar_trial,
        entrenar_candidato=entrenar_candidato,
    ),
    "logit": Familia(
        model_name=config.LOGIT_MODEL_NAME,
        model_family=config.LOGIT_MODEL_FAMILY,
        grid=config.LOGIT_PARAM_GRID,
        espacio=config.LOGIT_OPTUNA_SPACE,
        params_defecto=config.LOGIT_PARAMS_POR_DEFECTO,
        entrenar_trial=entrenar_trial_logit,
        entrenar_candidato=entrenar_candidato_logit,
    ),
}


def _familia(nombre: str) -> Familia:
    try:
        return FAMILIAS[nombre.lower().strip()]
    except KeyError:
        raise ValueError(
            f"Familia desconocida: {nombre!r}. Usa una de: {', '.join(FAMILIAS)}."
        ) from None


def correr_baselines(registro: RegistroExperimentos, ctx: ContextoModelado) -> dict:
    """Evalúa prior y Elo logit con el mismo walk-forward y test que el candidato."""
    modelos = {
        nombre: (lambda out, fab=fabrica: evaluar_baseline(fab, ctx, out))
        for nombre, fabrica in BASELINES.items()
    }
    resultado = registro.baselines(ctx.manifest, modelos)
    respaldar_sin_fallar()
    return resultado


def correr_busqueda(
    registro: RegistroExperimentos,
    ctx: ContextoModelado,
    metodo: str,
    n_trials: int | None = None,
    familia: str = "xgboost",
) -> dict:
    """Búsqueda de hiperparámetros ('grid' u 'optuna'); selecciona solo con validación."""
    fam = _familia(familia)
    resultado = registro.search(
        ctx.manifest,
        fam.model_name,
        fam.model_family,
        crear_buscador(metodo, n_trials, grid=fam.grid, espacio=fam.espacio),
        lambda params, out: fam.entrenar_trial(params, ctx, out),
        CRITERIO,
        {},
    )
    respaldar_sin_fallar()
    return resultado


def correr_candidato(
    registro: RegistroExperimentos,
    ctx: ContextoModelado,
    params: dict | None = None,
    familia: str = "xgboost",
) -> dict:
    """Entrena el candidato final con `params` (o los de la familia) y lo guarda en MLflow."""
    fam = _familia(familia)
    params = params or fam.params_defecto
    resultado = registro.candidate(
        ctx.manifest,
        fam.model_name,
        fam.model_family,
        lambda out: fam.entrenar_candidato(params, ctx, out),
        {},
    )
    respaldar_sin_fallar()
    return resultado