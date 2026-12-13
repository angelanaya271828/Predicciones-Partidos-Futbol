"""Orquestación de experimentos: baselines -> búsqueda -> candidato.

Une validation.py (datos y folds), candidates.py/baselines.py (entrenamiento)
y tracking.py (MLflow). No contiene lógica de modelado propia. Los nombres
(experimento, modelo, familia, métrica de selección) salen de config.py.
"""

from src import config
from src.modeling.baselines import BASELINES, evaluar_baseline
from src.modeling.candidates import entrenar_candidato, entrenar_trial
from src.modeling.search import crear_buscador
from src.modeling.tracking import RegistroExperimentos
from src.modeling.validation import ContextoModelado

CRITERIO = (config.SELECTION_METRIC, config.SELECTION_DIRECTION)


def correr_baselines(registro: RegistroExperimentos, ctx: ContextoModelado) -> dict:
    """Evalúa prior y Elo logit con el mismo walk-forward y test que el candidato."""
    modelos = {
        nombre: (lambda out, fab=fabrica: evaluar_baseline(fab, ctx, out))
        for nombre, fabrica in BASELINES.items()
    }
    return registro.baselines(ctx.manifest, modelos)


def correr_busqueda(
    registro: RegistroExperimentos,
    ctx: ContextoModelado,
    metodo: str,
    n_trials: int | None = None,
) -> dict:
    """Búsqueda de hiperparámetros ('grid' u 'optuna'); selecciona solo con validación."""
    return registro.search(
        ctx.manifest,
        config.MODEL_NAME,
        config.MODEL_FAMILY,
        crear_buscador(metodo, n_trials),
        lambda params, out: entrenar_trial(params, ctx, out),
        CRITERIO,
        {},
    )


def correr_candidato(
    registro: RegistroExperimentos, ctx: ContextoModelado, params: dict | None = None
) -> dict:
    """Entrena el candidato final con `params` (o los de config) y lo guarda en MLflow."""
    params = params or config.XGB_PARAMS_POR_DEFECTO
    return registro.candidate(
        ctx.manifest,
        config.MODEL_NAME,
        config.MODEL_FAMILY,
        lambda out: entrenar_candidato(params, ctx, out),
        {},
    )