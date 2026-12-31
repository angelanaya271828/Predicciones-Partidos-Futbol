"""Punto de entrada de entrenamiento (desde la raíz del proyecto).


    python -m src.modeling.train baselines
    python -m src.modeling.train search --method grid
    python -m src.modeling.train search --method optuna [--n-trials 50]
    python -m src.modeling.train candidate [--params '{"max_depth": 3, ...}']
    python -m src.modeling.train all --method optuna

Cada comando de modelado acepta --family xgboost (por defecto) o logit
(regresión logística), por ejemplo:
    python -m src.modeling.train search --method grid --family logit
    python -m src.modeling.train candidate --family logit --params '{"C": 0.05}'

Luego, para promover:
    python -m src.modeling.registry candidates
    python -m src.modeling.registry promote --run-id <ID> --reason "..." [--approve]
"""

import json
from enum import Enum

import typer

from src.modeling import experiments
from src.modeling.tracking import RegistroExperimentos
from src.modeling.validation import preparar_contexto

app = typer.Typer(help="Entrenamiento y registro de experimentos LaLiga.")


class MetodoBusqueda(str, Enum):
    grid = "grid"
    optuna = "optuna"


class FamiliaModelo(str, Enum):
    xgboost = "xgboost"
    logit = "logit"


OPCION_FAMILIA = typer.Option(
    FamiliaModelo.xgboost, "--family", "-f", help="Familia de modelo: xgboost o logit."
)
OPCION_METODO = typer.Option(..., "--method", "-m", help="Método de búsqueda: grid u optuna.")
OPCION_N_TRIALS = typer.Option(
    None, "--n-trials", help="Número de trials (solo optuna; por defecto OPTUNA_N_TRIALS)."
)


def _resumen_candidato(resultado: dict) -> dict:
    return {
        "run_id": resultado["run_id"],
        "parameters": resultado["parameters"],
        "metrics": {
            k: v for k, v in resultado["metrics"].items()
            if k in ("validation_log_loss", "validation_rps", "validation_roc_auc",
                     "test_log_loss", "test_rps", "test_roc_auc", "test_accuracy")
        },
    }


@app.command("baselines")
def baselines_cmd():
    """Evalúa los baselines (prior y Elo logit)."""
    ctx = preparar_contexto()
    reporte = experiments.correr_baselines(RegistroExperimentos(), ctx)
    typer.echo(json.dumps(
        {"parent_run_id": reporte["parent_run_id"], "data_version": reporte["data_version"]},
        indent=2,
    ))


@app.command("search")
def search_cmd(
    metodo: MetodoBusqueda = OPCION_METODO,
    n_trials: int | None = OPCION_N_TRIALS,
    familia: FamiliaModelo = OPCION_FAMILIA,
):
    """Búsqueda de hiperparámetros (solo validación), con grilla u Optuna."""
    ctx = preparar_contexto()
    reporte = experiments.correr_busqueda(
        RegistroExperimentos(), ctx, metodo.value, n_trials, familia.value
    )
    typer.echo(json.dumps(
        {k: reporte[k] for k in
         ("parent_run_id", "search_method", "best_trial_index", "best_trial_run_id",
          "best_value", "best_parameters")},
        indent=2,
    ))


@app.command("candidate")
def candidate_cmd(
    params: str = typer.Option(
        None,
        help="Hiperparámetros en JSON; por defecto XGB_PARAMS_POR_DEFECTO o "
             "LOGIT_PARAMS_POR_DEFECTO según la familia.",
    ),
    familia: FamiliaModelo = OPCION_FAMILIA,
):
    """Entrena el candidato final y lo guarda en MLflow."""
    ctx = preparar_contexto()
    parametros = json.loads(params) if params else None
    resultado = experiments.correr_candidato(
        RegistroExperimentos(), ctx, parametros, familia.value
    )
    typer.echo(json.dumps(_resumen_candidato(resultado), indent=2, ensure_ascii=False))


@app.command("all")
def all_cmd(
    metodo: MetodoBusqueda = OPCION_METODO,
    n_trials: int | None = OPCION_N_TRIALS,
    familia: FamiliaModelo = OPCION_FAMILIA,
):
    """Baselines -> búsqueda -> candidato con los mejores hiperparámetros."""
    ctx = preparar_contexto()
    registro = RegistroExperimentos()

    experiments.correr_baselines(registro, ctx)
    busqueda = experiments.correr_busqueda(
        registro, ctx, metodo.value, n_trials, familia.value
    )
    resultado = experiments.correr_candidato(
        registro, ctx, busqueda["best_parameters"], familia.value
    )

    typer.echo(json.dumps(_resumen_candidato(resultado), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    app()