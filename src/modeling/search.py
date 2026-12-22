"""Estrategias de búsqueda de hiperparámetros: grilla y Optuna.

Las dos exponen la misma interfaz (ask / tell), que consume
tracking.RegistroExperimentos.search. Así el registro en MLflow no cambia
según el método: siempre hay un run padre por búsqueda y un hijo por trial.

    metodo        "grid" u "optuna" (se registra como parámetro y etiqueta)
    n_trials      número de combinaciones que se van a evaluar
    describir()   espacio de búsqueda en un dict serializable a JSON
    ask()         siguiente combinación (dict) o None si ya no hay más
    tell(p, v)    reporta el valor de la métrica de selección de esa combinación
    fail(p)       avisa que el trial falló (para que Optuna lo marque)
    finalizar(d)  escribe artefactos propios del método y devuelve sus rutas

La búsqueda solo ve la métrica de validación; el test nunca interviene.
"""

import json
from itertools import product
from pathlib import Path

from src import config

METODOS = ("grid", "optuna")


# ============================================================
# 1. GRILLA
# ============================================================

class BusquedaGrid:
    """Todas las combinaciones de config.XGB_PARAM_GRID."""

    metodo = "grid"

    def __init__(self, grid: dict | None = None):
        self._grid = grid or config.XGB_PARAM_GRID
        nombres = list(self._grid)
        self._combinaciones = [
            dict(zip(nombres, valores))
            for valores in product(*self._grid.values())
        ]
        self._siguiente = 0
        self.n_trials = len(self._combinaciones)

    def describir(self) -> dict:
        return {"metodo": self.metodo, "grid": self._grid}

    def ask(self) -> dict | None:
        if self._siguiente >= len(self._combinaciones):
            return None
        params = dict(self._combinaciones[self._siguiente])
        self._siguiente += 1
        return params

    def tell(self, params: dict, valor: float) -> None:
        pass

    def fail(self, params: dict) -> None:
        pass

    def finalizar(self, output_dir: Path) -> list:
        return []


# ============================================================
# 2. OPTUNA
# ============================================================

class BusquedaOptuna:
    """
    Búsqueda bayesiana con Optuna (sampler TPE, con semilla fija).

    El espacio sale de config.XGB_OPTUNA_SPACE. Cada parámetro es un dict:
        {"type": "int" | "float", "low": ..., "high": ..., "log": bool}
        {"type": "categorical", "choices": [...]}
    """

    metodo = "optuna"

    def __init__(
        self,
        n_trials: int | None = None,
        espacio: dict | None = None,
        semilla: int | None = None,
    ):
        try:
            import optuna
        except ImportError as exc:
            raise ImportError(
                "Falta optuna. Instálalo con: pip install optuna"
            ) from exc

        self._optuna = optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)   # el progreso lo imprime tracking

        self.n_trials = int(n_trials or config.OPTUNA_N_TRIALS)
        self._espacio = espacio or config.XGB_OPTUNA_SPACE
        self._semilla = config.OPTUNA_SEED if semilla is None else semilla

        self._study = optuna.create_study(
            direction="minimize" if config.SELECTION_DIRECTION == "min" else "maximize",
            sampler=optuna.samplers.TPESampler(seed=self._semilla),
        )
        self._trial = None

    def describir(self) -> dict:
        return {
            "metodo": self.metodo,
            "sampler": "TPE",
            "n_trials": self.n_trials,
            "seed": self._semilla,
            "espacio": self._espacio,
        }

    @staticmethod
    def _sugerir(trial, nombre: str, spec: dict):
        tipo = spec["type"]
        if tipo == "int":
            return trial.suggest_int(
                nombre, spec["low"], spec["high"], log=spec.get("log", False)
            )
        if tipo == "float":
            valor = trial.suggest_float(
                nombre, spec["low"], spec["high"], log=spec.get("log", False)
            )
            return round(valor, 5)
        if tipo == "categorical":
            return trial.suggest_categorical(nombre, spec["choices"])
        raise ValueError(f"Tipo de parámetro desconocido para {nombre!r}: {tipo!r}")

    def ask(self) -> dict | None:
        self._trial = self._study.ask()
        return {
            nombre: self._sugerir(self._trial, nombre, spec)
            for nombre, spec in self._espacio.items()
        }

    def tell(self, params: dict, valor: float) -> None:
        self._study.tell(self._trial, valor)
        self._trial = None

    def fail(self, params: dict) -> None:
        if self._trial is not None:
            self._study.tell(self._trial, state=self._optuna.trial.TrialState.FAIL)
            self._trial = None

    def finalizar(self, output_dir: Path) -> list:
        """Historial de trials y, si es posible, la importancia de cada parámetro."""
        output_dir.mkdir(parents=True, exist_ok=True)
        artefactos = []

        trials_path = output_dir / "optuna_trials.csv"
        self._study.trials_dataframe().to_csv(trials_path, index=False)
        artefactos.append(trials_path)

        try:
            importancias = self._optuna.importance.get_param_importances(self._study)
        except Exception:
            importancias = None        # pocos trials o parámetros sin variación

        if importancias:
            imp_path = output_dir / "optuna_importancia_parametros.json"
            imp_path.write_text(json.dumps(importancias, indent=2) + "\n")
            artefactos.append(imp_path)

        return artefactos


# ============================================================
# 3. FÁBRICA
# ============================================================

def crear_buscador(
    metodo: str,
    n_trials: int | None = None,
    grid: dict | None = None,
    espacio: dict | None = None,
):
    """Devuelve la estrategia de búsqueda pedida ('grid' u 'optuna').

    `grid` y `espacio` permiten usar los de otra familia de modelos; si no se
    pasan, se usan los de XGBoost (comportamiento anterior).
    """

    metodo = metodo.lower().strip()

    if metodo == "grid":
        if n_trials is not None:
            raise ValueError(
                "--n-trials solo aplica a optuna: la grilla evalúa todas sus combinaciones."
            )
        return BusquedaGrid(grid)

    if metodo == "optuna":
        return BusquedaOptuna(n_trials=n_trials, espacio=espacio)

    raise ValueError(
        f"Método de búsqueda desconocido: {metodo!r}. Usa uno de: {', '.join(METODOS)}."
    )