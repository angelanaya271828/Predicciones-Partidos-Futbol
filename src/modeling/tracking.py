"""MLflow Tracking aislado de los cálculos; trazabilidad de código sin commit automático.

Estructura de runs (un único experimento):
  - baselines : run padre + un hijo por baseline (prior, elo_logit)
  - search    : run padre + un hijo por combinación de hiperparámetros
  - candidate : un run con el modelo final, su firma y los artefactos

La búsqueda solo selecciona con métricas de validación. Las métricas de test
se registran únicamente como reporte.

Si el experimento quedó con borrado lógico, MLflow no deja reutilizar su
nombre: configure() lo elimina DEFINITIVAMENTE (mlflow gc) y crea uno nuevo y
vacío. Antes copia la base SQLite (los artefactos borrados no se recuperan).
También elimina del Model Registry las versiones que vienen de ese experimento
(incluido el champion), y el modelo registrado si se queda sin versiones.
"""

import hashlib
import json
import platform
import shutil
import sqlite3
import subprocess  # nosec B404
import sys
import tempfile
import zipfile
from contextlib import closing
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from mlflow.entities import ViewType

from src import config
from src.modeling.validation import calcular_sha256

PYFUNC_PATH = Path(__file__).with_name("pyfunc_model.py")                  # XGBoost
PYFUNC_SKLEARN_PATH = Path(__file__).with_name("pyfunc_sklearn.py")        # regresión logística
COLUMNAS_PROBA = ["prob_local", "prob_empate", "prob_visitante"]

# Archivos generados que no cuentan como "cambios sin commit".
GENERATED_PATHS = (
    "data", "reports", "models", "mlartifacts", "mlruns", "mlflow.db*", "respaldo_mlflow",
)


# ============================================================
# 1. TRAZABILIDAD DEL CÓDIGO
# ============================================================

def _git(root: Path, *args: str) -> str:
    """Consulta git por ruta absoluta, sin shell y con argumentos fijos."""
    executable = shutil.which("git")
    if executable is None:
        raise RuntimeError("git no está disponible en el PATH.")
    try:
        output = subprocess.check_output(  # nosec B603
            [executable, *args], cwd=root, text=True, stderr=subprocess.STDOUT
        )
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"git falló ({' '.join(args)}). ¿El proyecto es un repositorio git?\n{exc.output}"
        ) from exc
    return output.strip()


def worktree_dirty(root: Path) -> bool:
    """Indica cambios sin commit en código o configuración (ignora archivos generados)."""
    excluded = [f":(exclude){path}" for path in GENERATED_PATHS]
    return bool(_git(root, "status", "--porcelain", "--", ".", *excluded))


def _sha256_o_ausente(path: Path) -> str:
    return calcular_sha256(path) if path.exists() else "not_provided"


class SourceSnapshot:
    """Identifica HEAD y conserva exactamente el código ejecutado aunque no esté committed."""

    EXTRA_FILES = (
        "pyproject.toml", "requirements.txt", "requirements-dev.txt", "uv.lock", ".python-version",
    )

    def __init__(self, root: Path = config.PROJECT_ROOT):
        self.root = root

    def create(self, directory: Path) -> tuple[dict, Path]:
        commit = _git(self.root, "rev-parse", "HEAD")
        dirty = worktree_dirty(self.root)

        files = sorted((self.root / "src").rglob("*.py"))
        files += [self.root / n for n in self.EXTRA_FILES if (self.root / n).exists()]

        fingerprint = hashlib.sha256()
        archive = directory / "codigo_ejecutado.zip"

        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as output:
            for path in files:
                name = path.relative_to(self.root).as_posix()
                fingerprint.update(f"{name}\0{calcular_sha256(path)}\n".encode())
                output.write(path, name)

        lock = next(
            (self.root / n for n in ("uv.lock", "requirements-dev.txt", "requirements.txt")
                if (self.root / n).exists()),
            None,
        )

        return {
            "git_commit": commit,
            "git_worktree_dirty": str(dirty).lower(),
            "source_tree_sha256": fingerprint.hexdigest(),
            "environment_lock_sha256": _sha256_o_ausente(lock) if lock else "not_provided",
            "source_version_kind": "working_tree_snapshot" if dirty else "git_commit",
        }, archive


_ABREVIATURAS = {
    "max_depth": "depth",
    "min_child_weight": "mcw",
    "subsample": "sub",
    "colsample_bytree": "col",
    "reg_lambda": "lambda",
}


def _formato_params(params: dict) -> str:
    """Hiperparámetros en una línea corta: depth=2 mcw=5 sub=0.8 ..."""
    return " ".join(
        f"{_ABREVIATURAS.get(k, k)}={v:.4g}" if isinstance(v, float)
        else f"{_ABREVIATURAS.get(k, k)}={v}"
        for k, v in params.items()
    )


# ============================================================
# 2. PURGA DE UN EXPERIMENTO ELIMINADO
# ============================================================

def _paginar(buscar, *args, **kwargs) -> list:
    elementos, token = [], None
    while True:
        pagina = buscar(*args, page_token=token, **kwargs)
        elementos.extend(pagina)
        token = pagina.token
        if not token:
            return elementos


def _purgar_experimento(experiment_id: str) -> None:
    """Borra definitivamente un experimento ya eliminado, para liberar su nombre."""
    uri = config.MLFLOW_TRACKING_URI
    if not uri.startswith("sqlite:///"):
        raise RuntimeError(f"La purga automática solo admite SQLite local, no {uri!r}.")

    client = MlflowClient(tracking_uri=uri)
    run_ids = [
        r.info.run_id
        for r in _paginar(client.search_runs, [experiment_id], run_view_type=ViewType.ALL)
    ]
    model_ids = [m.model_id for m in _paginar(client.search_logged_models, [experiment_id])]

    base = uri.removeprefix("sqlite:///")
    copia = f"{base}.{datetime.now():%Y%m%d-%H%M%S}.bak"
    with closing(sqlite3.connect(base)) as origen, closing(sqlite3.connect(copia)) as destino:
        origen.backup(destino)

    # Las versiones que usan estos modelos impedirían la purga.
    versiones = [
        v for v in _paginar(client.search_model_versions)
        if v.run_id in run_ids
        or any(i in (v.source or "") for i in [*run_ids, *model_ids])
    ]
    for v in versiones:
        client.delete_model_version(v.name, v.version)
        print(f"Eliminado del Model Registry: {v.name} v{v.version}")
    for nombre in {v.name for v in versiones}:
        if not client.search_model_versions(f"name = '{nombre}'"):
            client.delete_registered_model(nombre)

    # Sin --run-ids, gc borra además las runs eliminadas de otros experimentos.
    # Si este no tiene ninguna, se crea una vacía solo para poder acotarlo.
    if not run_ids:
        client.restore_experiment(experiment_id)
        run_ids = [client.create_run(experiment_id).info.run_id]
        client.delete_experiment(experiment_id)

    subprocess.run(  # nosec B603
        [
            sys.executable, "-m", "mlflow", "gc",
            "--backend-store-uri", uri,
            "--tracking-uri", uri,
            "--experiment-ids", experiment_id,
            "--run-ids", ",".join(run_ids),
        ],
        check=True,
    )
    print(f"Experimento {config.EXPERIMENT_NAME!r} purgado. Copia de la base: {copia}")


# ============================================================
# 3. REGISTRO DE EXPERIMENTOS
# ============================================================

class RegistroExperimentos:
    """Crea runs padre e hijos con etiquetas de filtrado, parámetros y artefactos completos."""

    PAQUETES = ("mlflow", "pandas", "pyarrow", "numpy", "scikit-learn", "xgboost")

    def configure(self) -> str:
        """Configura el único experimento (purgando el eliminado) y devuelve su id."""
        artifacts = config.MLFLOW_ARTIFACTS_DIR
        artifacts.mkdir(parents=True, exist_ok=True)

        mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
        experiment = mlflow.get_experiment_by_name(config.EXPERIMENT_NAME)

        if experiment is not None and experiment.lifecycle_stage == "deleted":
            _purgar_experimento(experiment.experiment_id)
            experiment = None  # se crea de nuevo, desde cero

        return (
            experiment.experiment_id
            if experiment
            else mlflow.create_experiment(
                config.EXPERIMENT_NAME, artifact_location=artifacts.as_uri()
            )
        )

    # ---------------- contexto común ----------------

    def _context(self, manifest: dict, output_root: Path):
        """Etiquetas, parámetros e identificación del código comunes a cualquier run."""
        output_root.mkdir(parents=True, exist_ok=True)
        source, archive = SourceSnapshot().create(output_root)

        manifest_path = output_root / "manifiesto_datos.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")

        versiones = {}
        for paquete in self.PAQUETES:
            try:
                versiones[f"version_{paquete}"] = version(paquete)
            except PackageNotFoundError:
                pass

        tags = {"data_version": manifest["data_version"], **source}

        parameters = {
            "data_version": manifest["data_version"],
            "data_sha256": manifest["sha256"],
            "data_rows": manifest["n_filas"],
            "data_rows_pool": manifest["n_filas_pool"],
            "data_rows_test": manifest["n_filas_test"],
            "n_features": manifest["n_features"],
            "n_folds": manifest["n_folds"],
            "temporadas": manifest["temporadas"],
            "temporada_test": config.TEMPORADA_TEST,
            "min_temporadas_train": config.MIN_TEMPORADAS_TRAIN,
            "random_state": config.RANDOM_STATE,
            "python_version": platform.python_version(),
            "source_tree_sha256": source["source_tree_sha256"],
            "environment_lock_sha256": source["environment_lock_sha256"],
            **versiones,
        }

        return tags, parameters, source, archive, manifest_path

    @staticmethod
    def _log_reproducibility(archive: Path, manifest_path: Path) -> None:
        mlflow.log_artifact(str(archive), artifact_path="reproducibilidad")
        mlflow.log_artifact(str(manifest_path), artifact_path="reproducibilidad")

    def _log_result(self, run_id: str, result, parameters: dict, output_dir: Path) -> dict:
        """Registra parámetros, métricas finitas, métricas por fold, artefactos y un resumen."""
        mlflow.log_params({**parameters, **result.parameters})

        metrics = {name: float(value) for name, value in result.metrics.items()}
        if not all(np.isfinite(value) for value in metrics.values()):
            raise ValueError("Las métricas indefinidas deben omitirse, no registrarse como NaN.")
        mlflow.log_metrics(metrics)

        # Validación por fold: el "step" es la temporada validada.
        for fold in result.fold_metrics:
            mlflow.log_metrics(
                {f"fold_validation_{k}": float(v) for k, v in fold.items() if k != "temporada_val"},
                step=int(fold["temporada_val"]),
            )

        for path in result.artifacts:
            mlflow.log_artifact(str(path), artifact_path="resultados")

        summary = {
            "run_id": run_id,
            "model": result.model_name,
            "parameters": {**parameters, **result.parameters},
            "metrics": metrics,
        }
        output_dir.mkdir(parents=True, exist_ok=True)
        summary_path = output_dir / "resumen_run.json"
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        mlflow.log_artifact(str(summary_path), artifact_path="resultados")

        return summary

    # ---------------- baselines ----------------

    def baselines(self, manifest: dict, modelos: dict) -> dict:
        """Run padre con un hijo por baseline. modelos: {nombre: callable(output_dir) -> resultado}."""
        experiment_id = self.configure()
        stem = f"baselines-{manifest['temporadas']}"

        with mlflow.start_run(experiment_id=experiment_id, run_name=stem) as parent:
            parent_id = parent.info.run_id
            output_root = config.MODELING_OUTPUT_DIR / parent_id
            tags, parameters, source, archive, manifest_path = self._context(manifest, output_root)

            mlflow.set_tags({
                **tags,
                "run_kind": "baseline_suite",
                "model_family": "baseline",
                "stage_of_work": "baseline",
            })
            mlflow.log_params(parameters)
            self._log_reproducibility(archive, manifest_path)

            completed = []
            for nombre, entrenar in modelos.items():
                with mlflow.start_run(
                    run_name=f"{nombre}-baseline",
                    experiment_id=experiment_id,
                    nested=True,
                ) as child:
                    mlflow.set_tags({
                        **tags,
                        "run_kind": "baseline",
                        "stage_of_work": "baseline",
                        "model_family": nombre,
                    })
                    result = entrenar(output_root / nombre)
                    completed.append(
                        self._log_result(child.info.run_id, result, parameters, output_root / nombre)
                    )

            report = {
                "experiment": config.EXPERIMENT_NAME,
                "parent_run_id": parent_id,
                "data_version": manifest["data_version"],
                "source": source,
                "runs": completed,
            }
            report_path = output_root / "resumen_experimento.json"
            report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
            mlflow.log_artifact(str(report_path), artifact_path="resultados")

        return report

    # ---------------- modelo guardado ----------------

    def _log_candidate_model(self, result, manifest: dict) -> str | None:
        """Guarda el candidato con firma (entrada: features, salida: 3 probabilidades)."""
        if result.estimator is None:
            return None
        if result.input_example is None or result.input_example.empty:
            raise ValueError("El candidato debe aportar input_example para inferir su firma.")

        from mlflow.models import infer_signature

        example = result.input_example
        proba = pd.DataFrame(result.estimator.predict_proba(example), columns=COLUMNAS_PROBA)
        signature = infer_signature(example, proba)

        import xgboost as xgb

        es_xgb = isinstance(result.estimator, xgb.XGBClassifier)

        requisitos = [
            f"mlflow=={version('mlflow')}",
            f"pandas=={version('pandas')}",
            f"numpy=={version('numpy')}",
        ]
        if es_xgb:
            requisitos.insert(1, f"xgboost=={version('xgboost')}")
        else:
            requisitos += [
                f"scikit-learn=={version('scikit-learn')}",
                f"joblib=={version('joblib')}",
            ]

        with tempfile.TemporaryDirectory() as tmp:
            if es_xgb:
                ruta_modelo = Path(tmp) / "xgb_model.json"
                result.estimator.save_model(ruta_modelo)
                python_model, artefactos = PYFUNC_PATH, {"xgb_model": str(ruta_modelo)}
            else:
                import joblib

                ruta_modelo = Path(tmp) / "sklearn_model.joblib"
                joblib.dump(result.estimator, ruta_modelo)
                python_model, artefactos = PYFUNC_SKLEARN_PATH, {"sklearn_model": str(ruta_modelo)}

            info = mlflow.pyfunc.log_model(
                name="model",
                python_model=str(python_model),
                artifacts=artefactos,
                signature=signature,
                input_example=example,
                pip_requirements=requisitos,
                metadata={
                    "data_version": manifest["data_version"],
                    "task": "clasificacion_resultado_probabilidades",
                    "salida": COLUMNAS_PROBA,
                },
            )

        mlflow.set_tag("candidate_model_uri", info.model_uri)
        mlflow.set_tag("candidate_model_signed", "true")
        return info.model_uri

    # ---------------- candidato ----------------

    def candidate(
        self,
        manifest: dict,
        model: str,
        family: str,
        train,
        extra_parameters: dict,
        *,
        run_name: str | None = None,
        extra_tags: dict | None = None,
    ) -> dict:
        """Registra un candidato en un solo run; train(output_dir) devuelve ResultadoModelo."""
        experiment_id = self.configure()

        with mlflow.start_run(
            experiment_id=experiment_id,
            run_name=run_name or f"{model}-candidate-{manifest['temporadas']}",
        ) as run:
            output_root = config.MODELING_OUTPUT_DIR / run.info.run_id
            tags, parameters, _, archive, manifest_path = self._context(manifest, output_root)

            mlflow.set_tags({
                **tags,
                "run_kind": "candidate",
                "model_family": family,
                "stage_of_work": "candidate",
                **(extra_tags or {}),
            })

            output_dir = output_root / "candidato"
            result = train(output_dir)

            summary = self._log_result(
                run.info.run_id, result, {**parameters, **extra_parameters}, output_dir
            )

            mlflow.log_artifact(str(manifest_path), artifact_path="data")
            mlflow.log_dict(
                {
                    "model": model,
                    "resolved_parameters": result.parameters,
                },
                "config/parametros_ejecucion.json",
            )

            self._log_candidate_model(result, manifest)
            self._log_reproducibility(archive, manifest_path)

        return {**summary, "result": result}

    # ---------------- búsqueda ----------------

    def search(
        self,
        manifest: dict,
        model: str,
        family: str,
        buscador,
        train,
        criterion: tuple,
        extra_parameters: dict,
    ) -> dict:
        """Run padre por búsqueda y un hijo por trial; elige solo con validación.

        `buscador` es una estrategia de search.py (grilla u Optuna) con la
        interfaz ask / tell. El registro en MLflow es igual para ambas.
        """
        metric, direction = criterion
        if not metric.startswith("validation_"):
            raise ValueError("La búsqueda solo puede seleccionar con métricas de validación.")

        experiment_id = self.configure()
        stem = f"{model}-search-{buscador.metodo}-{manifest['temporadas']}"

        with mlflow.start_run(experiment_id=experiment_id, run_name=stem) as parent:
            parent_id = parent.info.run_id
            output_root = config.MODELING_OUTPUT_DIR / parent_id
            tags, parameters, _, archive, manifest_path = self._context(manifest, output_root)
            parameters.update(extra_parameters)

            common_tags = {
                **tags,
                "model_family": family,
                "stage_of_work": "search",
                "search_method": buscador.metodo,
            }
            mlflow.set_tags({**common_tags, "run_kind": "search", "search_role": "parent"})
            mlflow.log_params({
                **parameters,
                "model": model,
                "search_method": buscador.metodo,
                "n_trials": buscador.n_trials,
                "search_space": json.dumps(buscador.describir(), sort_keys=True, default=str),
                "selection_metric": metric,
                "selection_direction": direction,
            })
            self._log_reproducibility(archive, manifest_path)

            completed, best = [], None

            for index in range(1, buscador.n_trials + 1):
                params = buscador.ask()
                if params is None:
                    break

                print(
                    f"[{index:>2}/{buscador.n_trials}] {_formato_params(params)}",
                    flush=True,
                )

                try:
                    with mlflow.start_run(
                        run_name=f"{stem}-trial-{index:02d}",
                        experiment_id=experiment_id,
                        nested=True,
                    ) as child:
                        mlflow.set_tags({
                            **common_tags,
                            "run_kind": "search_trial",
                            "search_role": "trial",
                            "trial_index": str(index),
                        })
                        trial_dir = output_root / f"trial-{index:02d}"
                        summary = self._log_result(
                            child.info.run_id, train(params, trial_dir), parameters, trial_dir
                        )
                        summary["trial_parameters"] = params
                        summary["trial_index"] = index
                        completed.append(summary)
                except Exception:
                    buscador.fail(params)
                    raise

                value = summary["metrics"].get(metric)
                if value is None:
                    buscador.fail(params)
                    raise ValueError(f"El trial {index} no produjo {metric}.")
                buscador.tell(params, value)

                es_mejor = best is None or (
                    value < best[0] if direction == "min" else value > best[0]
                )
                if es_mejor:
                    best = (value, summary)

                n_arboles = summary["parameters"].get("n_estimators")
                detalle = f" ({n_arboles} árboles)" if n_arboles is not None else ""
                print(
                    f"     -> {metric.removeprefix('validation_')} {value:.4f}"
                    f"{detalle}{'  * mejor hasta ahora' if es_mejor else ''}",
                    flush=True,
                )

            if best is None:
                raise ValueError(f"Ningún trial produjo {metric}.")

            for artefacto in buscador.finalizar(output_root / "busqueda"):
                mlflow.log_artifact(str(artefacto), artifact_path="busqueda")

            value, winner = best
            mlflow.set_tag("best_trial_run_id", winner["run_id"])
            mlflow.set_tag("best_trial_index", str(winner["trial_index"]))
            mlflow.log_params({f"best_{k}": v for k, v in winner["trial_parameters"].items()})
            mlflow.log_metric(f"best_{metric}", value)

            report = {
                "experiment": config.EXPERIMENT_NAME,
                "parent_run_id": parent_id,
                "model": model,
                "search_method": buscador.metodo,
                "selection_metric": metric,
                "best_value": value,
                "best_trial_run_id": winner["run_id"],
                "best_trial_index": winner["trial_index"],
                "best_parameters": winner["trial_parameters"],
                "trials": completed,
            }
            report_path = output_root / "resumen_busqueda.json"
            report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
            mlflow.log_artifact(str(report_path), artifact_path="resultados")

        return report