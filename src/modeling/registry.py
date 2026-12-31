"""Selección auditada y promoción explícita a Model Registry.

No modifica el Registry al inspeccionar candidatos ni sin --approve.
Tras una promoción aprobada (y con el comando `backup`) se actualiza el respaldo
en parquet (respaldo.py) que usa el tablero sin necesidad de mlflow.db.
Todos los nombres, etiquetas y métricas se obtienen de los runs existentes
y de config.py (experimento, modelo registrado, métrica y baseline).

Reglas de promoción:
  - Se selecciona SOLO con métricas de validación (nunca por test).
  - El run debe ser un candidato final (no baseline ni trial), FINISHED y
    con modelo firmado. El estado de git (commit y si había cambios sin
    commit) se registra para auditoría, pero NO bloquea la promoción.
  - Debe superar al baseline de referencia (misma data_version) por al menos
    MIN_IMPROVEMENT_METRICA, y al champion vigente por el mismo margen
    cuando el alias es champion. --force omite estas dos comparaciones.
"""

import json
import re
from typing import Any

import mlflow
import typer
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from src import config
from src.modeling import respaldo

app = typer.Typer(help="Inspección y promoción controlada de candidatos de predicción de fútbol.")

REQUIRED_TAGS = ("git_commit", "data_version", "model_family")
DEFAULT_ALIAS = "champion"
_ALIAS_PATTERN = re.compile(r"[a-z0-9_-]{1,255}")


# ============================================================
# 1. UTILIDADES
# ============================================================

def _validate_alias(alias: str) -> str:
    """Normaliza y valida el alias antes de registrar nada en el Registry."""
    a = alias.strip().lower()
    if not _ALIAS_PATTERN.fullmatch(a):
        raise ValueError(
            "El alias solo admite letras, números, guion y guion bajo (máximo 255)."
        )
    if a == "latest" or re.fullmatch(r"v\d+", a):
        raise ValueError("El alias no puede ser 'latest' ni parecerse a una versión (v1, v2...).")
    return a


def _alias_version(client: MlflowClient, name: str, alias: str) -> str | None:
    """Versión a la que apunta un alias, o None si el alias no existe."""
    try:
        return str(client.get_model_version_by_alias(name, alias).version)
    except MlflowException:
        return None


def _tracking_client() -> MlflowClient:
    """Exige un backend con base de datos o servidor; no un mlruns accidental."""
    uri = config.MLFLOW_TRACKING_URI
    if not uri.startswith(("http://", "https://", "sqlite:///")):
        raise ValueError(
            "Configura MLFLOW_TRACKING_URI con un servidor MLflow o SQLite "
            "(por ejemplo sqlite:///mlflow.db)."
        )
    mlflow.set_tracking_uri(uri)
    return MlflowClient(tracking_uri=uri)


def _experiment(client: MlflowClient):
    experiment = client.get_experiment_by_name(config.EXPERIMENT_NAME)
    if experiment is None:
        raise ValueError(f"No existe el experimento {config.EXPERIMENT_NAME!r}.")
    if experiment.lifecycle_stage == "deleted":
        raise ValueError(
            f"El experimento {config.EXPERIMENT_NAME!r} está eliminado. Ejecuta "
            "'python -m src.modeling.train baselines' para crearlo de nuevo."
        )
    return experiment


def _mejora(nuevo: float, referencia: float) -> float:
    """Mejora positiva = el nuevo valor es mejor que la referencia."""
    if config.SELECTION_DIRECTION == "min":
        return referencia - nuevo
    return nuevo - referencia


# ============================================================
# 2. INSPECCIÓN Y VALIDACIÓN
# ============================================================

def inspect_candidates(client: MlflowClient) -> list[dict[str, Any]]:
    """Lista candidatos ordenados SOLO por validación; nunca selecciona por test."""
    metric = config.SELECTION_METRIC
    experiment = _experiment(client)

    runs = client.search_runs([experiment.experiment_id], max_results=10000)
    candidates = []
    for run in runs:
        tags = run.data.tags
        if tags.get("stage_of_work") != "candidate":
            continue
        if run.info.status != "FINISHED" or metric not in run.data.metrics:
            continue
        candidates.append({
            "run_id": run.info.run_id,
            "model_family": tags.get("model_family"),
            "model_uri": tags.get("candidate_model_uri"),
            "data_version": tags.get("data_version"),
            "git_commit": tags.get("git_commit"),
            "git_worktree_dirty": tags.get("git_worktree_dirty"),
            metric: run.data.metrics[metric],
            "test_metric_solo_reporte": run.data.metrics.get(
                metric.replace("validation_", "test_")
            ),
        })

    candidates.sort(key=lambda row: row[metric], reverse=config.SELECTION_DIRECTION == "max")
    return candidates


def validate_candidate(client: MlflowClient, run_id: str):
    """Acepta solo una corrida candidata completa del experimento configurado."""
    metric = config.SELECTION_METRIC
    experiment = _experiment(client)

    run = client.get_run(run_id)
    if run.info.experiment_id != experiment.experiment_id:
        raise ValueError(f"El run no pertenece al experimento {config.EXPERIMENT_NAME!r}.")
    if run.info.status != "FINISHED":
        raise ValueError("Solo se pueden registrar runs FINISHED.")

    tags = run.data.tags
    if tags.get("stage_of_work") != "candidate":
        raise ValueError("Se requiere un candidato final, no un baseline ni un trial de búsqueda.")
    for tag in REQUIRED_TAGS:
        if not tags.get(tag):
            raise ValueError(f"Falta la etiqueta requerida: {tag}.")
    if metric not in run.data.metrics:
        raise ValueError(f"Falta la métrica de selección {metric}.")

    uri = tags.get("candidate_model_uri", "")
    if not uri.startswith(("models:/", "runs:/")):
        raise ValueError(
            "El run no contiene un modelo guardado en MLflow. "
            "Reentrena el candidato con la integración de log_model."
        )
    return run, uri


def _referencia_baseline(client: MlflowClient, run) -> tuple[str, float]:
    """Último baseline de referencia terminado con la misma data_version que el candidato."""
    metric = config.SELECTION_METRIC
    filtro = (
        f"tags.stage_of_work = 'baseline' and tags.model_family = '{config.BASELINE_REFERENCE}' "
        f"and tags.data_version = '{run.data.tags['data_version']}' "
        "and attributes.status = 'FINISHED'"
    )
    runs = client.search_runs(
        [run.info.experiment_id],
        filter_string=filtro,
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    if not runs or metric not in runs[0].data.metrics:
        raise ValueError(
            f"No hay baseline {config.BASELINE_REFERENCE} con la misma data_version. "
            "Ejecuta 'python -m src.modeling.train baselines' antes de promover."
        )
    return runs[0].info.run_id, runs[0].data.metrics[metric]


def _load_registered_model(uri: str):
    """Carga una versión del Registry; permite aislar el acceso externo en pruebas."""
    return mlflow.pyfunc.load_model(uri)


# ============================================================
# 3. PROMOCIÓN
# ============================================================

def promote_candidate(
    client: MlflowClient,
    run_id: str,
    reason: str,
    *,
    approve: bool = False,
    alias: str = DEFAULT_ALIAS,
    force: bool = False,
) -> dict[str, Any]:
    """Previsualiza por defecto. Con approve crea versión y asigna el alias.

    Con alias="champion" (por defecto) la versión pasa a ser champion. Con otro
    alias (por ejemplo "challenger") solo se mueve ese alias: champion no se toca.
    La decisión es explícita: no se selecciona automáticamente ni por test.
    """
    if len(reason.strip()) < 12:
        raise ValueError("Documenta la selección en --reason (al menos 12 caracteres).")

    alias = _validate_alias(alias)
    metric = config.SELECTION_METRIC
    direction = config.SELECTION_DIRECTION
    baseline = config.BASELINE_REFERENCE

    run, uri = validate_candidate(client, run_id)
    name = config.MODELOS_REGISTRADOS[run.data.tags["model_family"]]
    valor = run.data.metrics[metric]

    # ---- Comparación contra el baseline de referencia ----
    baseline_run, baseline_valor = _referencia_baseline(client, run)
    mejora_baseline = _mejora(valor, baseline_valor)
    if not force and mejora_baseline < config.MIN_IMPROVEMENT_METRICA:
        raise ValueError(
            f"El candidato ({valor:.4f}) no supera al baseline {baseline} "
            f"({baseline_valor:.4f}) por al menos {config.MIN_IMPROVEMENT_METRICA}. "
            "Usa --force si aun así quieres registrarlo."
        )

    # ---- Comparación contra el champion vigente ----
    champion_valor = None
    if alias == DEFAULT_ALIAS:
        v_champion = _alias_version(client, name, DEFAULT_ALIAS)
        if v_champion is not None:
            raw = client.get_model_version(name, v_champion).tags.get("selection_value")
            champion_valor = float(raw) if raw is not None else None
            if (
                champion_valor is not None
                and not force
                and _mejora(valor, champion_valor) < config.MIN_IMPROVEMENT_METRICA
            ):
                raise ValueError(
                    f"El candidato ({valor:.4f}) no mejora al champion v{v_champion} "
                    f"({champion_valor:.4f}) por al menos {config.MIN_IMPROVEMENT_METRICA}. "
                    "Usa --alias challenger o --force."
                )

    result = {
        "registered_name": name,
        "run_id": run_id,
        "model_uri": uri,
        "selection_metric": metric,
        "selection_direction": direction,
        "selection_value": valor,
        "baseline_run_id": baseline_run,
        "baseline_value": baseline_valor,
        "mejora_vs_baseline": mejora_baseline,
        "champion_value": champion_valor,
        "data_version": run.data.tags["data_version"],
        "git_commit": run.data.tags["git_commit"],
        "git_worktree_dirty": run.data.tags.get("git_worktree_dirty", "unknown"),
        "justification": reason.strip(),
        "alias": alias,
        "force": force,
        "operation": "preview" if not approve else "promote",
    }
    if not approve:
        return result

    # Con un alias alternativo, recordar a qué versión apunta champion para
    # comprobar al final que no se movió.
    champion_antes = (
        _alias_version(client, name, DEFAULT_ALIAS) if alias != DEFAULT_ALIAS else None
    )

    version = mlflow.register_model(model_uri=uri, name=name, await_registration_for=300)
    v = str(version.version)

    description = (
        f"{config.PROJECT_NAME} · candidato elegido con {metric}={valor:.6g} "
        f"(baseline {baseline}: {baseline_valor:.6g}). "
        f"Justificación: {reason.strip()} "
        f"Origen: {run_id}; commit: {run.data.tags['git_commit']}; "
        f"data_version: {run.data.tags['data_version']}."
    )
    client.update_registered_model(name, description=f"Modelo del proyecto {config.PROJECT_NAME}.")
    client.update_model_version(name, v, description)

    for tag, value in (
        ("source_run_id", run_id),
        ("git_commit", run.data.tags["git_commit"]),
        ("git_worktree_dirty", run.data.tags.get("git_worktree_dirty", "unknown")),
        ("data_version", run.data.tags["data_version"]),
        ("source_tree_sha256", run.data.tags.get("source_tree_sha256", "not_provided")),
        ("environment_lock_sha256", run.data.tags.get("environment_lock_sha256", "not_provided")),
        ("model_family", run.data.tags["model_family"]),
        ("selection_metric", metric),
        ("selection_value", str(valor)),
        ("baseline_run_id", baseline_run),
        ("baseline_value", str(baseline_valor)),
    ):
        client.set_model_version_tag(name, v, tag, value)

    # Antes de asignar el alias, verificar que esta versión es cargable y tiene firma.
    loaded = _load_registered_model(f"models:/{name}/{v}")
    if loaded.metadata.signature is None:
        raise ValueError(f"El modelo registrado no tiene firma: no se modificó el alias {alias}.")

    client.set_registered_model_alias(name, alias, v)
    asignado = client.get_model_version_by_alias(name, alias)
    if str(asignado.version) != v:
        raise RuntimeError(f"El alias {alias} no apunta a la versión recién registrada.")

    if alias != DEFAULT_ALIAS:
        if _alias_version(client, name, DEFAULT_ALIAS) != champion_antes:
            raise RuntimeError("El alias champion cambió al registrar una versión alternativa.")
        result["champion_version"] = champion_antes

    result.update(version=v, alias=alias, load_uri=f"models:/{name}@{alias}")
    return result


# ============================================================
# 4. CLI
# ============================================================

@app.command("candidates")
def candidates_cmd():
    """Lista las corridas candidatas sin alterar el registro."""
    result = inspect_candidates(_tracking_client())
    typer.echo(json.dumps(result, indent=2, ensure_ascii=False))


@app.command("promote")
def promote_cmd(
    run_id: str = typer.Option(..., help="ID exacto de la corrida candidata"),
    reason: str = typer.Option(..., help="Justificación humana de la elección"),
    approve: bool = typer.Option(False, "--approve", help="Registrar y asignar el alias"),
    alias: str = typer.Option(
        DEFAULT_ALIAS,
        "--alias",
        help="Alias a asignar. Por defecto champion; con otro (p. ej. challenger) no se mueve champion.",
    ),
    force: bool = typer.Option(
        False, "--force", help="Omite la comparación con el baseline y con el champion."
    ),
):
    """Vista previa sin --approve; con él registra y verifica la versión con el alias dado."""
    result = promote_candidate(
        _tracking_client(), run_id, reason, approve=approve, alias=alias, force=force
    )
    typer.echo(json.dumps(result, indent=2, ensure_ascii=False))
    if approve:
        # El alias cambió: refrescar el respaldo que lee la app (no bloquea si falla).
        respaldo.respaldar_sin_fallar()


@app.command("backup")
def backup_cmd():
    """Exporta runs y modelos registrados a parquet (respaldo para Streamlit Cloud)."""
    meta = respaldo.exportar_respaldo()
    typer.echo(json.dumps(meta, indent=2, ensure_ascii=False))


@app.command("status")
def status_cmd():
    """Muestra el champion de cada tipo de modelo y si puede cargarse."""
    client = _tracking_client()
    estado = []

    for family, name in config.MODELOS_REGISTRADOS.items():
        try:
            version = client.get_model_version_by_alias(name, DEFAULT_ALIAS)
        except MlflowException as exc:
            estado.append({"name": name, "model_family": family,
                           "alias": "ausente", "detail": str(exc)})
            continue

        uri = f"models:/{name}@{DEFAULT_ALIAS}"
        loaded = _load_registered_model(uri)
        estado.append({
            "name": name,
            "model_family": family,
            "version": str(version.version),
            "source_run_id": version.tags.get("source_run_id"),
            "git_commit": version.tags.get("git_commit"),
            "data_version": version.tags.get("data_version"),
            "selection_value": version.tags.get("selection_value"),
            "load_uri": uri,
            "signature_present": loaded.metadata.signature is not None,
        })

    typer.echo(json.dumps(estado, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    app()