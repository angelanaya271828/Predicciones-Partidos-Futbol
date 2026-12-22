"""Respaldo de MLflow en archivos parquet para el tablero de Streamlit.

Objetivo: que la pestaña de modelos funcione en Streamlit Cloud SIN subir
mlflow.db ni mlartifacts al repositorio. Se exporta una "foto" liviana del
tracking y del Model Registry a ``respaldo_mlflow/`` (se versiona en git):

  runs.parquet               un renglón por run, formato ancho:
                               categoria, tags clave, metrics.*, params.*
  folds.parquet              métricas de validación por fold (temporada)
  modelos_registrados.parquet una fila por versión del Model Registry
                               (alias, tags de auditoría y métricas del run)
  manifiesto.json            fecha de exportación, conteos y criterio de selección

Categorías (columna ``categoria``, derivada del tag ``run_kind``):
  suite_baselines | baseline | busqueda | trial | candidato | otro

Diseño de dependencias:
  - Leer (``leer_respaldo``) solo necesita pandas + pyarrow.
  - ``mlflow`` se importa de forma perezosa SOLO al construir tablas, así la
    app puede importar este módulo en la nube sin tener mlflow instalado.

Uso desde la raíz del proyecto:
    python -m src.modeling.respaldo
    python -m src.modeling.respaldo --dir otra/carpeta
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ARCHIVO_RUNS = "runs.parquet"
ARCHIVO_FOLDS = "folds.parquet"
ARCHIVO_MODELOS = "modelos_registrados.parquet"
ARCHIVO_MANIFIESTO = "manifiesto.json"
VERSION_FORMATO = 1

PREFIJO_FOLD = "fold_validation_"

# run_kind (tag de tracking.py) -> categoría legible
CATEGORIAS = {
    "baseline_suite": "suite_baselines",
    "baseline": "baseline",
    "search": "busqueda",
    "search_trial": "trial",
    "candidate": "candidato",
}

TAGS_CLAVE = (
    "run_kind",
    "stage_of_work",
    "model_family",
    "search_method",
    "search_role",
    "trial_index",
    "data_version",
    "git_commit",
    "git_worktree_dirty",
    "source_version_kind",
    "source_tree_sha256",
    "candidate_model_uri",
    "candidate_model_signed",
    "best_trial_run_id",
    "best_trial_index",
)

COLUMNAS_FOLDS = ["run_id", "metrica", "temporada", "valor"]


# ============================================================
# 1. CONSTRUCCIÓN DE TABLAS DESDE MLFLOW
# ============================================================

def _ts(ms) -> pd.Timestamp:
    return pd.Timestamp(ms, unit="ms", tz="UTC") if ms else pd.NaT


def _todos_los_runs(client, experiment_id: str) -> list:
    runs, token = [], None
    while True:
        pagina = client.search_runs([experiment_id], max_results=1000, page_token=token)
        runs.extend(pagina)
        token = pagina.token
        if not token:
            return runs


def _versiones(client, modelo: str | None) -> tuple[list, dict[str, list[str]]]:
    """Versiones del registro y {versión: [alias]}.

    Los alias se leen del modelo registrado: en MLflow 3.x ``search_model_versions``
    no siempre los devuelve en cada versión.
    """
    if not modelo:
        return [], {}
    versiones, token = [], None
    alias_por_version: dict[str, list[str]] = {}
    try:
        for alias, version in (client.get_registered_model(modelo).aliases or {}).items():
            alias_por_version.setdefault(str(version), []).append(alias)
        while True:
            pagina = client.search_model_versions(
                f"name='{modelo}'", max_results=200, page_token=token
            )
            versiones.extend(pagina)
            token = pagina.token
            if not token:
                break
    except Exception:  # registro inexistente o sin permisos: no bloquea el respaldo
        pass
    return versiones, alias_por_version


def _tabla_runs(runs: list, versiones: list, alias_por_version: dict) -> pd.DataFrame:
    por_run: dict[str, list] = {}
    for v in versiones:
        por_run.setdefault(v.run_id, []).append(v)

    filas = []
    for r in runs:
        tags = r.data.tags
        ini, fin = r.info.start_time, r.info.end_time
        fila = {
            "run_id": r.info.run_id,
            "run_name": tags.get("mlflow.runName"),
            "parent_run_id": tags.get("mlflow.parentRunId"),
            "categoria": CATEGORIAS.get(tags.get("run_kind"), "otro"),
            "status": r.info.status,
            "start_time": _ts(ini),
            "end_time": _ts(fin),
            "duracion_s": (fin - ini) / 1000 if ini and fin else None,
        }
        for t in TAGS_CLAVE:
            fila[f"tag.{t}"] = tags.get(t)

        vs = por_run.get(r.info.run_id, [])
        fila["registry_versiones"] = ", ".join(sorted((str(v.version) for v in vs), key=int))
        fila["registry_aliases"] = ", ".join(
            sorted({a for v in vs for a in alias_por_version.get(str(v.version), [])})
        )

        for k, valor in r.data.metrics.items():
            if not k.startswith(PREFIJO_FOLD):  # las métricas por fold van en folds.parquet
                fila[f"metrics.{k}"] = float(valor)
        for k, valor in r.data.params.items():
            fila[f"params.{k}"] = valor
        filas.append(fila)

    df = pd.DataFrame(filas)
    if not df.empty:
        df = df.sort_values("start_time", ascending=False).reset_index(drop=True)
    return df


def _tabla_folds(client, runs: list) -> pd.DataFrame:
    filas = []
    for r in runs:
        for clave in r.data.metrics:
            if not clave.startswith(PREFIJO_FOLD):
                continue
            for m in client.get_metric_history(r.info.run_id, clave):
                filas.append({
                    "run_id": r.info.run_id,
                    "metrica": clave.removeprefix(PREFIJO_FOLD),
                    "temporada": int(m.step),
                    "valor": float(m.value),
                })
    return pd.DataFrame(filas, columns=COLUMNAS_FOLDS)


def _tabla_modelos(versiones: list, runs: list, alias_por_version: dict) -> pd.DataFrame:
    metricas = {
        r.info.run_id: {
            k: v for k, v in r.data.metrics.items() if not k.startswith(PREFIJO_FOLD)
        }
        for r in runs
    }
    filas = []
    for v in versiones:
        tags = dict(v.tags or {})
        try:
            valor_sel = float(tags["selection_value"])
        except (KeyError, TypeError, ValueError):
            valor_sel = None
        fila = {
            "name": v.name,
            "version": int(v.version),
            "aliases": ", ".join(sorted(alias_por_version.get(str(v.version), []))),
            "run_id": v.run_id,
            "status": v.status,
            "creation_time": _ts(v.creation_timestamp),
            "last_updated": _ts(v.last_updated_timestamp),
            "description": v.description,
            "valor_seleccion": valor_sel,
        }
        for k, valor in tags.items():
            fila[f"tag.{k}"] = valor
        for k, valor in metricas.get(v.run_id, {}).items():
            fila[f"metrics.{k}"] = float(valor)
        filas.append(fila)

    df = pd.DataFrame(filas)
    if not df.empty:
        df = df.sort_values("version", ascending=False).reset_index(drop=True)
    return df


def construir_tablas(
    tracking_uri: str,
    experimento: str,
    modelo_registrado: str | None = None,
    seleccion: dict | None = None,
) -> dict:
    """Lee MLflow y devuelve {"runs", "folds", "modelos", "meta"} (DataFrames + dict)."""
    import mlflow
    from mlflow.tracking import MlflowClient

    client = MlflowClient(tracking_uri=tracking_uri, registry_uri=tracking_uri)
    exp = client.get_experiment_by_name(experimento)
    if exp is None:
        raise ValueError(f"No existe el experimento {experimento!r} en {tracking_uri!r}.")

    runs = _todos_los_runs(client, exp.experiment_id)
    versiones, alias_por_version = _versiones(client, modelo_registrado)

    df_runs = _tabla_runs(runs, versiones, alias_por_version)
    df_folds = _tabla_folds(client, runs)
    df_modelos = _tabla_modelos(versiones, runs, alias_por_version)

    champion = next((int(v) for v, a in alias_por_version.items() if "champion" in a), None)
    por_categoria = (
        df_runs["categoria"].value_counts().to_dict() if not df_runs.empty else {}
    )
    meta = {
        "version_formato": VERSION_FORMATO,
        "exportado_en": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "backend": "sqlite" if tracking_uri.startswith("sqlite") else "servidor",
        "mlflow_version": mlflow.__version__,
        "experimento": experimento,
        "modelo_registrado": modelo_registrado,
        "n_runs": int(len(df_runs)),
        "n_runs_por_categoria": {k: int(v) for k, v in por_categoria.items()},
        "n_versiones_modelo": int(len(df_modelos)),
        "version_champion": champion,
        "seleccion": seleccion or {},
    }
    return {"runs": df_runs, "folds": df_folds, "modelos": df_modelos, "meta": meta}


# ============================================================
# 2. ESCRITURA Y LECTURA
# ============================================================

def _escribir_atomico(destino: Path, escribir) -> None:
    """Escribe a un temporal y reemplaza: un respaldo a medias nunca pisa uno bueno."""
    tmp = destino.with_name(destino.name + ".tmp")
    escribir(tmp)
    os.replace(tmp, destino)


def guardar_respaldo(tablas: dict, directorio: str | Path) -> Path:
    directorio = Path(directorio)
    directorio.mkdir(parents=True, exist_ok=True)

    for archivo, clave in (
        (ARCHIVO_RUNS, "runs"),
        (ARCHIVO_FOLDS, "folds"),
        (ARCHIVO_MODELOS, "modelos"),
    ):
        df = tablas[clave]
        _escribir_atomico(directorio / archivo, lambda p, d=df: d.to_parquet(p, index=False))

    # El manifiesto va al final: su fecha de modificación firma la versión del respaldo.
    texto = json.dumps(tablas["meta"], indent=2, ensure_ascii=False) + "\n"
    _escribir_atomico(directorio / ARCHIVO_MANIFIESTO, lambda p: p.write_text(texto, encoding="utf-8"))
    return directorio


def leer_respaldo(directorio: str | Path) -> dict | None:
    """Devuelve las mismas tablas que construir_tablas, o None si no hay respaldo."""
    directorio = Path(directorio)
    ruta_runs = directorio / ARCHIVO_RUNS
    if not ruta_runs.exists():
        return None

    def leer(nombre: str, columnas: list[str] | None = None) -> pd.DataFrame:
        ruta = directorio / nombre
        if ruta.exists():
            return pd.read_parquet(ruta)
        return pd.DataFrame(columns=columnas or [])

    ruta_meta = directorio / ARCHIVO_MANIFIESTO
    meta = json.loads(ruta_meta.read_text(encoding="utf-8")) if ruta_meta.exists() else {}
    return {
        "runs": pd.read_parquet(ruta_runs),
        "folds": leer(ARCHIVO_FOLDS, COLUMNAS_FOLDS),
        "modelos": leer(ARCHIVO_MODELOS),
        "meta": meta,
    }


# ============================================================
# 3. ATAJOS CON config.py (importación perezosa)
# ============================================================

def seleccion_desde_config() -> dict:
    from src import config

    return {
        "metrica": config.SELECTION_METRIC,
        "direccion": config.SELECTION_DIRECTION,
        "baseline_referencia": config.BASELINE_REFERENCE,
        "mejora_minima": config.MIN_IMPROVEMENT_METRICA,
    }


def exportar_respaldo(directorio: str | Path | None = None) -> dict:
    """Exporta MLflow -> parquet usando los nombres de config.py. Devuelve el manifiesto."""
    from src import config

    tablas = construir_tablas(
        config.MLFLOW_TRACKING_URI,
        config.EXPERIMENT_NAME,
        config.REGISTERED_MODEL_NAME,
        seleccion_desde_config(),
    )
    destino = guardar_respaldo(tablas, directorio or config.MLFLOW_RESPALDO_DIR)
    meta = tablas["meta"]
    print(
        f"[respaldo] {meta['n_runs']} runs, {meta['n_versiones_modelo']} versiones -> {destino}",
        file=sys.stderr,
    )
    return meta


def respaldar_sin_fallar() -> None:
    """Para engancharlo tras entrenar o promover: un fallo aquí nunca rompe el flujo."""
    try:
        exportar_respaldo()
    except Exception as exc:  # noqa: BLE001
        print(
            f"[respaldo] AVISO: no se pudo actualizar el respaldo ({exc}). "
            "Ejecuta 'python -m src.modeling.respaldo' para reintentar.",
            file=sys.stderr,
        )


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Exporta MLflow a parquet para Streamlit.")
    parser.add_argument("--dir", default=None, help="Carpeta de destino (por defecto, config.MLFLOW_RESPALDO_DIR)")
    args = parser.parse_args()
    exportar_respaldo(args.dir)


if __name__ == "__main__":
    main()