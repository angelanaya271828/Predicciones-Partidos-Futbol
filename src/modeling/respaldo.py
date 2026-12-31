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
VERSION_FORMATO = 2

PREFIJO_FOLD = "fold_validation_"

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


def _versiones_de_modelo(client, modelo: str) -> tuple[list, dict[str, list[str]]]:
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
    except Exception:
        pass
    return versiones, alias_por_version


def _versiones_multifamilia(
    client, modelos_registrados: dict[str, str] | str | None
) -> tuple[list, dict[tuple[str, str], list[str]]]:
    if not modelos_registrados:
        return [], {}
    if isinstance(modelos_registrados, str):
        pares = [("default", modelos_registrados)]
    else:
        pares = list(modelos_registrados.items())

    versiones_all: list = []
    alias_map: dict[tuple[str, str], list[str]] = {}
    vistos: set[str] = set()
    for fam, nombre in pares:
        if not nombre or nombre in vistos:
            continue
        vistos.add(nombre)
        vs, aliases = _versiones_de_modelo(client, nombre)
        for v in vs:
            v.model_family = fam
            versiones_all.append(v)
        for ver, als in aliases.items():
            alias_map[(nombre, str(ver))] = sorted(set(als))
    return versiones_all, alias_map


def _tabla_runs(
    runs: list,
    versiones: list,
    alias_por_modelo_version: dict[tuple[str, str], list[str]],
) -> pd.DataFrame:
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
        fila["registry_versiones"] = ", ".join(sorted({f"{v.name}:v{v.version}" for v in vs}))
        fila["registry_aliases"] = ", ".join(
            sorted(
                {
                    f"{v.name}@{a}"
                    for v in vs
                    for a in alias_por_modelo_version.get((v.name, str(v.version)), [])
                }
            )
        )

        for k, valor in r.data.metrics.items():
            if not k.startswith(PREFIJO_FOLD):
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


def _tabla_modelos(
    versiones: list,
    runs: list,
    alias_por_modelo_version: dict[tuple[str, str], list[str]],
) -> pd.DataFrame:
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
        aliases = alias_por_modelo_version.get((v.name, str(v.version)), [])
        fila = {
            "name": v.name,
            "model_family": getattr(v, "model_family", tags.get("model_family")),
            "version": int(v.version),
            "aliases": ", ".join(aliases),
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
        df = df.sort_values(["name", "version"], ascending=[True, False]).reset_index(drop=True)
    return df


def construir_tablas(
    tracking_uri: str,
    experimento: str,
    modelo_registrado: dict[str, str] | str | None = None,
    seleccion: dict | None = None,
) -> dict:
    import mlflow
    from mlflow.tracking import MlflowClient

    client = MlflowClient(tracking_uri=tracking_uri, registry_uri=tracking_uri)
    exp = client.get_experiment_by_name(experimento)
    if exp is None:
        raise ValueError(f"No existe el experimento {experimento!r} en {tracking_uri!r}.")

    runs = _todos_los_runs(client, exp.experiment_id)
    versiones, alias_map = _versiones_multifamilia(client, modelo_registrado)

    df_runs = _tabla_runs(runs, versiones, alias_map)
    df_folds = _tabla_folds(client, runs)
    df_modelos = _tabla_modelos(versiones, runs, alias_map)

    champions = {
        nombre: int(ver)
        for (nombre, ver), als in alias_map.items()
        if "champion" in als
    }
    por_categoria = df_runs["categoria"].value_counts().to_dict() if not df_runs.empty else {}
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
        "versiones_champion": champions,
        "seleccion": seleccion or {},
    }
    return {"runs": df_runs, "folds": df_folds, "modelos": df_modelos, "meta": meta}


def _escribir_atomico(destino: Path, escribir) -> None:
    tmp = destino.with_name(destino.name + ".tmp")
    escribir(tmp)
    os.replace(tmp, destino)


def _plantillas_analisis() -> tuple[str, str, str, str, str, str]:
    try:
        from src import config as _cfg
        return (
            getattr(_cfg, "ANALYSIS_RESPALDO_SUBDIR", "analisis"),
            getattr(_cfg, "ANALYSIS_IMPORTANCE_PARQUET_TEMPLATE", "importancia_variables_{family}.parquet"),
            getattr(_cfg, "ANALYSIS_IMPORTANCE_PNG_TEMPLATE", "feature_importance_{family}.png"),
            getattr(_cfg, "ANALYSIS_ELO_JSON_TEMPLATE", "comparativa_elo_{family}.json"),
            getattr(_cfg, "ANALYSIS_CONFUSION_JSON_TEMPLATE", "matriz_confusion_{family}.json"),
            getattr(_cfg, "ANALYSIS_PREDICTIONS_PARQUET_TEMPLATE", "predicciones_test_{family}.parquet"),
        )
    except Exception:
        return (
            "analisis",
            "importancia_variables_{family}.parquet",
            "feature_importance_{family}.png",
            "comparativa_elo_{family}.json",
            "matriz_confusion_{family}.json",
            "predicciones_test_{family}.parquet",
        )


def exportar_analisis_familia(
    family: str,
    df_importancia: pd.DataFrame | None = None,
    grafico_origen: str | Path | None = None,
    comparativa_elo: dict | None = None,
    matriz_confusion: dict | None = None,
    predicciones_df: pd.DataFrame | None = None,
    directorio: str | Path | None = None,
) -> Path:
    from src import config

    slug = family.strip().lower().replace(" ", "_")
    base = Path(directorio or config.MLFLOW_RESPALDO_DIR)
    sub, tpl_pq, tpl_png, tpl_elo, tpl_cm, tpl_pred = _plantillas_analisis()
    destino = base / sub
    destino.mkdir(parents=True, exist_ok=True)

    if df_importancia is not None and not df_importancia.empty:
        ruta_imp = destino / tpl_pq.format(family=slug)
        _escribir_atomico(ruta_imp, lambda p, d=df_importancia: d.to_parquet(p, index=False))

    if grafico_origen is not None:
        origen = Path(grafico_origen)
        if origen.exists():
            ruta_png = destino / tpl_png.format(family=slug)
            _escribir_atomico(ruta_png, lambda p, src=origen: p.write_bytes(src.read_bytes()))

    if comparativa_elo is not None:
        ruta_elo = destino / tpl_elo.format(family=slug)
        payload = json.dumps(comparativa_elo, indent=2, ensure_ascii=False) + "\n"
        _escribir_atomico(ruta_elo, lambda p: p.write_text(payload, encoding="utf-8"))

    if matriz_confusion is not None:
        ruta_cm = destino / tpl_cm.format(family=slug)
        payload = json.dumps(matriz_confusion, indent=2, ensure_ascii=False) + "\n"
        _escribir_atomico(ruta_cm, lambda p: p.write_text(payload, encoding="utf-8"))

    if predicciones_df is not None and not predicciones_df.empty:
        ruta_pred = destino / tpl_pred.format(family=slug)
        _escribir_atomico(ruta_pred, lambda p, d=predicciones_df: d.to_parquet(p, index=False))

    return destino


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

    texto = json.dumps(tablas["meta"], indent=2, ensure_ascii=False) + "\n"
    _escribir_atomico(directorio / ARCHIVO_MANIFIESTO, lambda p: p.write_text(texto, encoding="utf-8"))
    return directorio


def leer_respaldo(directorio: str | Path) -> dict | None:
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

    sub, tpl_pq, tpl_png, tpl_elo, tpl_cm, tpl_pred = _plantillas_analisis()
    sub_dir = directorio / sub
    try:
        from src import config as _cfg
        familias = list(_cfg.MODELOS_REGISTRADOS.keys())
    except Exception:
        familias = ["xgboost", "logistic_regression"]

    analisis: dict[str, dict] = {}
    for fam in familias:
        slug = fam.strip().lower().replace(" ", "_")
        p_pq = sub_dir / tpl_pq.format(family=slug)
        p_png = sub_dir / tpl_png.format(family=slug)
        p_elo = sub_dir / tpl_elo.format(family=slug)
        p_cm = sub_dir / tpl_cm.format(family=slug)
        p_pred = sub_dir / tpl_pred.format(family=slug)

        df_imp = pd.read_parquet(p_pq) if p_pq.exists() else pd.DataFrame()
        if not df_imp.empty and "Importancia_Pct" not in df_imp.columns and "Importancia" in df_imp.columns:
            abs_v = pd.to_numeric(df_imp["Importancia"], errors="coerce").abs().fillna(0.0)
            tot = float(abs_v.sum())
            df_imp["Importancia_Pct"] = (abs_v / tot * 100.0) if tot > 0 else 100.0 / len(df_imp)

        analisis[fam] = {
            "importancia": df_imp,
            "grafico_path": p_png if p_png.exists() else None,
            "elo": json.loads(p_elo.read_text(encoding="utf-8")) if p_elo.exists() else None,
            "confusion": json.loads(p_cm.read_text(encoding="utf-8")) if p_cm.exists() else None,
            "predicciones": pd.read_parquet(p_pred) if p_pred.exists() else pd.DataFrame(),
        }

    return {
        "runs": pd.read_parquet(ruta_runs),
        "folds": leer(ARCHIVO_FOLDS, COLUMNAS_FOLDS),
        "modelos": leer(ARCHIVO_MODELOS),
        "meta": meta,
        "analisis": analisis,
    }


def seleccion_desde_config() -> dict:
    from src import config

    return {
        "metrica": config.SELECTION_METRIC,
        "direccion": config.SELECTION_DIRECTION,
        "baseline_referencia": config.BASELINE_REFERENCE,
        "mejora_minima": config.MIN_IMPROVEMENT_METRICA,
    }


def exportar_respaldo(directorio: str | Path | None = None) -> dict:
    from src import config

    destino = Path(directorio or config.MLFLOW_RESPALDO_DIR)
    modelos_map = getattr(config, "MODELOS_REGISTRADOS", None) or config.REGISTERED_MODEL_NAME
    tablas = construir_tablas(
        config.MLFLOW_TRACKING_URI,
        config.EXPERIMENT_NAME,
        modelos_map,
        seleccion_desde_config(),
    )
    guardar_respaldo(tablas, destino)

    _, tpl_pq, tpl_png, tpl_elo, tpl_cm, tpl_pred = _plantillas_analisis()
    for fam in getattr(config, "MODELOS_REGISTRADOS", {}):
        slug = fam.strip().lower().replace(" ", "_")
        local_pq = config.MODELING_OUTPUT_DIR / tpl_pq.format(family=slug)
        local_png = config.MODELING_OUTPUT_DIR / tpl_png.format(family=slug)
        local_elo = config.MODELING_OUTPUT_DIR / tpl_elo.format(family=slug)
        local_cm = config.MODELING_OUTPUT_DIR / tpl_cm.format(family=slug)
        local_pred = config.MODELING_OUTPUT_DIR / tpl_pred.format(family=slug)
        exportar_analisis_familia(
            family=fam,
            df_importancia=pd.read_parquet(local_pq) if local_pq.exists() else None,
            grafico_origen=local_png if local_png.exists() else None,
            comparativa_elo=json.loads(local_elo.read_text(encoding="utf-8")) if local_elo.exists() else None,
            matriz_confusion=json.loads(local_cm.read_text(encoding="utf-8")) if local_cm.exists() else None,
            predicciones_df=pd.read_parquet(local_pred) if local_pred.exists() else None,
            directorio=destino,
        )

    meta = tablas["meta"]
    print(
        f"[respaldo] {meta['n_runs']} runs, {meta['n_versiones_modelo']} versiones -> {destino}",
        file=sys.stderr,
    )
    return meta


def respaldar_sin_fallar() -> None:
    try:
        exportar_respaldo()
    except Exception as exc:  # noqa: BLE001
        print(
            f"[respaldo] AVISO: no se pudo actualizar el respaldo ({exc}). "
            "Ejecuta 'python -m src.modeling.respaldo' para reintentar.",
            file=sys.stderr,
        )


ARCHIVOS_PREDICCIONES = ("proxima_jornada.parquet", "predicciones_historicas.parquet")


def respaldar_predicciones() -> bool:
    """Regenera y verifica los archivos del apartado 'Predicciones de partidos'."""
    from src import config

    try:
        from src.modeling.predict import exportar_para_app
        exportar_para_app("champion", None)
    except Exception as exc:  # noqa: BLE001
        print(f"[respaldo] AVISO: no se regeneraron las predicciones: {exc}", file=sys.stderr)

    carpeta = Path(config.MLFLOW_RESPALDO_DIR) / _plantillas_analisis()[0]
    completo = True
    for nombre in ARCHIVOS_PREDICCIONES:
        ruta = carpeta / nombre
        if not ruta.exists():
            completo = False
            print(f"[respaldo] FALTA: {ruta}", file=sys.stderr)
            continue
        df = pd.read_parquet(ruta)
        fecha = datetime.fromtimestamp(ruta.stat().st_mtime)
        ligas = df["liga"].value_counts().to_dict()
        print(f"[respaldo] {nombre} ({fecha:%d/%m/%Y %H:%M}) filas por liga: {ligas}",
              file=sys.stderr)
    return completo


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Exporta MLflow y análisis a respaldo.")
    parser.add_argument("--dir", default=None, help="Carpeta de destino.")
    args = parser.parse_args()
    exportar_respaldo(args.dir)
    # Las predicciones siempre viven en la carpeta de respaldo del proyecto
    if args.dir is None and not respaldar_predicciones():
        sys.exit(1)


if __name__ == "__main__":
    main()