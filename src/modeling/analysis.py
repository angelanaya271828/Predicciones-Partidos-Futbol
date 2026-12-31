from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import mlflow
import mlflow.pyfunc
import numpy as np
import pandas as pd
import xgboost as xgb

from src import config
from src.modeling import respaldo
from src.modeling.validation import matriz, preparar_contexto

FAMILIAS_SOPORTADAS = tuple(getattr(config, "MODELOS_REGISTRADOS", {}).keys()) or (
    config.MODEL_FAMILY,
    config.LOGIT_MODEL_FAMILY,
)

ETIQUETAS_CLASE = {
    0: "Local",
    1: "Empate",
    2: "Visitante",
}
MAPA_FTR_A_CLASE = getattr(config, "MAPA_TARGET", {"H": 0, "D": 1, "A": 2})


def _slug_familia(family: str) -> str:
    return family.strip().lower().replace(" ", "_")


def rutas_analisis_familia(family: str) -> dict[str, Path]:
    slug = _slug_familia(family)
    out_dir = Path(config.MODELING_OUTPUT_DIR)
    resp_subdir = getattr(config, "ANALYSIS_RESPALDO_SUBDIR", "analisis")
    resp_dir = Path(config.MLFLOW_RESPALDO_DIR) / resp_subdir

    tpl_png = getattr(config, "ANALYSIS_IMPORTANCE_PNG_TEMPLATE", "feature_importance_{family}.png")
    tpl_pq = getattr(config, "ANALYSIS_IMPORTANCE_PARQUET_TEMPLATE", "importancia_variables_{family}.parquet")
    tpl_elo = getattr(config, "ANALYSIS_ELO_JSON_TEMPLATE", "comparativa_elo_{family}.json")
    tpl_cm = getattr(config, "ANALYSIS_CONFUSION_JSON_TEMPLATE", "matriz_confusion_{family}.json")
    tpl_pred = getattr(config, "ANALYSIS_PREDICTIONS_PARQUET_TEMPLATE", "predicciones_test_{family}.parquet")

    return {
        "local_png": out_dir / tpl_png.format(family=slug),
        "local_parquet": out_dir / tpl_pq.format(family=slug),
        "local_elo": out_dir / tpl_elo.format(family=slug),
        "local_cm": out_dir / tpl_cm.format(family=slug),
        "local_pred": out_dir / tpl_pred.format(family=slug),
        "respaldo_png": resp_dir / tpl_png.format(family=slug),
        "respaldo_parquet": resp_dir / tpl_pq.format(family=slug),
        "respaldo_elo": resp_dir / tpl_elo.format(family=slug),
        "respaldo_cm": resp_dir / tpl_cm.format(family=slug),
        "respaldo_pred": resp_dir / tpl_pred.format(family=slug),
    }


def cargar_modelo(
    run_id: str | None = None,
    alias: str = "champion",
    family: str = config.MODEL_FAMILY,
):
    """Carga un modelo desde MLflow por run_id o por alias en el registro de su familia."""
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    if run_id:
        model_uri = f"runs:/{run_id}/model"
    else:
        registered_name = config.MODELOS_REGISTRADOS[family]
        model_uri = f"models:/{registered_name}@{alias}"
    print(f"[INFO] Cargando modelo ({family}) desde: {model_uri}")
    return mlflow.pyfunc.load_model(model_uri)


def _buscar_ultimo_run_relevante(
    client: mlflow.tracking.MlflowClient,
    family: str = config.MODEL_FAMILY,
) -> str | None:
    """Busca el run_id más reciente de la familia solicitada en el experimento configurado."""
    exp = client.get_experiment_by_name(config.EXPERIMENT_NAME)
    experiment_ids = (
        [exp.experiment_id]
        if exp is not None
        else [e.experiment_id for e in client.search_experiments()]
    )
    if not experiment_ids:
        return None

    df_all = mlflow.search_runs(experiment_ids=experiment_ids)
    if df_all.empty:
        return None

    if "tags.model_family" in df_all.columns:
        df_fam = df_all[df_all["tags.model_family"] == family]
        if not df_fam.empty:
            if "start_time" in df_fam.columns:
                df_fam = df_fam.sort_values("start_time", ascending=False)
            return str(df_fam.iloc[0]["run_id"])

    patterns = getattr(config, "MODEL_FAMILY_RUN_PATTERNS", {}).get(
        family, (family, "candidate", "champion")
    )
    if "tags.mlflow.runName" in df_all.columns:
        nombres = df_all["tags.mlflow.runName"].fillna("")
        for pat in patterns:
            mask = nombres.str.contains(pat, case=False, regex=False)
            if mask.any():
                sub = df_all[mask]
                if "start_time" in sub.columns:
                    sub = sub.sort_values("start_time", ascending=False)
                return str(sub.iloc[0]["run_id"])

    if "start_time" in df_all.columns:
        df_all = df_all.sort_values("start_time", ascending=False)
    return str(df_all.iloc[0]["run_id"])


def _normalizar_df_importancia(df: pd.DataFrame) -> pd.DataFrame | None:
    """Normaliza columnas a ['Feature', 'Importancia', 'Importancia_Pct'] sumando 100%."""
    if df is None or df.empty:
        return None

    col_feature = next(
        (c for c in ("variable", "feature", "Feature") if c in df.columns),
        None,
    )
    if col_feature is None:
        return None

    cols_val = [c for c in df.columns if c != col_feature]
    if not cols_val:
        return None

    mapa_lower = {c.lower(): c for c in cols_val}
    col_val = next(
        (mapa_lower[k] for k in ("importancia", "importance", "coef_abs", "coef") if k in mapa_lower),
        cols_val[0],
    )

    out = df.rename(columns={col_feature: "Feature", col_val: "Importancia"})[["Feature", "Importancia"]].copy()
    out["Importancia"] = pd.to_numeric(out["Importancia"], errors="coerce")
    out = out.dropna(subset=["Importancia"])
    if out.empty:
        return None

    abs_vals = out["Importancia"].abs()
    total_abs = float(abs_vals.sum())
    if total_abs > 0:
        out["Importancia_Pct"] = (abs_vals / total_abs) * 100.0
    else:
        out["Importancia_Pct"] = 100.0 / len(out)

    out["_abs_imp"] = abs_vals
    out = (
        out.sort_values("_abs_imp", ascending=False)
        .drop(columns=["_abs_imp"])
        .reset_index(drop=True)
    )
    return out


def analizar_importancia_caracteristicas(
    run_id: str | None = None,
    top_n: int = 20,
    family: str = config.MODEL_FAMILY,
) -> tuple[pd.DataFrame | None, str | None]:
    """Extrae, normaliza al 100%, grafica y guarda la importancia de variables."""
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    client = mlflow.tracking.MlflowClient()

    if not run_id:
        run_id = _buscar_ultimo_run_relevante(client, family=family)
        if not run_id:
            print(f"[WARN] No se encontraron ejecuciones en MLflow para '{family}'.")
            return None, None

    etiqueta_fam = getattr(config, "MODEL_FAMILY_LABELS", {}).get(family, family)
    print(f"[INFO] Analizando importancia ({etiqueta_fam}) para Run ID: {run_id}")

    df_imp: pd.DataFrame | None = None
    titulo_grafico = f"Top {top_n} Importancia (% del total) · {etiqueta_fam}"

    csv_candidates = [
        "resultados/importancia_variables.csv",
        "importancia_variables.csv",
        "model/artifacts/importancia_variables.csv",
        "resultados/coeficientes.csv",
    ]
    csv_path = None
    used_rel_path = None
    for rel_path in csv_candidates:
        try:
            csv_path = client.download_artifacts(run_id, rel_path)
            used_rel_path = rel_path
            break
        except Exception:
            continue

    if csv_path is not None:
        df_imp = _normalizar_df_importancia(pd.read_csv(csv_path))
        if df_imp is not None:
            titulo_grafico = f"Top {top_n} Importancia (% del total) · {etiqueta_fam} ({used_rel_path})"
    else:
        try:
            joblib_path = client.download_artifacts(run_id, "model/artifacts/sklearn_model.joblib")
            est = joblib.load(joblib_path)
            if hasattr(est, "feature_importances_"):
                vals = np.asarray(est.feature_importances_, dtype=float)
            elif hasattr(est, "coef_"):
                coef = np.asarray(est.coef_, dtype=float)
                vals = np.mean(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef)
            else:
                vals = np.array([])
            if vals.size:
                names = list(getattr(est, "feature_names_in_", []))
                if len(names) != len(vals):
                    names = [f"f{i}" for i in range(len(vals))]
                df_imp = _normalizar_df_importancia(
                    pd.DataFrame({"Feature": names, "Importancia": vals})
                )
                titulo_grafico = f"Top {top_n} Importancia (% del total) · {etiqueta_fam} (sklearn)"
        except Exception:
            for rel_path in ("model/model.xgb", "model/model.ubj", "model/model.json", "model.xgb"):
                try:
                    artifact_path = client.download_artifacts(run_id, rel_path)
                    booster = xgb.Booster()
                    booster.load_model(artifact_path)
                    scores = booster.get_score(importance_type="gain")
                    df_imp = _normalizar_df_importancia(
                        pd.DataFrame(list(scores.items()), columns=["Feature", "Importancia"])
                    )
                    titulo_grafico = f"Top {top_n} Importancia (% del total) · {etiqueta_fam} (XGBoost Gain)"
                    break
                except Exception:
                    continue

    if df_imp is None or df_imp.empty:
        print(f"[WARN] No se pudo extraer importancia de variables para '{family}'.")
        return None, run_id

    print(f"\nTop {top_n} variables más importantes ({etiqueta_fam}, suma total = 100%):")
    print(df_imp.head(top_n)[["Feature", "Importancia", "Importancia_Pct"]].to_string(index=False))

    rutas = rutas_analisis_familia(family)
    rutas["local_png"].parent.mkdir(parents=True, exist_ok=True)
    rutas["local_parquet"].parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 6))
    top_df = df_imp.head(top_n)[::-1]
    color = "#2b5c8f" if family == config.MODEL_FAMILY else "#7a3e65"
    plt.barh(top_df["Feature"], top_df["Importancia_Pct"], color=color)
    plt.title(titulo_grafico)
    plt.xlabel("Importancia relativa (% del total de variables)")
    plt.tight_layout()
    plt.savefig(rutas["local_png"], dpi=300)
    plt.close()

    df_guardar = df_imp.copy()
    df_guardar["model_family"] = family
    df_guardar["run_id"] = run_id
    respaldo._escribir_atomico(
        rutas["local_parquet"], lambda p, d=df_guardar: d.to_parquet(p, index=False)
    )
    print(f"[OK] Gráfico guardado en '{rutas['local_png']}'.")
    return df_guardar, run_id


def _extraer_y_real(df_eval: pd.DataFrame) -> np.ndarray | None:
    target_col = getattr(config, "COLUMNA_TARGET", "FTR")
    if target_col in df_eval.columns:
        raw = df_eval[target_col]
        if pd.api.types.is_numeric_dtype(raw):
            return pd.to_numeric(raw, errors="coerce").to_numpy()
        return raw.map(MAPA_FTR_A_CLASE).to_numpy()
    if "y_true" in df_eval.columns:
        return pd.to_numeric(df_eval["y_true"], errors="coerce").to_numpy()
    return None


def evaluar_test_y_confusion(
    ctx=None,
    run_id: str | None = None,
    family: str = config.MODEL_FAMILY,
    alias: str = "champion",
) -> tuple[dict | None, pd.DataFrame | None]:
    """Evalúa en test (última temporada), genera matriz de confusión y predicciones puntuales."""
    if ctx is None:
        ctx = preparar_contexto()

    df_eval = ctx.test.copy().reset_index(drop=True)
    if "season" in df_eval.columns and getattr(config, "TEMPORADA_TEST", None) is not None:
        temporada_test = int(config.TEMPORADA_TEST)
        mask_season = pd.to_numeric(df_eval["season"], errors="coerce") == temporada_test
        if mask_season.any():
            df_eval = df_eval[mask_season].reset_index(drop=True)

    X_test = matriz(df_eval, ctx.columnas)

    try:
        model = cargar_modelo(run_id=run_id, alias=alias, family=family)
        probs = model.predict(X_test)
        if isinstance(probs, pd.DataFrame):
            probs = probs.to_numpy()
        probs = np.asarray(probs, dtype=float)
        if probs.ndim == 1:
            probs = np.column_stack([probs, 1.0 - probs])

        n_clases = probs.shape[1]
        y_pred = np.argmax(probs, axis=1).astype(int)
        y_true_raw = _extraer_y_real(df_eval)

        prob_local = probs[:, 0] if n_clases >= 1 else np.full(len(df_eval), np.nan)
        prob_empate = probs[:, 1] if n_clases >= 2 else np.full(len(df_eval), np.nan)
        prob_visitante = probs[:, 2] if n_clases >= 3 else np.full(len(df_eval), np.nan)

        prob_elo_local = None
        if "elo_home" in df_eval.columns and "elo_away" in df_eval.columns:
            diff_elo = df_eval["elo_home"] - df_eval["elo_away"]
            prob_elo_local = (1.0 / (1.0 + 10.0 ** (-diff_elo / 400.0))).to_numpy()

        pred_df = pd.DataFrame({
            "date": pd.to_datetime(df_eval["date"], errors="coerce") if "date" in df_eval.columns else pd.NaT,
            "league": df_eval["league"] if "league" in df_eval.columns else "—",
            "season": df_eval["season"] if "season" in df_eval.columns else getattr(config, "TEMPORADA_TEST", np.nan),
            "matchday": df_eval["matchday"] if "matchday" in df_eval.columns else np.nan,
            "home_team": df_eval["home_team"] if "home_team" in df_eval.columns else "Local",
            "away_team": df_eval["away_team"] if "away_team" in df_eval.columns else "Visitante",
            "FTHG": df_eval["FTHG"] if "FTHG" in df_eval.columns else np.nan,
            "FTAG": df_eval["FTAG"] if "FTAG" in df_eval.columns else np.nan,
            "y_true": y_true_raw if y_true_raw is not None else np.nan,
            "y_pred": y_pred,
            "resultado_real": pd.Series(y_true_raw).map(ETIQUETAS_CLASE) if y_true_raw is not None else "—",
            "resultado_predicho": pd.Series(y_pred).map(ETIQUETAS_CLASE),
            "prob_local": prob_local,
            "prob_empate": prob_empate,
            "prob_visitante": prob_visitante,
            "confianza_max": np.nanmax(probs, axis=1),
            "prob_elo_local": prob_elo_local if prob_elo_local is not None else np.nan,
            "model_family": family,
            "run_id": run_id or "",
        })

        cm_payload: dict | None = None
        if y_true_raw is not None:
            valid_mask = ~np.isnan(y_true_raw)
            if valid_mask.any():
                y_t = y_true_raw[valid_mask].astype(int)
                y_p = y_pred[valid_mask].astype(int)
                pred_df.loc[valid_mask, "acierto"] = y_t == y_p
                pred_df.loc[~valid_mask, "acierto"] = np.nan

                labels = [0, 1, 2]
                counts = np.zeros((3, 3), dtype=int)
                for rt, rp in zip(y_t, y_p):
                    if rt in labels and rp in labels:
                        counts[rt, rp] += 1

                row_sums = counts.sum(axis=1, keepdims=True)
                norm_row = np.divide(
                    counts.astype(float),
                    row_sums,
                    out=np.zeros_like(counts, dtype=float),
                    where=row_sums > 0,
                )

                n_eval = int(len(y_t))
                n_aciertos = int((y_t == y_p).sum())
                cm_payload = {
                    "model_family": family,
                    "registered_model": config.MODELOS_REGISTRADOS.get(family),
                    "run_id": run_id,
                    "season": int(getattr(config, "TEMPORADA_TEST", 0) or 0),
                    "labels": [ETIQUETAS_CLASE[i] for i in labels],
                    "counts": counts.tolist(),
                    "normalized_row": (norm_row * 100.0).round(2).tolist(),
                    "n_evaluados": n_eval,
                    "n_aciertos": n_aciertos,
                    "n_fallos": int(n_eval - n_aciertos),
                    "accuracy": float(n_aciertos / n_eval) if n_eval else None,
                }

        rutas = rutas_analisis_familia(family)
        rutas["local_pred"].parent.mkdir(parents=True, exist_ok=True)
        respaldo._escribir_atomico(
            rutas["local_pred"], lambda p, d=pred_df: d.to_parquet(p, index=False)
        )
        if cm_payload is not None:
            payload = json.dumps(cm_payload, indent=2, ensure_ascii=False) + "\n"
            respaldo._escribir_atomico(rutas["local_cm"], lambda p: p.write_text(payload, encoding="utf-8"))
            print(
                f"[OK] Matriz de confusión ({family}): accuracy={cm_payload['accuracy']:.3f} "
                f"({cm_payload['n_aciertos']}/{cm_payload['n_evaluados']})"
            )
        return cm_payload, pred_df
    except Exception as exc:
        print(f"[WARN] No se pudo evaluar test/confusión ({family}): {exc}")
        return None, None


def comparar_con_elo(
    ctx=None,
    run_id: str | None = None,
    family: str = config.MODEL_FAMILY,
    alias: str = "champion",
) -> dict | None:
    """Compara probabilidades del modelo contra Elo sigmoidal en test y guarda JSON."""
    if ctx is None:
        ctx = preparar_contexto()

    df_eval = ctx.test.copy().reset_index(drop=True)
    X_test = matriz(df_eval, ctx.columnas)

    try:
        model = cargar_modelo(run_id=run_id, alias=alias, family=family)
        probs = model.predict(X_test)
        if isinstance(probs, pd.DataFrame):
            probs = probs.to_numpy()
        probs = np.asarray(probs, dtype=float)
        prob_local = probs[:, 0] if probs.ndim == 2 else probs

        resumen: dict = {
            "model_family": family,
            "registered_model": config.MODELOS_REGISTRADOS.get(family),
            "run_id": run_id,
            "n_partidos": int(len(df_eval)),
            "prob_local_modelo_mean": float(np.nanmean(prob_local)),
        }
        if probs.ndim == 2 and probs.shape[1] >= 3:
            resumen["prob_empate_modelo_mean"] = float(np.nanmean(probs[:, 1]))
            resumen["prob_visitante_modelo_mean"] = float(np.nanmean(probs[:, 2]))

        if "elo_home" in df_eval.columns and "elo_away" in df_eval.columns:
            diff_elo = df_eval["elo_home"] - df_eval["elo_away"]
            prob_elo = 1.0 / (1.0 + 10.0 ** (-diff_elo / 400.0))
            corr = float(pd.Series(prob_local).corr(pd.Series(prob_elo)))
            resumen["prob_local_elo_mean"] = float(np.nanmean(prob_elo))
            resumen["correlacion_elo"] = corr

            etiqueta_fam = getattr(config, "MODEL_FAMILY_LABELS", {}).get(family, family)
            print(f"\nComparativa Elo en Test ({etiqueta_fam}):")
            print(f"  - Prob. Victoria Local Modelo (Promedio): {resumen['prob_local_modelo_mean']:.3f}")
            print(f"  - Prob. Victoria Local Elo (Promedio):    {resumen['prob_local_elo_mean']:.3f}")
            print(f"  - Correlación (Modelo vs Elo):            {corr:.3f}")
        else:
            print("[WARN] Columnas 'elo_home' y/o 'elo_away' no encontradas en test.")

        rutas = rutas_analisis_familia(family)
        rutas["local_elo"].parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(resumen, indent=2, ensure_ascii=False) + "\n"
        respaldo._escribir_atomico(rutas["local_elo"], lambda p: p.write_text(payload, encoding="utf-8"))
        return resumen
    except Exception as exc:
        print(f"[WARN] No se pudo realizar la comparativa con Elo ({family}): {exc}")
        return None


def ejecutar_analisis_familia(
    family: str,
    run_id: str | None = None,
    top_n: int = 20,
    alias: str = "champion",
    ctx=None,
) -> dict:
    if ctx is None:
        ctx = preparar_contexto()

    df_imp, resolved_run_id = analizar_importancia_caracteristicas(
        run_id=run_id, top_n=top_n, family=family
    )
    elo_info = comparar_con_elo(
        ctx=ctx, run_id=resolved_run_id, family=family, alias=alias
    )
    cm_info, pred_df = evaluar_test_y_confusion(
        ctx=ctx, run_id=resolved_run_id, family=family, alias=alias
    )

    rutas = rutas_analisis_familia(family)
    respaldo.exportar_analisis_familia(
        family=family,
        df_importancia=df_imp,
        grafico_origen=rutas["local_png"] if rutas["local_png"].exists() else None,
        comparativa_elo=elo_info,
        matriz_confusion=cm_info,
        predicciones_df=pred_df,
    )
    return {
        "family": family,
        "run_id": resolved_run_id,
        "elo": elo_info,
        "confusion": cm_info,
        "n_predicciones": int(len(pred_df)) if pred_df is not None else 0,
    }


def ejecutar_analisis_completo(
    families: list[str] | tuple[str, ...] | None = None,
    top_n: int = 20,
) -> dict[str, dict]:
    ctx = preparar_contexto()
    print(
        f"Dataset cargado: {ctx.manifest['n_features']} variables | "
        f"{ctx.manifest['n_filas_pool']} partidos en pool | "
        f"{ctx.manifest['n_filas_test']} partidos en test"
    )
    objetivos = list(families) if families else list(FAMILIAS_SOPORTADAS)
    resultados = {}
    for fam in objetivos:
        resultados[fam] = ejecutar_analisis_familia(family=fam, top_n=top_n, ctx=ctx)
    return resultados


def main() -> None:
    parser = argparse.ArgumentParser(description="Análisis de modelos registrados en MLflow.")
    parser.add_argument(
        "--family",
        choices=[*FAMILIAS_SOPORTADAS, "all"],
        default="all",
        help="Familia de modelo a analizar (por defecto: all).",
    )
    parser.add_argument("--run-id", default=None, help="Run ID específico (solo con una familia).")
    parser.add_argument("--alias", default="champion", help="Alias en Model Registry para Elo/test.")
    parser.add_argument("--top-n", type=int, default=20, help="Cantidad de variables en ranking.")
    args = parser.parse_args()

    if args.family == "all":
        ejecutar_analisis_completo(families=FAMILIAS_SOPORTADAS, top_n=args.top_n)
    else:
        ctx = preparar_contexto()
        ejecutar_analisis_familia(
            family=args.family, run_id=args.run_id, top_n=args.top_n, alias=args.alias, ctx=ctx
        )


if __name__ == "__main__":
    main()