"""
Predicciones 1X2 por conjunto con un modelo del Model Registry.

Uso (desde la raíz del proyecto):
    python -m src.modeling.predict --set jornada
    python -m src.modeling.predict --set todo --modelo mejor
    python -m src.modeling.predict --set test --modelo logit
    python -m src.modeling.predict --set nuevo --modelo xgboost --alias challenger

Conjuntos:
    train  temporadas del pool, predichas por el modelo registrado (in-sample: optimista)
    valid  temporadas de validación, reentrenando solo con temporadas anteriores
    test   TEMPORADA_TEST, predicha por el modelo registrado
    nuevo  temporadas posteriores a test
    todo   una fila por partido: train (antes de valid) + valid + test + nuevo
"""

import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import xgboost as xgb
from mlflow.tracking import MlflowClient
from sklearn.base import clone
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix, log_loss

from src import config
from src.modeling.validation import (
    calcular_sha256,
    cargar_datos,
    dividir_fold,
    generar_folds,
    matriz,
)

CONJUNTOS = ("todo", "train", "valid", "test", "nuevo")
PROBAS = ["prob_local", "prob_empate", "prob_visitante"]
ETIQUETAS = list(config.MAPA_TARGET)  # ["H", "D", "A"]
ALIAS_TIPO = {"xgboost": config.MODEL_FAMILY, "logit": config.LOGIT_MODEL_FAMILY}


# ============================================================
# 1. MODELO
# ============================================================

def resolver_version(client, modelo: str, alias: str):
    """Versión a usar. 'mejor' compara el valor de selección de cada tipo."""
    familias = list(config.MODELOS_REGISTRADOS) if modelo == "mejor" else [ALIAS_TIPO[modelo]]
    encontradas = []
    for familia in familias:
        nombre = config.MODELOS_REGISTRADOS[familia]
        try:
            encontradas.append(client.get_model_version_by_alias(nombre, alias))
        except mlflow.exceptions.MlflowException:
            continue
    if not encontradas:
        raise ValueError(f"No hay ningún modelo con alias {alias!r} para {modelo!r}. Promueve uno primero.")

    elegir = min if config.SELECTION_DIRECTION == "min" else max
    if len(encontradas) > 1:
        if len({v.tags.get("data_version") for v in encontradas}) > 1:
            print("[WARN] Los champions usan data_version distintas: sus métricas no son comparables del todo.")
        return elegir(encontradas, key=lambda v: float(v.tags["selection_value"]))
    return encontradas[0]


def predecir(modelo, df: pd.DataFrame) -> np.ndarray:
    columnas = modelo.metadata.signature.inputs.input_names()
    return np.asarray(modelo.predict(matriz(df, columnas)), dtype=float)


# ============================================================
# 2. VALIDACIÓN OUT-OF-FOLD
# ============================================================

def log_loss_por_fold(client, run) -> dict:
    """{temporada: log_loss registrado en el entrenamiento}; vacío si el run no lo tiene."""
    historial = client.get_metric_history(run.info.run_id, "fold_validation_log_loss")
    return {int(m.step): m.value for m in historial}


def crear_estimador(client, run_id: str, familia: str, model_uri: str):
    """Estimador sin entrenar con la misma configuración que el candidato."""
    if familia == config.LOGIT_MODEL_FAMILY:
        carpeta = Path(mlflow.artifacts.download_artifacts(artifact_uri=model_uri))
        return clone(joblib.load(next(carpeta.rglob("sklearn_model.joblib"))))

    ruta = client.download_artifacts(run_id, "config/parametros_ejecucion.json")
    guardados = json.loads(Path(ruta).read_text())["resolved_parameters"]
    validos = xgb.XGBClassifier().get_params()
    params = {k: v for k, v in guardados.items() if k in validos}
    if "n_estimators" not in params:
        raise ValueError(f"Faltan n_estimators en los parámetros del run: {sorted(guardados)}")
    params.setdefault("learning_rate", config.XGB_LEARNING_RATE)
    params.setdefault("random_state", config.RANDOM_STATE)
    params.pop("early_stopping_rounds", None)
    return xgb.XGBClassifier(**params)


def predecir_validacion(client, run, modelo_uri, familia, columnas, pool) -> pd.DataFrame:
    base = crear_estimador(client, run.info.run_id, familia, modelo_uri)
    registrados = log_loss_por_fold(client, run)
    partes = []
    for fold in generar_folds(pool):
        train, valid = dividir_fold(pool, fold)
        estimador = clone(base).fit(matriz(train, columnas), train["target"])
        proba = estimador.predict_proba(matriz(valid, columnas))
        valid = valid.copy()
        valid[PROBAS] = proba

        obtenido = log_loss(valid["target"], proba, labels=[0, 1, 2])
        texto = f"  fold {fold['val']}: log_loss={obtenido:.4f}"
        if fold["val"] in registrados:
            registrado = registrados[fold["val"]]
            texto += f" (run: {registrado:.4f})"
            if abs(obtenido - registrado) >= 0.005:
                texto += "  [WARN] no coincide con el entrenamiento"
        print(texto)
        partes.append(valid)
    return pd.concat(partes)


# ============================================================
# 3. DATASET DE PREDICCIONES
# ============================================================

def generar_predicciones(conjunto: str = "todo", modelo: str = "mejor",
                         alias: str = "champion") -> pd.DataFrame:
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    client = MlflowClient()

    ruta = config.PROCESSED_FEATURES_DATASET_PATH
    if not ruta.exists():
        raise FileNotFoundError(f"No se encontró el dataset en {ruta}.")
    # Jugados hasta TEMPORADA_TEST, con el mismo filtro y orden que el entrenamiento
    jugados = cargar_datos(ruta)
    # Posteriores a test (incluye partidos sin resultado, que cargar_datos descarta)
    nuevos = pd.read_parquet(ruta)
    nuevos["date"] = pd.to_datetime(nuevos["date"])
    nuevos["season"] = pd.to_numeric(nuevos["season"])
    nuevos = nuevos[nuevos["season"] > config.TEMPORADA_TEST].sort_values(["date", "home_team"])

    version = (resolver_version(client, modelo, alias) if modelo == "mejor"
               else version_de(client, ALIAS_TIPO[modelo], alias))
    uri = f"models:/{version.name}/{version.version}"
    print(f"[INFO] Modelo: {version.name} v{version.version} ({alias})")
    cargado = mlflow.pyfunc.load_model(uri)
    columnas = cargado.metadata.signature.inputs.input_names()
    run = client.get_run(version.tags.get("source_run_id") or version.run_id)
    familia = version.tags.get("model_family") or ALIAS_TIPO[modelo]
    if version.tags.get("data_version") != calcular_sha256(ruta)[:12]:
        print("[WARN] El dataset cambió desde el entrenamiento (otra data_version).")

    pool = jugados[jugados["season"] < config.TEMPORADA_TEST]
    test = jugados[jugados["season"] == config.TEMPORADA_TEST]

    def con_modelo(df):
        parte = df.copy()
        if not parte.empty:
            parte[PROBAS] = predecir(cargado, parte)
        return parte

    def validacion():
        return predecir_validacion(client, run, uri, familia, columnas, pool)

    if conjunto == "train":
        partes = {"train": con_modelo(pool)}
    elif conjunto == "valid":
        partes = {"valid": validacion()}
    elif conjunto == "test":
        partes = {"test": con_modelo(test)}
    elif conjunto == "nuevo":
        partes = {"nuevo": con_modelo(nuevos)}
    else:
        valid = validacion()
        partes = {
            "train": con_modelo(pool[pool["season"] < valid["season"].min()]),
            "valid": valid,
            "test": con_modelo(test),
            "nuevo": con_modelo(nuevos),
        }

    partes = {k: v.assign(conjunto=k) for k, v in partes.items() if not v.empty}
    if not partes:
        raise ValueError(f"No hay partidos para el conjunto {conjunto!r} en {ruta.name}.")
    res = pd.concat(partes.values())

    res["prediccion"] = np.array(ETIQUETAS)[res[PROBAS].to_numpy().argmax(axis=1)]
    real = res[config.COLUMNA_TARGET]
    res["resultado_real"] = real.where(real.isin(ETIQUETAS))
    res["acierto"] = (res["prediccion"] == res["resultado_real"]).where(res["resultado_real"].notna())
    res["modelo"], res["version"] = version.name, version.version

    ligas = [c for c in res.columns if c.startswith("league_")]
    meta = [c for c in ("season", "date", "league", "home_team", "away_team") if c in res.columns]
    return res[["conjunto", *meta, *ligas, *PROBAS, "prediccion",
                "resultado_real", "acierto", "modelo", "version"]].reset_index(drop=True)


def evaluar(res: pd.DataFrame, out_dir: Path, prefijo: str) -> None:
    """Métricas y matriz de confusión por conjunto (solo partidos ya jugados)."""
    filas = []
    for conjunto, grupo in res.dropna(subset=["resultado_real"]).groupby("conjunto", sort=False):
        y, pred = grupo["resultado_real"], grupo["prediccion"]
        filas.append({
            "conjunto": conjunto,
            "partidos": len(grupo),
            "accuracy": accuracy_score(y, pred),
            "log_loss": log_loss(y.map(config.MAPA_TARGET), grupo[PROBAS].to_numpy(), labels=[0, 1, 2]),
        })
        cm = confusion_matrix(y, pred, labels=ETIQUETAS)
        ConfusionMatrixDisplay(cm, display_labels=config.CLASES).plot(cmap="Blues", colorbar=False)
        plt.title(f"Matriz de confusión: {conjunto}")
        plt.tight_layout()
        plt.savefig(out_dir / f"{prefijo}_confusion_{conjunto}.png", dpi=200)
        plt.close()
        pd.DataFrame(cm, index=[f"real_{c}" for c in config.CLASES],
                     columns=[f"pred_{c}" for c in config.CLASES]
                     ).to_csv(out_dir / f"{prefijo}_confusion_{conjunto}.csv")
    if filas:
        tabla = pd.DataFrame(filas)
        print("\n" + tabla.to_string(index=False))
        tabla.to_csv(out_dir / f"{prefijo}_metricas.csv", index=False)


# ============================================================
# 4. PRÓXIMA JORNADA
# ============================================================

DIR_APP = config.MLFLOW_RESPALDO_DIR / config.ANALYSIS_RESPALDO_SUBDIR


def nombre_liga(df: pd.DataFrame) -> pd.Series:
    if "league" in df.columns:
        return df["league"].astype(str)
    cols = [c for c in df.columns if c.startswith("league_")]
    if not cols:
        raise ValueError("El dataset no tiene 'league' ni columnas league_<slug>.")
    return df[cols].astype(float).idxmax(axis=1).str.removeprefix("league_")


def version_de(client, familia: str, alias: str):
    """Versión con el alias; si el modelo no lo tiene, la más reciente registrada."""
    nombre = config.MODELOS_REGISTRADOS[familia]
    try:
        return client.get_model_version_by_alias(nombre, alias)
    except mlflow.exceptions.MlflowException:
        versiones = client.search_model_versions(f"name='{nombre}'")
        if not versiones:
            raise ValueError(f"No hay versiones registradas de {nombre}.")
        ultima = max(versiones, key=lambda v: int(v.version))
        print(f"[WARN] {nombre} no tiene alias {alias!r}; se usa la v{ultima.version}.")
        return ultima


def predecir_proxima_jornada(alias: str = "champion", desde: str | None = None) -> pd.DataFrame:
    """Predice la siguiente jornada de cada liga con ambos modelos."""
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    client = MlflowClient()
    ruta = config.PROCESSED_DATA_DIR / "proxima_jornada_features.parquet"
    if not ruta.exists():
        raise FileNotFoundError("Ejecuta primero: python -m src.proxima_jornada")
    jornada = pd.read_parquet(ruta)
    jornada["liga"] = nombre_liga(jornada)

    inicio = pd.Timestamp(desde) if desde else pd.Timestamp.today().normalize()
    jornada = jornada[jornada["date"] >= inicio]
    if jornada.empty:
        raise ValueError("Los partidos guardados ya pasaron. Ejecuta: python -m src.proxima_jornada")
    historico = pd.read_parquet(config.PROCESSED_FEATURES_DATASET_PATH)
    jugados = historico[historico[config.COLUMNA_TARGET].isin(ETIQUETAS)]
    ultimo = pd.to_datetime(jugados["date"]).groupby(jugados["league"]).max()

    partes = []
    for familia in config.MODELOS_REGISTRADOS:
        version = version_de(client, familia, alias)
        modelo = mlflow.pyfunc.load_model(f"models:/{version.name}/{version.version}")
        parte = jornada[["liga", "date", "home_team", "away_team"]].copy()
        parte[PROBAS] = predecir(modelo, jornada)
        parte["prediccion"] = np.array(config.CLASES)[parte[PROBAS].to_numpy().argmax(axis=1)]
        parte["modelo"] = config.MODEL_FAMILY_LABELS[familia]
        parte["version"] = str(version.version)
        parte["ultimo_resultado"] = parte["liga"].map(ultimo)
        partes.append(parte)
    return pd.concat(partes, ignore_index=True)


def exportar_para_app(alias: str, desde: str | None) -> None:
    """Parquets que lee la app (sin necesitar MLflow en Streamlit Cloud)."""
    DIR_APP.mkdir(parents=True, exist_ok=True)
    jornada = predecir_proxima_jornada(alias, desde)
    jornada.to_parquet(DIR_APP / "proxima_jornada.parquet", index=False)
    print(jornada[["liga", "date", "home_team", "away_team", "modelo",
                   *PROBAS, "prediccion"]].to_string(index=False))

    historicas = []
    for clave, familia in ALIAS_TIPO.items():
        res = generar_predicciones("todo", clave, alias)
        res["modelo"] = config.MODEL_FAMILY_LABELS[familia]
        res["version"] = res["version"].astype(str)
        historicas.append(res.assign(liga=nombre_liga(res)))
    pd.concat(historicas, ignore_index=True).to_parquet(
        DIR_APP / "predicciones_historicas.parquet", index=False)
    print(f"\n[OK] Archivos para la app en {DIR_APP}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Predicciones 1X2 por conjunto.")
    parser.add_argument("--set", dest="conjunto", choices=(*CONJUNTOS, "jornada"), default="todo")
    parser.add_argument("--modelo", choices=("mejor", *ALIAS_TIPO), default="mejor")
    parser.add_argument("--alias", default="champion")
    parser.add_argument("--desde", help="Fecha AAAA-MM-DD para --set jornada (por defecto, hoy).")
    args = parser.parse_args()

    if args.conjunto == "jornada":
        exportar_para_app(args.alias, args.desde)  # siempre usa ambos modelos
        return

    res = generar_predicciones(args.conjunto, args.modelo, args.alias)
    out_dir = config.MODELING_OUTPUT_DIR / "predicciones"
    out_dir.mkdir(parents=True, exist_ok=True)
    prefijo = f"{res['modelo'].iloc[0]}_v{res['version'].iloc[0]}_{args.conjunto}"
    res.to_csv(out_dir / f"{prefijo}.csv", index=False)
    evaluar(res, out_dir, prefijo)
    print(f"\n[OK] Resultados en {out_dir}")


if __name__ == "__main__":
    main()