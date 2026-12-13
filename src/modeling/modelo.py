"""
Primer modelo de clasificación 1X2 (local / empate / visitante) para LaLiga.

Esquema de evaluación (todo cronológico, por temporadas completas):

    2016            -> excluida (arranque en frío de Elo, EMA, H2H)
    2017 - 2024     -> "pool" de desarrollo, con validación walk-forward
                       (ventana expansiva, validando en 2021, 2022, 2023, 2024)
    2025            -> TEST (se evalúa una sola vez, al final)
    2026            -> temporada en curso: se deja fuera (futuro)

Los features YA vienen calculados sin leakage desde features.py, por lo que
NO se recalculan por set. Lo que sí se ajusta solo con datos de entrenamiento:
hiperparámetros, número de árboles y los baselines.

Uso (desde la raíz del proyecto):
    python -m src.modelo_xgboost
"""

import json
import re
from itertools import product

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src import config


# ============================================================
# 1. CONFIGURACIÓN DEL EXPERIMENTO
# ============================================================

PRIMERA_TEMPORADA = 2017        # se excluye 2016 (arranque en frío)
TEMPORADA_TEST = 2025           # última temporada completa
TEMPORADA_FUTURO = 2026         # en curso: no se usa por ahora
MIN_TEMPORADAS_TRAIN = 4        # primera validación walk-forward: 2021

LEARNING_RATE = 0.03
N_ESTIMATORS_MAX = 1000         # tope; el número final se elige en validación

# Grilla pequeña a propósito: ~3,000 partidos de desarrollo dan poco margen.
PARAM_GRID = {
    "max_depth": [2, 3, 4],
    "min_child_weight": [5, 20],
    "subsample": [0.8],
    "colsample_bytree": [0.7],
    "reg_lambda": [1.0, 10.0],
}

CLASES = ["Local", "Empate", "Visitante"]   # 0, 1, 2
SEMILLA = config.RANDOM_STATE

# Target: columna FTR (H = local, D = empate, A = visitante)
COLUMNA_TARGET = "FTR"
MAPA_TARGET = {"H": 0, "D": 1, "A": 2}

# Validación: excluir toda variable relacionada con casas de apuestas.
EXCLUIR_APUESTAS = True

# 1) Columnas crudas de cuotas (convención de Football-Data.co.uk).
#    Sensible a mayúsculas a propósito (Max/Avg crudos, no "avg_last_5").
REGEX_APUESTAS_CRUDAS = (
    r"^(B365|BW|IW|PS|PSC|WH|VC|SJ|LB|GB|BS|BF|1XB|BFD|BMGM|BV|CL|Max|Avg|Bb)"
)

# 2) Palabras clave genéricas en el nombre de un feature (minúsculas).
REGEX_APUESTAS_GENERICA = (
    r"(odds|cuota|momio|implied|implicit|bookmaker|apuesta|b365|pinnacle|"
    r"betfair|bwin|overround|margen_casa)"
)

NOMBRE_MODELO = "xgb_1x2_v1"


# ============================================================
# 2. CARGA DE DATOS Y TARGET
# ============================================================

def cargar_datos():
    """Lee el dataset con features, crea el target y filtra temporadas."""

    df = pd.read_parquet(config.PROCESSED_FEATURES_DATASET_PATH)

    df["date"] = pd.to_datetime(df["date"])
    df["season"] = pd.to_numeric(df["season"])

    # Solo partidos ya jugados (los futuros no tienen resultado)
    df = df.dropna(subset=[COLUMNA_TARGET]).copy()

    # Target desde FTR: 0 = gana local (H), 1 = empate (D), 2 = gana visitante (A)
    valores_raros = set(df[COLUMNA_TARGET].unique()) - set(MAPA_TARGET)
    assert not valores_raros, f"Valores inesperados en {COLUMNA_TARGET}: {valores_raros}"

    df["target"] = df[COLUMNA_TARGET].map(MAPA_TARGET).astype(int)

    df = df[df["season"] >= PRIMERA_TEMPORADA]
    df = df[df["season"] <= TEMPORADA_TEST]

    return df.sort_values(["date", "home_team"]).reset_index(drop=True)


def obtener_columnas_features(df_features):
    """
    Features = columnas que generó features.py, es decir, las que NO
    existen en el dataset crudo. Así se garantiza que ninguna columna
    del propio partido (goles, tiros, tarjetas, xG, ...) entre al modelo.
    """

    columnas_crudas = set(pd.read_parquet(config.DATASET_PATH).columns)

    columnas = [
        c for c in df_features.columns
        if c not in columnas_crudas and c != "target"
    ]

    # Solo numéricas (XGBoost maneja NaN de forma nativa)
    columnas = [
        c for c in columnas
        if pd.api.types.is_numeric_dtype(df_features[c])
        or pd.api.types.is_bool_dtype(df_features[c])
    ]

    # ---- Exclusión de variables de casas de apuestas ----
    excluidas = []

    if EXCLUIR_APUESTAS:
        apuestas_crudas = [
            c for c in columnas_crudas
            if re.match(REGEX_APUESTAS_CRUDAS, str(c))
        ]

        def es_apuesta(nombre):
            if re.search(REGEX_APUESTAS_GENERICA, nombre.lower()):
                return True
            # Feature derivado de una columna cruda de cuotas
            return any(len(raw) >= 3 and raw in nombre for raw in apuestas_crudas)

        excluidas = [c for c in columnas if es_apuesta(c)]
        columnas = [c for c in columnas if c not in set(excluidas)]

    prohibidas = {"FTHG", "FTAG", COLUMNA_TARGET, "target"} & set(columnas)
    assert not prohibidas, f"Columnas prohibidas en X: {prohibidas}"

    return columnas, excluidas


# ============================================================
# 3. MÉTRICAS
# ============================================================

def rps(y, proba):
    """Ranked Probability Score para resultados ordenados L < E < V."""

    real = np.eye(3)[y]
    acum_p = np.cumsum(proba, axis=1)[:, :2]
    acum_r = np.cumsum(real, axis=1)[:, :2]

    return float(np.mean(np.sum((acum_p - acum_r) ** 2, axis=1) / 2))


def calcular_metricas(y, proba):
    """
    Métricas globales para clasificación de 3 clases.

    - log_loss y rps: calidad de las probabilidades.
    - roc_auc y pr_auc: one-vs-rest, promedio macro de las 3 clases
      (usan las probabilidades, no la clase predicha).
    - accuracy, f1, precision y recall: usan la clase predicha (argmax);
      f1, precision y recall son promedio macro (las 3 clases pesan igual).
    """

    proba = np.asarray(proba, dtype=float)
    proba = proba / proba.sum(axis=1, keepdims=True)   # suma exacta a 1

    pred = proba.argmax(axis=1)
    real = np.eye(3)[y]

    pr_auc = np.mean([
        average_precision_score(real[:, k], proba[:, k]) for k in range(3)
    ])

    return {
        "log_loss": float(log_loss(y, proba, labels=[0, 1, 2])),
        "rps": rps(y, proba),
        "accuracy": float(accuracy_score(y, pred)),
        "roc_auc": float(roc_auc_score(
            y, proba, multi_class="ovr", average="macro", labels=[0, 1, 2]
        )),
        "pr_auc": float(pr_auc),
        "f1": float(f1_score(
            y, pred, average="macro", labels=[0, 1, 2], zero_division=0)),
        "precision": float(precision_score(
            y, pred, average="macro", labels=[0, 1, 2], zero_division=0)),
        "recall": float(recall_score(
            y, pred, average="macro", labels=[0, 1, 2], zero_division=0)),
    }


def calcular_metricas_por_clase(y, proba):
    """Mismas métricas pero desglosadas por clase (Local / Empate / Visitante)."""

    proba = np.asarray(proba, dtype=float)
    proba = proba / proba.sum(axis=1, keepdims=True)

    pred = proba.argmax(axis=1)
    real = np.eye(3)[y]

    resultado = {}

    for k, nombre in enumerate(CLASES):
        resultado[nombre] = {
            "roc_auc": float(roc_auc_score(real[:, k], proba[:, k])),
            "pr_auc": float(average_precision_score(real[:, k], proba[:, k])),
            "f1": float(f1_score(real[:, k], pred == k, zero_division=0)),
            "precision": float(precision_score(
                real[:, k], pred == k, zero_division=0)),
            "recall": float(recall_score(
                real[:, k], pred == k, zero_division=0)),
            "soporte": int(real[:, k].sum()),
        }

    return resultado


# ============================================================
# 4. WALK-FORWARD
# ============================================================

def generar_folds(df_pool):
    """
    Ventana expansiva por temporadas:
        train 2017-2020 -> val 2021
        train 2017-2021 -> val 2022
        ...
    """

    temporadas = sorted(df_pool["season"].unique())
    folds = []

    for i in range(MIN_TEMPORADAS_TRAIN, len(temporadas)):
        folds.append({
            "train": temporadas[:i],
            "val": temporadas[i],
        })

    return folds


def dividir_fold(df_pool, fold):
    train = df_pool[df_pool["season"].isin(fold["train"])]
    val = df_pool[df_pool["season"] == fold["val"]]
    return train, val


# ============================================================
# 5. BASELINES
# ============================================================

def baseline_prior(y_train, n):
    """Siempre predice las frecuencias de clase del train."""

    frecuencias = np.bincount(y_train, minlength=3) / len(y_train)
    return np.tile(frecuencias, (n, 1))


def baseline_elo(train, test):
    """Regresión logística multinomial solo con la diferencia de Elo."""

    col = "elo_rating_difference"

    if col not in train.columns:
        return None

    modelo = LogisticRegression(max_iter=1000)
    modelo.fit(train[[col]], train["target"])

    return modelo.predict_proba(test[[col]])


def evaluar_baselines_walk_forward(df_pool, folds):
    """Métricas promedio de los baselines en los mismos folds."""

    resultados = {"prior": [], "elo_logit": []}

    for fold in folds:
        train, val = dividir_fold(df_pool, fold)

        p_prior = baseline_prior(train["target"].values, len(val))
        resultados["prior"].append(
            calcular_metricas(val["target"].values, p_prior)
        )

        p_elo = baseline_elo(train, val)
        if p_elo is not None:
            resultados["elo_logit"].append(
                calcular_metricas(val["target"].values, p_elo)
            )

    return {
        nombre: promediar_metricas(lista)
        for nombre, lista in resultados.items()
        if lista
    }


def promediar_metricas(lista):
    return {
        k: float(np.mean([m[k] for m in lista]))
        for k in lista[0]
    }


# ============================================================
# 6. XGBOOST
# ============================================================

def crear_modelo(params, n_estimators):
    return xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",
        tree_method="hist",
        learning_rate=LEARNING_RATE,
        n_estimators=n_estimators,
        random_state=SEMILLA,
        n_jobs=-1,
        **params,
    )


def evaluar_configuracion(df_pool, folds, columnas, params):
    """
    Entrena la configuración en cada fold, guardando la curva de
    log loss de validación por número de árboles. Se promedian las
    curvas de todos los folds y se elige el número de árboles que
    minimiza el promedio (así no se ajusta a un solo fold).
    """

    curvas = []

    for fold in folds:
        train, val = dividir_fold(df_pool, fold)

        modelo = crear_modelo(params, N_ESTIMATORS_MAX)
        modelo.fit(
            train[columnas], train["target"],
            eval_set=[(val[columnas], val["target"])],
            verbose=False,
        )

        curvas.append(
            modelo.evals_result()["validation_0"]["mlogloss"]
        )

    curva_media = np.mean(curvas, axis=0)
    mejor_iter = int(np.argmin(curva_media)) + 1

    return {
        "params": params,
        "n_estimators": mejor_iter,
        "val_log_loss": float(curva_media[mejor_iter - 1]),
    }


def metricas_walk_forward_modelo(df_pool, folds, columnas, params, n_est):
    """Métricas por fold del modelo ya elegido (para reportar)."""

    por_fold = []

    for fold in folds:
        train, val = dividir_fold(df_pool, fold)

        modelo = crear_modelo(params, n_est)
        modelo.fit(train[columnas], train["target"], verbose=False)

        proba = modelo.predict_proba(val[columnas])
        m = calcular_metricas(val["target"].values, proba)
        m["temporada_val"] = int(fold["val"])
        por_fold.append(m)

    return por_fold


def buscar_hiperparametros(df_pool, folds, columnas):
    nombres = list(PARAM_GRID.keys())
    combinaciones = [
        dict(zip(nombres, valores))
        for valores in product(*PARAM_GRID.values())
    ]

    resultados = []

    for i, params in enumerate(combinaciones, start=1):
        r = evaluar_configuracion(df_pool, folds, columnas, params)
        resultados.append(r)

        print(
            f"[{i:>2}/{len(combinaciones)}] {params} -> "
            f"val log loss = {r['val_log_loss']:.4f} "
            f"({r['n_estimators']} árboles)"
        )

    return min(resultados, key=lambda r: r["val_log_loss"])


# ============================================================
# 7. PIPELINE PRINCIPAL
# ============================================================

def main():
    df = cargar_datos()
    columnas, excluidas_apuestas = obtener_columnas_features(df)

    df_pool = df[df["season"] < TEMPORADA_TEST].copy()
    df_test = df[df["season"] == TEMPORADA_TEST].copy()

    folds = generar_folds(df_pool)

    print(f"Partidos pool (2017-{TEMPORADA_TEST - 1}): {len(df_pool):,}")
    print(f"Partidos test ({TEMPORADA_TEST}):          {len(df_test):,}")
    print(f"Features: {len(columnas)}")
    print(f"Excluidas por apuestas: {len(excluidas_apuestas)}")
    if excluidas_apuestas:
        print("  " + ", ".join(excluidas_apuestas))
    print("Folds walk-forward:")
    for f in folds:
        print(f"  train {f['train'][0]}-{f['train'][-1]} -> val {f['val']}")

    # ---- Baselines en validación ----
    print("\nBaselines (promedio walk-forward):")
    baselines_val = evaluar_baselines_walk_forward(df_pool, folds)
    for nombre, m in baselines_val.items():
        print(f"  {nombre:<10} {m}")

    # ---- Búsqueda de hiperparámetros ----
    print("\nBúsqueda de hiperparámetros:")
    mejor = buscar_hiperparametros(df_pool, folds, columnas)

    print(f"\nMejor configuración: {mejor['params']}")
    print(f"Árboles: {mejor['n_estimators']}")
    print(f"Log loss de validación: {mejor['val_log_loss']:.4f}")

    por_fold = metricas_walk_forward_modelo(
        df_pool, folds, columnas, mejor["params"], mejor["n_estimators"]
    )
    val_medio = promediar_metricas(
        [{k: v for k, v in m.items() if k != "temporada_val"}
         for m in por_fold]
    )

    print("\nXGBoost por fold:")
    for m in por_fold:
        print(f"  val {m['temporada_val']}: "
              f"log loss {m['log_loss']:.4f} | RPS {m['rps']:.4f} | "
              f"acc {m['accuracy']:.3f} | ROC-AUC {m['roc_auc']:.3f} | "
              f"PR-AUC {m['pr_auc']:.3f} | F1 {m['f1']:.3f}")
    print(f"Promedio: {val_medio}")

    # ---- Modelo final: entrena con todo el pool y evalúa en TEST ----
    modelo = crear_modelo(mejor["params"], mejor["n_estimators"])
    modelo.fit(df_pool[columnas], df_pool["target"], verbose=False)

    y_test = df_test["target"].values
    proba_test = modelo.predict_proba(df_test[columnas])

    test_xgb = calcular_metricas(y_test, proba_test)
    test_prior = calcular_metricas(
        y_test, baseline_prior(df_pool["target"].values, len(df_test))
    )

    p_elo = baseline_elo(df_pool, df_test)
    test_elo = calcular_metricas(y_test, p_elo) if p_elo is not None else None

    test_xgb_por_clase = calcular_metricas_por_clase(y_test, proba_test)

    print(f"\n=== TEST {TEMPORADA_TEST} (una sola evaluación) ===")
    print(f"  XGBoost   {test_xgb}")
    print(f"  Prior     {test_prior}")
    if test_elo:
        print(f"  Elo logit {test_elo}")

    print("\nXGBoost en TEST por clase:")
    print(pd.DataFrame(test_xgb_por_clase).T.round(3).to_string())

    # ---- Importancia de variables ----
    importancia = pd.Series(
        modelo.get_booster().get_score(importance_type="gain")
    ).sort_values(ascending=False)

    print("\nTop 20 variables (gain):")
    print(importancia.head(20).round(2).to_string())

    # ---- Guardar modelo y reporte ----
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    modelo.save_model(config.MODELS_DIR / f"{NOMBRE_MODELO}.json")

    reporte = {
        "mejor_configuracion": mejor,
        "n_features": len(columnas),
        "excluidas_apuestas": excluidas_apuestas,
        "features": columnas,
        "folds": [
            {"train": [int(t) for t in f["train"]], "val": int(f["val"])}
            for f in folds
        ],
        "baselines_validacion": baselines_val,
        "xgboost_validacion_por_fold": por_fold,
        "xgboost_validacion_promedio": val_medio,
        "test": {
            "temporada": TEMPORADA_TEST,
            "xgboost": test_xgb,
            "xgboost_por_clase": test_xgb_por_clase,
            "prior": test_prior,
            "elo_logit": test_elo,
        },
    }

    with open(
        config.REPORTS_DIR / f"{NOMBRE_MODELO}_metricas.json",
        "w", encoding="utf-8",
    ) as f:
        json.dump(reporte, f, indent=2, ensure_ascii=False)

    print(f"\nModelo guardado en: {config.MODELS_DIR / (NOMBRE_MODELO + '.json')}")


if __name__ == "__main__":
    main()