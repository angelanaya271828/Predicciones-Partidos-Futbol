"""Carga de datos, selección de features y esquema de validación.

Esquema (todo cronológico, por temporadas completas):

    2016          -> excluida (arranque en frío de Elo, EMA y H2H)
    2017 - 2024   -> "pool" de desarrollo, con validación walk-forward
                     (ventana expansiva)
    2025          -> TEST (se evalúa una sola vez)
    2026          -> temporada en curso, fuera del modelo

Los features ya vienen calculados sin leakage desde features.py, por lo que
NO se recalculan por set. Lo que se ajusta solo con train: hiperparámetros,
número de árboles y baselines.
"""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src import config


# ============================================================
# 1. UTILIDADES
# ============================================================

def calcular_sha256(ruta: Path) -> str:
    """Hash SHA-256 de un archivo, leído por bloques."""
    digest = hashlib.sha256()
    with open(ruta, "rb") as archivo:
        for bloque in iter(lambda: archivo.read(1024 * 1024), b""):
            digest.update(bloque)
    return digest.hexdigest()


def matriz(df: pd.DataFrame, columnas: list) -> pd.DataFrame:
    """Matriz de features en float64 (XGBoost maneja NaN de forma nativa)."""
    return df[columnas].astype("float64")


# ============================================================
# 2. DATOS Y FEATURES
# ============================================================

def cargar_datos(ruta: Path | None = None) -> pd.DataFrame:
    """Lee el dataset con features, crea el target desde FTR y filtra temporadas."""

    ruta = Path(ruta) if ruta else config.PROCESSED_FEATURES_DATASET_PATH
    df = pd.read_parquet(ruta)

    df["date"] = pd.to_datetime(df["date"])
    df["season"] = pd.to_numeric(df["season"])

    # Solo partidos ya jugados (los futuros no tienen resultado)
    df = df.dropna(subset=[config.COLUMNA_TARGET]).copy()

    valores_raros = set(df[config.COLUMNA_TARGET].unique()) - set(config.MAPA_TARGET)
    assert not valores_raros, (
        f"Valores inesperados en {config.COLUMNA_TARGET}: {valores_raros}"
    )

    # 0 = local (H), 1 = empate (D), 2 = visitante (A)
    df["target"] = df[config.COLUMNA_TARGET].map(config.MAPA_TARGET).astype(int)

    df = df[
        (df["season"] >= config.PRIMERA_TEMPORADA_MODELO)
        & (df["season"] <= config.TEMPORADA_TEST)
    ]

    return df.sort_values(["date", "home_team"]).reset_index(drop=True)


def obtener_columnas_features(df_features: pd.DataFrame) -> list:
    """
    Features = columnas que generó features.py, es decir, las que NO existen
    en el dataset crudo. Así ninguna columna del propio partido (goles, tiros,
    tarjetas, xG, cuotas...) entra al modelo, sin importar cómo se llamen.
    """

    columnas_crudas = set(pd.read_parquet(config.DATASET_PATH).columns)

    columnas = [
        c for c in df_features.columns
        if c not in columnas_crudas and c != "target"
    ]

    columnas = [
        c for c in columnas
        if pd.api.types.is_numeric_dtype(df_features[c])
        or pd.api.types.is_bool_dtype(df_features[c])
    ]

    prohibidas = {"FTHG", "FTAG", config.COLUMNA_TARGET, "target"} & set(columnas)
    assert not prohibidas, f"Columnas prohibidas en X: {prohibidas}"
    assert columnas, "No se encontraron features: revisa DATASET_PATH y el dataset procesado."

    return columnas


# ============================================================
# 3. WALK-FORWARD
# ============================================================

def generar_folds(df_pool: pd.DataFrame) -> list:
    """
    Ventana expansiva por temporadas:
        train 2017-2020 -> val 2021
        train 2017-2021 -> val 2022
        ...
    """

    temporadas = sorted(df_pool["season"].unique())

    return [
        {"train": [int(t) for t in temporadas[:i]], "val": int(temporadas[i])}
        for i in range(config.MIN_TEMPORADAS_TRAIN, len(temporadas))
    ]


def dividir_fold(df_pool: pd.DataFrame, fold: dict):
    train = df_pool[df_pool["season"].isin(fold["train"])]
    val = df_pool[df_pool["season"] == fold["val"]]
    return train, val


# ============================================================
# 4. CONTEXTO DEL EXPERIMENTO
# ============================================================

@dataclass
class ContextoModelado:
    """Todo lo que necesitan baselines, búsqueda y candidato."""

    pool: pd.DataFrame
    test: pd.DataFrame
    columnas: list
    folds: list
    manifest: dict


def preparar_contexto(ruta: Path | None = None) -> ContextoModelado:
    """Carga datos, define features/folds y construye el manifiesto de datos."""

    ruta = Path(ruta) if ruta else config.PROCESSED_FEATURES_DATASET_PATH

    df = cargar_datos(ruta)
    columnas = obtener_columnas_features(df)

    pool = df[df["season"] < config.TEMPORADA_TEST].copy()
    test = df[df["season"] == config.TEMPORADA_TEST].copy()

    assert len(pool) > 0 and len(test) > 0, "Pool o test vacío: revisa las temporadas."

    folds = generar_folds(pool)
    assert folds, "No hay folds: revisa MIN_TEMPORADAS_TRAIN y las temporadas."

    sha = calcular_sha256(ruta)

    manifest = {
        "data_version": sha[:12],
        "sha256": sha,
        "archivo": ruta.name,
        "n_filas": int(len(df)),
        "n_filas_pool": int(len(pool)),
        "n_filas_test": int(len(test)),
        "n_features": int(len(columnas)),
        "n_folds": int(len(folds)),
        "temporadas": f"{config.PRIMERA_TEMPORADA_MODELO}-{config.TEMPORADA_TEST}",
    }

    return ContextoModelado(
        pool=pool,
        test=test,
        columnas=columnas,
        folds=folds,
        manifest=manifest,
    )