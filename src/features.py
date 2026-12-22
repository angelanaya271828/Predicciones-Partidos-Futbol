"""
Ingeniería de variables para predecir resultados de fútbol.

Principios que garantizan que no haya fuga de datos (leakage):

1. Corte por bloque. Cada partido solo "ve" partidos con fecha estrictamente
   anterior a la medianoche del primer día de su bloque (`fecha_inicio_bloque`,
   calculada por liga y temporada en dataset.asignar_jornada). Se excluyen la
   jornada completa, los partidos del mismo día y todo lo posterior.
2. Aislamiento por liga. Todo historial, promedio de liga, H2H y rating Elo se
   filtra primero por `league`, así que el consolidado multiliga no mezcla
   información aunque dos ligas compartan nombres de equipo.
3. Sin resultado no hay historial. Los partidos sin goles (futuros) nunca
   alimentan una variable, pero sí reciben variables calculadas del pasado.

Uso: `python -m src.features generar | resumen | validar`.
"""

import pandas as pd
import numpy as np
from pathlib import Path

try:
    from . import config
except ImportError:
    import config


# ============================================================
# 0. FECHA DE CORTE POR BLOQUE
# ============================================================

def _calcular_fecha_corte(df):
    """
    Calcula la fecha de corte de cada partido.

    La fecha de corte es la medianoche del primer día de su bloque
    (`fecha_inicio_bloque`). Un partido reprogramado forma su propio bloque, por
    lo que usa todo lo jugado antes de su fecha real.

    Args:
        df: partidos con `fecha_inicio_bloque`.

    Returns:
        pd.Series de Timestamps normalizados, alineada con `df`.

    Raises:
        ValueError: si falta la columna o hay valores nulos.
    """
    if "fecha_inicio_bloque" not in df.columns:
        raise ValueError(
            "Falta 'fecha_inicio_bloque'. Regenera el histórico con "
            "`python -m src.dataset jornada`."
        )

    fecha = pd.to_datetime(
        df["fecha_inicio_bloque"],
        errors="coerce"
    ).dt.normalize()

    if fecha.isna().any():
        raise ValueError(
            "Existen partidos sin fecha_inicio_bloque."
        )

    return fecha


# ============================================================
# 1. PREPARACIÓN DEL DATASET
# ============================================================

def preparar_dataset_features(df):
    """
    Valida y normaliza el dataset antes de generar variables.

    Revisa las columnas obligatorias, convierte tipos (fecha, temporada, jornada,
    goles) y agrega dos columnas auxiliares: `_match_id` (único en todo el
    consolidado, no por liga) y `_fecha_corte`.

    Args:
        df: partidos de una o varias ligas.

    Returns:
        Copia con índice reiniciado y columnas `_match_id` y `_fecha_corte`.

    Raises:
        ValueError: si faltan columnas o hay fecha, temporada o jornada nulas.
    """

    columnas_requeridas = [
        "league",
        "season",
        "matchday",
        "date",
        "home_team",
        "away_team",
        "FTHG",
        "FTAG"
    ]

    faltantes = [
        col for col in columnas_requeridas
        if col not in df.columns
    ]

    if faltantes:
        raise ValueError(
            f"Faltan columnas requeridas: {faltantes}"
        )

    resultado = df.copy().reset_index(drop=True)

    # Identificador interno para relacionar características
    # con el partido original.
    resultado["_match_id"] = np.arange(len(resultado))

    # Normalizar tipos de datos
    resultado["date"] = pd.to_datetime(
        resultado["date"],
        errors="coerce"
    )

    resultado["season"] = pd.to_numeric(
        resultado["season"],
        errors="coerce"
    )

    resultado["matchday"] = pd.to_numeric(
        resultado["matchday"],
        errors="coerce"
    )

    resultado["FTHG"] = pd.to_numeric(
        resultado["FTHG"],
        errors="coerce"
    )

    resultado["FTAG"] = pd.to_numeric(
        resultado["FTAG"],
        errors="coerce"
    )

    # Validar datos necesarios para establecer el corte
    if resultado[
        ["date", "season", "matchday"]
    ].isna().any().any():

        raise ValueError(
            "Existen partidos sin fecha, temporada o matchday. "
            "Corrige estos registros antes de generar features."
        )

    # La fecha de corte es la medianoche del primer día del bloque.
    resultado["_fecha_corte"] = _calcular_fecha_corte(resultado)

    return resultado


# ============================================================
# 2. CONSTRUCCIÓN DEL HISTORIAL POR EQUIPO
# ============================================================

def construir_historial_equipos(df):
    """
    Convierte cada partido en dos filas: una por equipo (formato largo).

    Cada fila trae la perspectiva del equipo (goles a favor/en contra, puntos,
    victoria/empate/derrota, portería a cero y estadísticas como tiros, córners o
    xG si existen). Conserva `league`, `season`, `date` y `venue` para filtrar
    después. Los partidos sin resultado quedan en NaN.

    Args:
        df: partidos preparados.

    Returns:
        DataFrame con 2 × n_partidos filas.
    """

    df = df.copy().reset_index(drop=True)

    if "_match_id" not in df.columns:
        df["_match_id"] = np.arange(len(df))

    estadisticas = {
        "shots_for": ("HS", "AS"),
        "shots_on_target_for": ("HST", "AST"),
        "corners_for": ("HC", "AC"),
        "yellow_cards_for": ("HY", "AY"),
        "red_cards_for": ("HR", "AR"),
        "fouls_for": ("HF", "AF"),
        "xg_for": ("HxG", "AxG")
    }

    registros = []

    for venue in ["home", "away"]:

        if venue == "home":
            team_col = "home_team"
            opponent_col = "away_team"
            gf_col = "FTHG"
            ga_col = "FTAG"
            stats_index = 0

        else:
            team_col = "away_team"
            opponent_col = "home_team"
            gf_col = "FTAG"
            ga_col = "FTHG"
            stats_index = 1

        historial = pd.DataFrame({
            "match_id": df["_match_id"],
            "league": df["league"],
            "season": df["season"],
            "matchday": df["matchday"],
            "date": df["date"],
            "team": df[team_col],
            "opponent": df[opponent_col],
            "venue": venue,
            "goals_for": df[gf_col],
            "goals_against": df[ga_col]
        })

        historial["goals_for"] = pd.to_numeric(
            historial["goals_for"],
            errors="coerce"
        )

        historial["goals_against"] = pd.to_numeric(
            historial["goals_against"],
            errors="coerce"
        )

        # Identificar partidos con resultado disponible
        valido = (
            historial["goals_for"].notna() &
            historial["goals_against"].notna()
        )

        # Resultados desde la perspectiva del equipo
        historial["points"] = (
            (historial["goals_for"] > historial["goals_against"]) * 3
            +
            (historial["goals_for"] == historial["goals_against"]) * 1
        ).where(valido)

        historial["win"] = (
            historial["goals_for"] > historial["goals_against"]
        ).where(valido).astype(float)

        historial["draw"] = (
            historial["goals_for"] == historial["goals_against"]
        ).where(valido).astype(float)

        historial["loss"] = (
            historial["goals_for"] < historial["goals_against"]
        ).where(valido).astype(float)

        historial["goal_difference"] = (
            historial["goals_for"] - historial["goals_against"]
        )

        historial["clean_sheet"] = (
            historial["goals_against"] == 0
        ).where(valido).astype(float)

        # Incorporar estadísticas según la localía histórica
        for feature, columns in estadisticas.items():

            source_col = columns[stats_index]

            if source_col in df.columns:

                historial[feature] = pd.to_numeric(
                    df[source_col],
                    errors="coerce"
                )

        registros.append(historial)

    df_historial = pd.concat(
        registros,
        ignore_index=True
    )

    return df_historial


def construir_historial_temporada(df):
    """Alias de compatibilidad: prepara `df` y devuelve su historial por equipo."""

    df_preparado = preparar_dataset_features(df)

    return construir_historial_equipos(df_preparado)


# ============================================================
# 3. FILTRADO DEL HISTORIAL ELEGIBLE
# ============================================================

def obtener_historial_previo(
    historial,
    partido,
    conservar_temporadas_anteriores=True
):
    """
    Devuelve el historial disponible antes de un partido (filtro anti-fuga).

    Conserva una fila solo si cumple todo lo siguiente:
    - es de la misma liga que el partido;
    - su fecha es estrictamente anterior a `_fecha_corte` (excluye la jornada,
      los partidos del mismo día y todo lo posterior);
    - tiene resultado;
    - es de la temporada del partido o anterior (solo la actual si
      `conservar_temporadas_anteriores=False`).

    Args:
        historial: salida de `construir_historial_equipos`.
        partido: fila de `preparar_dataset_features` (con `_fecha_corte`).
        conservar_temporadas_anteriores: si es False, solo la temporada actual.

    Returns:
        Copia del historial elegible de todos los equipos de esa liga.
    """

    misma_liga = (
        historial["league"] == partido["league"]
    )

    antes_del_corte = (
        historial["date"] < partido["_fecha_corte"]
    )

    resultado_disponible = (
        historial["goals_for"].notna() &
        historial["goals_against"].notna()
    )

    misma_temporada = (
        historial["season"] == partido["season"]
    )

    # La fecha de corte (inicio del bloque) ya excluye la jornada
    # objetivo y todo lo posterior, incluidos los partidos pendientes
    # que se juegan después; no hace falta filtrar por matchday.
    if conservar_temporadas_anteriores:

        temporada_elegible = (
            historial["season"] <= partido["season"]
        )

    else:

        temporada_elegible = misma_temporada

    mascara = (
        misma_liga &
        antes_del_corte &
        resultado_disponible &
        temporada_elegible
    )

    return historial.loc[mascara].copy()


# ============================================================
# 4. FUNCIONES AUXILIARES PARA CALCULAR FEATURES
# ============================================================

METRICAS_RENDIMIENTO = [
    "points",
    "win",
    "draw",
    "loss",
    "goals_for",
    "goals_against",
    "goal_difference",
    "clean_sheet",
    "shots_for",
    "shots_on_target_for",
    "corners_for",
    "yellow_cards_for",
    "red_cards_for",
    "fouls_for",
    "xg_for"
]

METRICAS_TEMPORADA = [
    "points",
    "win",
    "draw",
    "loss",
    "goals_for",
    "goals_against",
    "goal_difference",
    "clean_sheet"
]

METRICAS_EMA = [
    "points",
    "goals_for",
    "goals_against",
    "goal_difference",
    "win",
    "clean_sheet"
]


def seleccionar_historial_equipo(
    historial,
    partido,
    equipo,
    venue,
    conservar_temporadas_anteriores=True
):
    """
    Historial elegible de un equipo, en orden cronológico.

    Args:
        historial: historial de todos los equipos.
        partido: partido objetivo (define liga y fecha de corte).
        equipo: equipo cuyo historial se quiere.
        venue: None (todos sus partidos), "home" o "away".
        conservar_temporadas_anteriores: ver `obtener_historial_previo`.

    Returns:
        Historial del equipo ordenado por (`date`, `match_id`).
    """

    elegibles = obtener_historial_previo(
        historial,
        partido,
        conservar_temporadas_anteriores
    )

    elegibles = elegibles[
        elegibles["team"] == equipo
    ]

    if venue is not None:
        elegibles = elegibles[
            elegibles["venue"] == venue
        ]

    return elegibles.sort_values(
        ["date", "match_id"]
    ).copy()


def calcular_metricas_recientes(
    historial_equipo,
    ventanas,
    min_periods
):
    """
    Calcula promedios de los últimos N partidos de un equipo.

    Args:
        historial_equipo: historial elegible, ordenado cronológicamente.
        ventanas: tamaños de ventana N.
        min_periods: mínimo de datos válidos por métrica; si no se alcanza, NaN.

    Returns:
        dict con `matches_last_{N}` y `{metrica}_avg_last_{N}`.
    """

    datos = {}

    for ventana in ventanas:

        recientes = historial_equipo.tail(ventana)

        datos[f"matches_last_{ventana}"] = (
            recientes["points"].count()
        )

        for metrica in METRICAS_RENDIMIENTO:

            if metrica not in recientes.columns:
                continue

            nombre = f"{metrica}_avg_last_{ventana}"

            if recientes[metrica].count() >= min_periods:
                datos[nombre] = recientes[metrica].mean()
            else:
                datos[nombre] = np.nan

    return datos


def calcular_metricas_temporada(historial_equipo):
    """
    Calcula acumulados y promedios del historial recibido.

    Se espera el historial de la temporada en curso. Sin partidos, los promedios
    quedan en NaN.

    Args:
        historial_equipo: historial elegible del equipo.

    Returns:
        dict con `matches_played`, totales (`points_total`, `wins_total`, ...),
        `points_per_match`, `win_rate`, `goals_for_avg` y `goals_against_avg`.
    """

    datos = {}

    partidos = historial_equipo["points"].count()

    datos["matches_played"] = partidos

    for metrica in METRICAS_TEMPORADA:

        nombre = f"{metrica}s_total" if metrica in [
            "win", "draw", "loss"
        ] else f"{metrica}_total"

        # Mantener nombres de columnas originales:
        # wins_total, draws_total, losses_total.
        if metrica == "win":
            nombre = "wins_total"
        elif metrica == "draw":
            nombre = "draws_total"
        elif metrica == "loss":
            nombre = "losses_total"

        datos[nombre] = historial_equipo[metrica].sum()

    if partidos > 0:

        datos["points_per_match"] = (
            datos["points_total"] / partidos
        )

        datos["win_rate"] = (
            datos["wins_total"] / partidos
        )

        datos["goals_for_avg"] = (
            datos["goals_for_total"] / partidos
        )

        datos["goals_against_avg"] = (
            datos["goals_against_total"] / partidos
        )

    else:

        datos["points_per_match"] = np.nan
        datos["win_rate"] = np.nan
        datos["goals_for_avg"] = np.nan
        datos["goals_against_avg"] = np.nan

    return datos


def calcular_metricas_ema(historial_equipo, spans):
    """
    Calcula la media móvil exponencial (EMA) de las métricas de `METRICAS_EMA`.

    Usa `ewm(adjust=False)` sobre la serie sin NaN y toma el último valor.

    Args:
        historial_equipo: historial elegible, ordenado cronológicamente.
        spans: spans de la EMA.

    Returns:
        dict con `{metrica}_ema_{span}`; NaN si no hay datos.
    """

    datos = {}

    for metrica in METRICAS_EMA:

        for span in spans:

            nombre = f"{metrica}_ema_{span}"

            serie = historial_equipo[metrica].dropna()

            if len(serie) == 0:
                datos[nombre] = np.nan
            else:
                datos[nombre] = (
                    serie
                    .ewm(
                        span=span,
                        adjust=False,
                        min_periods=1
                    )
                    .mean()
                    .iloc[-1]
                )

    return datos


def generar_features_por_partido(
    df,
    tipo,
    incluir_localia=True,
    ventanas=(3, 5),
    min_periods=1,
    spans=(3, 5),
    reiniciar_por_temporada=True
):
    """
    Motor común de los grupos reciente, temporada y EMA.

    Para cada partido y para local y visitante, toma el historial previo (misma
    liga, antes del corte) y calcula las métricas del `tipo`. Con
    `incluir_localia`, repite el cálculo solo con los partidos del equipo en su
    condición actual: el local usa sus partidos como local y el visitante, los
    suyos como visitante (sufijos `_home` y `_away`).

    Alcance temporal: "temporada" usa solo la temporada actual; "ema" también si
    `reiniciar_por_temporada`; "reciente" cruza temporadas.

    Args:
        df: partidos de una o varias ligas.
        tipo: "reciente", "temporada" o "ema".
        incluir_localia: si agrega las variantes por localía.
        ventanas, min_periods: parámetros de "reciente".
        spans, reiniciar_por_temporada: parámetros de "ema".

    Returns:
        DataFrame con `_match_id` y las columnas `home_*` y `away_*`.

    Raises:
        ValueError: si `tipo` no existe.
    """

    df_preparado = preparar_dataset_features(df)

    historial = construir_historial_equipos(df_preparado)

    registros = []

    for _, partido in df_preparado.iterrows():

        registro = {
            "_match_id": partido["_match_id"]
        }

        equipos = [
            ("home", partido["home_team"]),
            ("away", partido["away_team"])
        ]

        for equipo_objetivo, equipo in equipos:

            # ------------------------------------------------
            # Determinar si se conservan temporadas anteriores
            # ------------------------------------------------

            if tipo == "temporada":

                conservar_anteriores = False

            elif tipo == "ema" and reiniciar_por_temporada:

                conservar_anteriores = False

            else:

                conservar_anteriores = True

            # ------------------------------------------------
            # Historial general del equipo
            # ------------------------------------------------

            historico_general = seleccionar_historial_equipo(
                historial,
                partido,
                equipo,
                venue=None,
                conservar_temporadas_anteriores=conservar_anteriores
            )

            if tipo == "reciente":

                features = calcular_metricas_recientes(
                    historico_general,
                    ventanas,
                    min_periods
                )

            elif tipo == "temporada":

                features = calcular_metricas_temporada(
                    historico_general
                )

            elif tipo == "ema":

                features = calcular_metricas_ema(
                    historico_general,
                    spans
                )

            else:

                raise ValueError(
                    f"Tipo de características desconocido: {tipo}"
                )

            for nombre, valor in features.items():

                registro[f"{equipo_objetivo}_{nombre}"] = valor

            # ------------------------------------------------
            # Historial específico por localía
            # ------------------------------------------------

            if incluir_localia:

                venue = equipo_objetivo

                historico_localia = seleccionar_historial_equipo(
                    historial,
                    partido,
                    equipo,
                    venue=venue,
                    conservar_temporadas_anteriores=conservar_anteriores
                )

                if tipo == "reciente":

                    features_localia = calcular_metricas_recientes(
                        historico_localia,
                        ventanas,
                        min_periods
                    )

                elif tipo == "temporada":

                    features_localia = calcular_metricas_temporada(
                        historico_localia
                    )

                elif tipo == "ema":

                    features_localia = calcular_metricas_ema(
                        historico_localia,
                        spans
                    )

                for nombre, valor in features_localia.items():

                    registro[
                        f"{equipo_objetivo}_{nombre}_{venue}"
                    ] = valor

        registros.append(registro)

    return pd.DataFrame(registros)


# ============================================================
# 5. FUNCIONES PÚBLICAS: RENDIMIENTO RECIENTE
# ============================================================

def calcular_ventanas_moviles(
    historial,
    ventanas=(3, 5),
    min_periods=1
):
    """
    Auxiliar heredado (el pipeline no lo usa): medias móviles con `shift(1)`.

    Agrupa por liga, temporada y equipo, por lo que reinicia cada temporada y no
    excluye al resto de la jornada. Para variables sin fuga usa
    `crear_features_rendimiento_reciente`.
    """

    historial = historial.copy()

    historial = historial.sort_values(
        ["league", "season", "team", "date", "match_id"]
    )

    for ventana in ventanas:

        for metrica in METRICAS_RENDIMIENTO:

            if metrica not in historial.columns:
                continue

            nombre = f"{metrica}_avg_last_{ventana}"

            historial[nombre] = (
                historial
                .groupby(["league", "season", "team"])[metrica]
                .transform(
                    lambda s: (
                        s.shift(1)
                        .rolling(
                            window=ventana,
                            min_periods=min_periods
                        )
                        .mean()
                    )
                )
            )

    return historial


def crear_features_rendimiento_reciente(
    df,
    ventanas=None,
    min_periods=None,
    incluir_localia=None
):
    """
    Genera variables de rendimiento reciente (últimos N partidos).

    Incluye temporadas anteriores. Ejemplos: `home_points_avg_last_5`,
    `away_goals_for_avg_last_5_away`.

    Args:
        df: partidos de una o varias ligas.
        ventanas, min_periods, incluir_localia: si son None, se toman de `config`.

    Returns:
        `df` original más las variables nuevas, con el mismo número de filas.
    """

    if ventanas is None:
        ventanas = config.VENTANAS_MOVILES_FEATURES_RENDIMIENTO_RECIENTE

    if min_periods is None:
        min_periods = config.MIN_PERIODS_FEATURES_RENDIMIENTO_RECIENTE

    if incluir_localia is None:
        incluir_localia = config.INCLUIR_LOCALIA_FEATURES_RENDIMIENTO_RECIENTE

    features = generar_features_por_partido(
        df,
        tipo="reciente",
        ventanas=ventanas,
        min_periods=min_periods,
        incluir_localia=incluir_localia
    )

    resultado = preparar_dataset_features(df)

    resultado = resultado.merge(
        features,
        on="_match_id",
        how="left",
        validate="one_to_one"
    )

    return resultado.drop(
        columns=["_match_id", "_fecha_corte"]
    )


# ============================================================
# 6. FUNCIONES PÚBLICAS: ACUMULADOS DE TEMPORADA
# ============================================================

def calcular_acumulados(historial, group_cols):
    """
    Auxiliar heredado (el pipeline no lo usa): acumulados con `shift(1)`.

    Si se usa, `group_cols` debe incluir "league" para no mezclar ligas. No
    excluye al resto de la jornada; para variables sin fuga usa
    `crear_features_temporada`.
    """

    historial = historial.copy()

    historial = historial.sort_values(
        group_cols + ["date", "match_id"]
    )

    agrupado = historial.groupby(
        group_cols,
        sort=False
    )

    historial["matches_played"] = (
        agrupado["points"]
        .transform(lambda s: s.shift(1).notna().cumsum())
    )

    for metrica in METRICAS_TEMPORADA:

        if metrica == "win":
            nombre = "wins_total"
        elif metrica == "draw":
            nombre = "draws_total"
        elif metrica == "loss":
            nombre = "losses_total"
        else:
            nombre = f"{metrica}_total"

        historial[nombre] = agrupado[metrica].transform(
            lambda s: s.shift(1).cumsum()
        )

    partidos = historial["matches_played"].replace(0, np.nan)

    historial["points_per_match"] = (
        historial["points_total"] / partidos
    )

    historial["win_rate"] = (
        historial["wins_total"] / partidos
    )

    historial["goals_for_avg"] = (
        historial["goals_for_total"] / partidos
    )

    historial["goals_against_avg"] = (
        historial["goals_against_total"] / partidos
    )

    return historial


def crear_features_temporada(
    df,
    incluir_localia=None
):
    """
    Genera acumulados de la temporada en curso para local y visitante.

    Se reinician cada temporada y solo usan partidos anteriores al corte.
    Ejemplos: `home_points_per_match`, `away_wins_total`.

    Args:
        df: partidos de una o varias ligas.
        incluir_localia: si es None, se toma de `config`.

    Returns:
        `df` original más las variables nuevas.
    """

    if incluir_localia is None:
        incluir_localia = config.INCLUIR_LOCALIA_FEATURES_TEMPORADA

    features = generar_features_por_partido(
        df,
        tipo="temporada",
        incluir_localia=incluir_localia
    )

    resultado = preparar_dataset_features(df)

    resultado = resultado.merge(
        features,
        on="_match_id",
        how="left",
        validate="one_to_one"
    )

    return resultado.drop(
        columns=["_match_id", "_fecha_corte"]
    )


# ============================================================
# 7. FUNCIONES PÚBLICAS: EMA
# ============================================================

def calcular_ema(
    historial,
    spans=(3, 5),
    group_cols=None
):
    """
    Auxiliar heredado (el pipeline no lo usa): EMA con `shift(1)`.

    `group_cols` por defecto es (liga, temporada, equipo). Para variables sin
    fuga usa `crear_features_ema`.
    """

    historial = historial.copy()

    if group_cols is None:
        group_cols = ["league", "season", "team"]

    historial = historial.sort_values(
        group_cols + ["date", "match_id"]
    )

    agrupado = historial.groupby(
        group_cols,
        sort=False
    )

    for metrica in METRICAS_EMA:

        if metrica not in historial.columns:
            continue

        for span in spans:

            nombre = f"{metrica}_ema_{span}"

            historial[nombre] = agrupado[metrica].transform(
                lambda s: (
                    s.shift(1)
                    .ewm(
                        span=span,
                        adjust=False,
                        min_periods=1
                    )
                    .mean()
                )
            )

    return historial


def crear_features_ema(
    df,
    spans=None,
    incluir_localia=None,
    reiniciar_por_temporada=None
):
    """
    Genera medias móviles exponenciales de resultados para local y visitante.

    Solo usa partidos anteriores al corte. Con `reiniciar_por_temporada` se
    calcula únicamente con la temporada en curso. Ejemplos: `home_points_ema_5`.

    Args:
        df: partidos de una o varias ligas.
        spans, incluir_localia, reiniciar_por_temporada: si son None, se toman
            de `config`.

    Returns:
        `df` original más las variables nuevas.
    """

    if spans is None:
        spans = config.SPAN_EMA_FEATURES_TEMPORADA

    if incluir_localia is None:
        incluir_localia = config.INCLUIR_LOCALIA_FEATURES_EMA

    if reiniciar_por_temporada is None:
        reiniciar_por_temporada = config.REINICIAR_POR_TEMPORADA_FEATURES_EMA

    features = generar_features_por_partido(
        df,
        tipo="ema",
        spans=spans,
        incluir_localia=incluir_localia,
        reiniciar_por_temporada=reiniciar_por_temporada
    )

    resultado = preparar_dataset_features(df)

    resultado = resultado.merge(
        features,
        on="_match_id",
        how="left",
        validate="one_to_one"
    )

    return resultado.drop(
        columns=["_match_id", "_fecha_corte"]
    )



# ============================================================
# 8. FORTALEZA OFENSIVA Y DEFENSIVA
# ============================================================

def calcular_fortalezas_equipo(
    historial_equipo,
    historial_liga,
    venue=None,
    prior_matches=5
):
    """
    Calcula la fortaleza ofensiva y defensiva de un equipo frente a su liga.

    - Ataque = goles marcados suavizados / promedio de goles de la liga.
    - Defensa = promedio de goles recibidos de la liga / goles recibidos
      suavizados del equipo (más alto = mejor defensa).

    El suavizado agrega `prior_matches` partidos "promedio de liga" para
    estabilizar muestras pequeñas.

    Args:
        historial_equipo: historial elegible del equipo.
        historial_liga: historial elegible de todos los equipos de LA MISMA liga.
        venue: None, "home" o "away" (filtra ambos historiales).
        prior_matches: partidos equivalentes del suavizado.

    Returns:
        dict con `attack_strength`, `defense_strength` y `matches_strength`
        (NaN y 0 si no hay datos).
    """

    # --------------------------------------------------------
    # 1. Filtrar por localía, cuando corresponda
    # --------------------------------------------------------

    if venue is not None:

        historial_equipo = historial_equipo[
            historial_equipo["venue"] == venue
        ]

        historial_liga = historial_liga[
            historial_liga["venue"] == venue
        ]

    # --------------------------------------------------------
    # 2. Eliminar registros sin resultados
    # --------------------------------------------------------

    historial_equipo = historial_equipo.dropna(
        subset=["goals_for", "goals_against"]
    )

    historial_liga = historial_liga.dropna(
        subset=["goals_for", "goals_against"]
    )

    # --------------------------------------------------------
    # 3. Calcular promedios de referencia de la liga
    # --------------------------------------------------------

    if historial_liga.empty:

        return {
            "attack_strength": np.nan,
            "defense_strength": np.nan,
            "matches_strength": 0
        }

    promedio_goles_liga = historial_liga[
        "goals_for"
    ].mean()

    promedio_goles_recibidos_liga = historial_liga[
        "goals_against"
    ].mean()

    # Evitar divisiones entre cero
    if (
        pd.isna(promedio_goles_liga)
        or pd.isna(promedio_goles_recibidos_liga)
        or promedio_goles_liga <= 0
        or promedio_goles_recibidos_liga <= 0
    ):

        return {
            "attack_strength": np.nan,
            "defense_strength": np.nan,
            "matches_strength": 0
        }

    # --------------------------------------------------------
    # 4. Calcular estadísticas del equipo
    # --------------------------------------------------------

    partidos = len(historial_equipo)

    if partidos == 0:

        return {
            "attack_strength": np.nan,
            "defense_strength": np.nan,
            "matches_strength": 0
        }

    goles_marcados = historial_equipo[
        "goals_for"
    ].sum()

    goles_recibidos = historial_equipo[
        "goals_against"
    ].sum()

    # --------------------------------------------------------
    # 5. Aplicar smoothing
    # --------------------------------------------------------

    # Se agregan observaciones equivalentes al promedio
    # de la liga para estabilizar muestras pequeñas.

    goles_marcados_suavizados = (
        goles_marcados
        + prior_matches * promedio_goles_liga
    ) / (partidos + prior_matches)

    goles_recibidos_suavizados = (
        goles_recibidos
        + prior_matches * promedio_goles_recibidos_liga
    ) / (partidos + prior_matches)

    # --------------------------------------------------------
    # 6. Calcular fortalezas relativas
    # --------------------------------------------------------

    attack_strength = (
        goles_marcados_suavizados /
        promedio_goles_liga
    )

    defense_strength = (
        promedio_goles_recibidos_liga /
        goles_recibidos_suavizados
    )

    return {
        "attack_strength": attack_strength,
        "defense_strength": defense_strength,
        "matches_strength": partidos
    }


def crear_features_fortaleza(
    df,
    incluir_localia=True,
    prior_matches=5
):
    """
    Genera fortaleza ofensiva y defensiva de local y visitante.

    Usa el historial elegible de la liga (incluye temporadas anteriores), sin
    mezclar ligas. Variables: `{home|away}_attack_strength`,
    `_defense_strength`, `_matches_strength` y, con localía, sus versiones
    `_home` / `_away`.

    Args:
        df: partidos de una o varias ligas.
        incluir_localia: si agrega las variantes por localía.
        prior_matches: partidos equivalentes del suavizado.

    Returns:
        `df` original más las variables nuevas.
    """

    # --------------------------------------------------------
    # 1. Preparar dataset e historial por equipo
    # --------------------------------------------------------

    df_preparado = preparar_dataset_features(df)

    historial = construir_historial_equipos(
        df_preparado
    )

    registros = []

    # --------------------------------------------------------
    # 2. Calcular fortalezas para cada partido objetivo
    # --------------------------------------------------------

    for _, partido in df_preparado.iterrows():

        registro = {
            "_match_id": partido["_match_id"]
        }

        # Obtener todos los partidos elegibles de la liga.
        # Este historial ya excluye la jornada objetivo,
        # los partidos posteriores al corte y los aplazados
        # que todavía no se habían disputado.
        historial_elegible = obtener_historial_previo(
            historial,
            partido,
            conservar_temporadas_anteriores=True
        )

        # ----------------------------------------------------
        # 3. Fortaleza de local y visitante
        # ----------------------------------------------------

        equipos = [
            ("home", partido["home_team"]),
            ("away", partido["away_team"])
        ]

        for equipo_objetivo, equipo in equipos:

            historial_equipo = historial_elegible[
                historial_elegible["team"] == equipo
            ].copy()

            # Fortaleza general
            fortalezas = calcular_fortalezas_equipo(
                historial_equipo=historial_equipo,
                historial_liga=historial_elegible,
                venue=None,
                prior_matches=prior_matches
            )

            registro[
                f"{equipo_objetivo}_attack_strength"
            ] = fortalezas["attack_strength"]

            registro[
                f"{equipo_objetivo}_defense_strength"
            ] = fortalezas["defense_strength"]

            registro[
                f"{equipo_objetivo}_matches_strength"
            ] = fortalezas["matches_strength"]

            # ------------------------------------------------
            # 4. Fortaleza específica por localía
            # ------------------------------------------------

            if incluir_localia:

                venue = equipo_objetivo

                fortalezas_localia = calcular_fortalezas_equipo(
                    historial_equipo=historial_equipo,
                    historial_liga=historial_elegible,
                    venue=venue,
                    prior_matches=prior_matches
                )

                registro[
                    f"{equipo_objetivo}_attack_strength_{venue}"
                ] = fortalezas_localia["attack_strength"]

                registro[
                    f"{equipo_objetivo}_defense_strength_{venue}"
                ] = fortalezas_localia["defense_strength"]

                registro[
                    f"{equipo_objetivo}_matches_strength_{venue}"
                ] = fortalezas_localia["matches_strength"]

        registros.append(registro)

    # --------------------------------------------------------
    # 5. Integrar características con dataset original
    # --------------------------------------------------------

    features = pd.DataFrame(registros)

    resultado = df_preparado.merge(
        features,
        on="_match_id",
        how="left",
        validate="one_to_one"
    )

    resultado = resultado.drop(
        columns=["_match_id", "_fecha_corte"]
    )

    return resultado



# ============================================================
# 9. HEAD-TO-HEAD (H2H)
# ============================================================

def preparar_partidos_h2h(df):
    """
    Valida y normaliza el dataset para H2H y Elo.

    Igual que `preparar_dataset_features`: convierte tipos y agrega `_match_id`
    (único en todo el consolidado) y `_fecha_corte`.

    Args:
        df: partidos de una o varias ligas.

    Returns:
        Copia con índice reiniciado y columnas auxiliares.

    Raises:
        ValueError: si faltan columnas o hay liga, temporada, jornada o fecha
            nulas.
    """

    columnas = [
        "league",
        "season",
        "matchday",
        "date",
        "home_team",
        "away_team",
        "FTHG",
        "FTAG"
    ]

    faltantes = [col for col in columnas if col not in df.columns]

    if faltantes:
        raise ValueError(
            f"Faltan columnas requeridas para H2H: {faltantes}"
        )

    partidos = df.copy().reset_index(drop=True)
    partidos["_match_id"] = np.arange(len(partidos))

    partidos["date"] = pd.to_datetime(
        partidos["date"], errors="coerce"
    )

    partidos["season"] = pd.to_numeric(
        partidos["season"], errors="coerce"
    )

    partidos["matchday"] = pd.to_numeric(
        partidos["matchday"], errors="coerce"
    )

    partidos["FTHG"] = pd.to_numeric(
        partidos["FTHG"], errors="coerce"
    )

    partidos["FTAG"] = pd.to_numeric(
        partidos["FTAG"], errors="coerce"
    )

    if partidos[
        ["league", "season", "matchday", "date"]
    ].isna().any().any():
        raise ValueError(
            "Hay registros sin liga, temporada, jornada o fecha."
        )

    # Fecha de corte: medianoche del primer día del bloque.
    partidos["_fecha_corte"] = _calcular_fecha_corte(partidos)

    return partidos


def calcular_h2h_partido(
    partidos,
    partido,
    last_n=5
):
    """
    Calcula el historial directo entre local y visitante de un partido.

    Toma los últimos `last_n` enfrentamientos de la misma liga, en cualquier
    condición de localía y de cualquier temporada, con fecha anterior al corte.
    Todo se expresa desde la perspectiva del local del partido objetivo.

    Args:
        partidos: salida de `preparar_partidos_h2h`.
        partido: partido objetivo.
        last_n: máximo de enfrentamientos considerados.

    Returns:
        dict con `h2h_matches`, promedios de puntos y goles, tasas de
        victoria/empate/derrota y la perspectiva del visitante. NaN si no hay
        enfrentamientos previos.
    """

    local = partido["home_team"]
    visitante = partido["away_team"]

    # Seleccionar enfrentamientos entre los dos equipos.
    enfrentamientos = partidos[
        (partidos["league"] == partido["league"])
        & (
            (
                (partidos["home_team"] == local)
                & (partidos["away_team"] == visitante)
            )
            |
            (
                (partidos["home_team"] == visitante)
                & (partidos["away_team"] == local)
            )
        )
        & (partidos["date"] < partido["_fecha_corte"])
        & partidos["FTHG"].notna()
        & partidos["FTAG"].notna()
    ].copy()

    # Orden cronológico y selección de los últimos N encuentros.
    enfrentamientos = (
        enfrentamientos
        .sort_values(["date", "_match_id"])
        .tail(last_n)
    )

    n = len(enfrentamientos)

    if n == 0:
        return {
            "h2h_matches": 0,
            "h2h_points_avg": np.nan,
            "h2h_goals_avg": np.nan,
            "h2h_goals_against_avg": np.nan,
            "h2h_goal_difference_avg": np.nan,
            "h2h_win_rate": np.nan,
            "h2h_draw_rate": np.nan,
            "h2h_loss_rate": np.nan
        }

    # Convertir cada enfrentamiento a la perspectiva
    # del equipo local del partido que queremos predecir.
    local_es_local_historico = (
        enfrentamientos["home_team"] == local
    )

    goles_local = np.where(
        local_es_local_historico,
        enfrentamientos["FTHG"],
        enfrentamientos["FTAG"]
    )

    goles_visitante = np.where(
        local_es_local_historico,
        enfrentamientos["FTAG"],
        enfrentamientos["FTHG"]
    )

    puntos_local = np.select(
        [
            goles_local > goles_visitante,
            goles_local == goles_visitante
        ],
        [3, 1],
        default=0
    )

    puntos_visitante = np.select(
        [
            goles_visitante > goles_local,
            goles_visitante == goles_local
        ],
        [3, 1],
        default=0
    )

    victorias = (goles_local > goles_visitante).sum()
    empates = (goles_local == goles_visitante).sum()
    derrotas = (goles_local < goles_visitante).sum()

    return {
        "h2h_matches": n,

        "h2h_points_avg": puntos_local.mean(),

        "h2h_goals_avg": np.mean(goles_local),

        "h2h_goals_against_avg": np.mean(goles_visitante),

        "h2h_goal_difference_avg": (
            np.mean(goles_local - goles_visitante)
        ),

        "h2h_win_rate": victorias / n,

        "h2h_draw_rate": empates / n,

        "h2h_loss_rate": derrotas / n,

        # Perspectiva del visitante
        "h2h_away_points_avg": puntos_visitante.mean(),

        "h2h_away_win_rate": derrotas / n
    }


def crear_features_h2h(
    df,
    last_n=5
):
    """
    Genera variables de enfrentamientos directos (H2H) para cada partido.

    Args:
        df: partidos de una o varias ligas.
        last_n: máximo de enfrentamientos previos (>= 1).

    Returns:
        `df` original más las variables `h2h_*`.

    Raises:
        ValueError: si `last_n` < 1.
    """

    if last_n < 1:
        raise ValueError("last_n debe ser mayor o igual a 1.")

    partidos = preparar_partidos_h2h(df)

    registros = []

    for _, partido in partidos.iterrows():

        features = calcular_h2h_partido(
            partidos=partidos,
            partido=partido,
            last_n=last_n
        )

        features["_match_id"] = partido["_match_id"]

        registros.append(features)

    features_df = pd.DataFrame(registros)

    resultado = partidos.merge(
        features_df,
        on="_match_id",
        how="left",
        validate="one_to_one"
    )

    return resultado.drop(
        columns=["_match_id", "_fecha_corte"]
    )




# ============================================================
# 10. ELO RATING
# ============================================================

def calcular_expectativa_elo(
    rating_home,
    rating_away,
    home_advantage=65
):
    """
    Calcula la probabilidad esperada (puntos esperados) del local según Elo.

    Args:
        rating_home: rating del local.
        rating_away: rating del visitante.
        home_advantage: puntos Elo extra por jugar en casa.

    Returns:
        Valor en [0, 1]: 1 = victoria local, 0.5 = empate, 0 = derrota.
    """

    diferencia = (
        rating_home
        + home_advantage
        - rating_away
    )

    expectativa_home = (
        1 / (1 + 10 ** (-diferencia / 400))
    )

    return expectativa_home


def actualizar_rating_elo(
    rating_home,
    rating_away,
    goals_home,
    goals_away,
    k_factor=20,
    home_advantage=65
):
    """
    Actualiza los ratings Elo de ambos equipos tras un partido.

    Resultado real del local: victoria 1, empate 0.5, derrota 0. La actualización
    es de suma cero. Si falta algún gol, devuelve los ratings sin cambios.

    Args:
        rating_home, rating_away: ratings previos.
        goals_home, goals_away: goles del partido.
        k_factor: magnitud máxima del ajuste.
        home_advantage: ventaja de local en puntos Elo.

    Returns:
        Tupla (nuevo_rating_home, nuevo_rating_away).
    """

    if pd.isna(goals_home) or pd.isna(goals_away):
        return rating_home, rating_away

    expectativa_home = calcular_expectativa_elo(
        rating_home,
        rating_away,
        home_advantage
    )

    if goals_home > goals_away:
        resultado_home = 1.0

    elif goals_home == goals_away:
        resultado_home = 0.5

    else:
        resultado_home = 0.0

    cambio = k_factor * (
        resultado_home - expectativa_home
    )

    nuevo_rating_home = rating_home + cambio
    nuevo_rating_away = rating_away - cambio

    return nuevo_rating_home, nuevo_rating_away


def calcular_ratings_elo_hasta_corte(
    partidos,
    fecha_corte,
    league,
    season_objetivo,
    initial_rating=1500,
    k_factor=20,
    home_advantage=65,
    season_regression=0.75
):
    """
    Reconstruye los ratings Elo de UNA liga usando solo partidos previos al corte.

    - Solo se usan partidos de `league` con resultado y fecha < `fecha_corte`.
    - Los partidos de un mismo día se actualizan en bloque, con los ratings
      vigentes al inicio de ese día.
    - Al cambiar de temporada, los ratings regresan hacia `initial_rating`
      (factor `season_regression`). Esa regresión también se aplica cuando la
      temporada objetivo aún no tiene partidos previos al corte (jornada 1).
    - Equipos sin historial en esa liga parten de `initial_rating`.

    Args:
        partidos: salida de `preparar_partidos_h2h`.
        fecha_corte: fecha de corte del partido objetivo.
        league: liga a reconstruir.
        season_objetivo: temporada del partido objetivo.
        initial_rating, k_factor, home_advantage, season_regression:
            parámetros Elo.

    Returns:
        dict {equipo: rating} vigente al corte.
    """

    historial = partidos[
        (partidos["league"] == league)
        & (partidos["season"] <= season_objetivo)
        & (partidos["date"] < fecha_corte)
        & partidos["FTHG"].notna()
        & partidos["FTAG"].notna()
    ].copy()

    historial = historial.sort_values(
        ["season", "date", "_match_id"]
    )

    ratings = {}
    temporada_actual = None

    # Agrupar por temporada y día.
    # Los partidos del mismo día se actualizan simultáneamente.
    for (season, fecha), partidos_dia in historial.groupby(
        [
            "season",
            historial["date"].dt.normalize()
        ],
        sort=True
    ):

        # Regresión de ratings al cambiar de temporada.
        if temporada_actual is None:

            temporada_actual = season

        elif season != temporada_actual:

            ratings = {
                equipo: (
                    initial_rating
                    + season_regression * (
                        rating - initial_rating
                    )
                )
                for equipo, rating in ratings.items()
            }

            temporada_actual = season

        cambios_dia = {}

        # Todos los partidos del día utilizan los ratings
        # disponibles antes de comenzar ese día.
        for _, partido in partidos_dia.iterrows():

            local = partido["home_team"]
            visitante = partido["away_team"]

            rating_home = ratings.get(
                local,
                initial_rating
            )

            rating_away = ratings.get(
                visitante,
                initial_rating
            )

            nuevo_home, nuevo_away = actualizar_rating_elo(
                rating_home=rating_home,
                rating_away=rating_away,
                goals_home=partido["FTHG"],
                goals_away=partido["FTAG"],
                k_factor=k_factor,
                home_advantage=home_advantage
            )

            # Acumular cambios sin modificar ratings
            # hasta terminar todos los partidos del día.
            cambios_dia[local] = (
                cambios_dia.get(local, 0)
                + nuevo_home - rating_home
            )

            cambios_dia[visitante] = (
                cambios_dia.get(visitante, 0)
                + nuevo_away - rating_away
            )

        # Aplicar simultáneamente los cambios del día.
        for equipo, cambio in cambios_dia.items():

            ratings[equipo] = (
                ratings.get(equipo, initial_rating)
                + cambio
            )

    # Si la temporada objetivo todavía no tiene partidos previos al corte
    # (jornada 1), el cambio de temporada no se procesó dentro del bucle:
    # se aplica aquí para que J1 use los mismos ratings regresados que J2+.
    if temporada_actual is not None and season_objetivo > temporada_actual:

        ratings = {
            equipo: (
                initial_rating
                + season_regression * (
                    rating - initial_rating
                )
            )
            for equipo, rating in ratings.items()
        }

    return ratings


def crear_features_elo(
    df,
    initial_rating=1500,
    k_factor=20,
    home_advantage=65,
    season_regression=0.75
):
    """
    Genera variables Elo para cada partido, calculadas por liga.

    Variables: `home_elo_rating`, `away_elo_rating`, `elo_rating_difference`,
    `elo_home_expected_score`, `elo_away_expected_score`. Los ratings se
    reconstruyen con resultados anteriores al corte y se guardan en caché por
    (liga, temporada, fecha de corte).

    Args:
        df: partidos de una o varias ligas.
        initial_rating, k_factor, home_advantage, season_regression:
            parámetros Elo.

    Returns:
        `df` original más las variables Elo.
    """

    partidos = preparar_partidos_h2h(df)

    # Caché para evitar reconstruir los ratings varias veces
    # cuando diferentes partidos pertenecen a la misma jornada.
    cache_ratings = {}

    registros = []

    for _, partido in partidos.iterrows():

        clave = (
            partido["league"],
            partido["season"],
            partido["_fecha_corte"]
        )

        if clave not in cache_ratings:

            ratings = calcular_ratings_elo_hasta_corte(
                partidos=partidos,
                fecha_corte=partido["_fecha_corte"],
                league=partido["league"],
                season_objetivo=partido["season"],
                initial_rating=initial_rating,
                k_factor=k_factor,
                home_advantage=home_advantage,
                season_regression=season_regression
            )

            cache_ratings[clave] = ratings

        ratings = cache_ratings[clave]

        local = partido["home_team"]
        visitante = partido["away_team"]

        rating_home = ratings.get(
            local,
            initial_rating
        )

        rating_away = ratings.get(
            visitante,
            initial_rating
        )

        expectativa_home = calcular_expectativa_elo(
            rating_home,
            rating_away,
            home_advantage
        )

        registros.append({
            "_match_id": partido["_match_id"],

            "home_elo_rating": rating_home,

            "away_elo_rating": rating_away,

            "elo_rating_difference": (
                rating_home - rating_away
            ),

            "elo_home_expected_score": expectativa_home,

            "elo_away_expected_score": (
                1 - expectativa_home
            )
        })

    features = pd.DataFrame(registros)

    resultado = partidos.merge(
        features,
        on="_match_id",
        how="left",
        validate="one_to_one"
    )

    return resultado.drop(
        columns=["_match_id", "_fecha_corte"]
    )



# ============================================================
# 10B. CALENDARIO Y LIGA
# ============================================================

def crear_features_calendario(df):
    """
    Genera variables de calendario y de liga, conocidas antes del partido.

    No usan resultados, solo la fecha programada y la liga del propio
    partido, por lo que no pueden causar fuga de datos.

    Variables:
        day_of_week: día de la semana (0 = lunes ... 6 = domingo).
        is_weekend: 1 si se juega sábado o domingo, 0 en otro caso.
        month: mes del calendario (1-12).
        league_<slug>: una columna 0/1 por liga de `config.LEAGUE_SLUGS`
            (por ejemplo `league_la_liga`, `league_premier_league`).

    Args:
        df: partidos de una o varias ligas.

    Returns:
        `df` original más las variables nuevas.

    Raises:
        ValueError: si hay una liga ausente de `config.LEAGUE_SLUGS`.
    """

    resultado = preparar_dataset_features(df)

    desconocidas = sorted(
        set(resultado["league"].unique()) - set(config.LEAGUE_SLUGS)
    )

    if desconocidas:
        raise ValueError(
            f"Ligas sin alias en config.LEAGUE_SLUGS: {desconocidas}"
        )

    fecha = resultado["date"]

    resultado["day_of_week"] = fecha.dt.dayofweek
    resultado["is_weekend"] = (fecha.dt.dayofweek >= 5).astype(int)
    resultado["month"] = fecha.dt.month

    # Una columna por liga configurada, aunque no aparezca en los datos,
    # para que el esquema sea estable al agregar ligas.
    for liga, slug in config.LEAGUE_SLUGS.items():
        resultado[f"league_{slug}"] = (
            resultado["league"] == liga
        ).astype(int)

    return resultado.drop(
        columns=["_match_id", "_fecha_corte"]
    )



# ============================================================
# 11. ORQUESTADOR DE FEATURE ENGINEERING
# ============================================================

def seleccionar_variables_grupo(
    df_features,
    columnas_originales,
    nombre_grupo,
    variables=None
):
    """
    Selecciona las columnas que un grupo aportará al dataset final.

    Args:
        df_features: salida de la función del grupo.
        columnas_originales: columnas del dataset de entrada (se excluyen).
        nombre_grupo: nombre del grupo (para los mensajes de error).
        variables: None = todas las generadas; lista = solo esas.

    Returns:
        DataFrame solo con las variables seleccionadas.

    Raises:
        TypeError: si `variables` no es lista ni None.
        ValueError: si alguna variable pedida no existe en el grupo.
    """

    # Identificar las columnas generadas por el grupo.
    columnas_generadas = [
        col for col in df_features.columns
        if col not in columnas_originales
    ]

    # None significa incluir todas las variables.
    if variables is None:
        seleccionadas = columnas_generadas

    else:

        if not isinstance(variables, list):
            raise TypeError(
                f"La selección de variables de '{nombre_grupo}' "
                "debe ser una lista o None."
            )

        # Validar que todas las variables solicitadas existan.
        inexistentes = [
            col for col in variables
            if col not in columnas_generadas
        ]

        if inexistentes:
            raise ValueError(
                f"Variables no encontradas en el grupo "
                f"'{nombre_grupo}': {inexistentes}\n"
                f"Variables disponibles: {columnas_generadas}"
            )

        seleccionadas = variables

    return df_features[seleccionadas].copy()


def generar_dataset_features(
    df=None,
    ruta_entrada=None,
    ruta_salida=None,
    guardar=True
):
    """
    Ejecuta los grupos habilitados en `config.FEATURES_CONFIG` y arma el dataset final.

    Cada grupo se calcula sobre el mismo `df` de entrada, por liga y sin fuga, y
    sus columnas se agregan a las originales. El archivo de salida se SOBRESCRIBE
    completo: los grupos deshabilitados no aparecerán en él.

    Args:
        df: partidos; si es None se lee `ruta_entrada`.
        ruta_entrada: por defecto `config.DATASET_PATH` (consolidado).
        ruta_salida: por defecto `config.PROCESSED_FEATURES_DATASET_PATH`.
        guardar: si es True, escribe el parquet de salida.

    Returns:
        DataFrame original más las variables seleccionadas, mismo orden de filas.

    Raises:
        FileNotFoundError: si no existe el dataset de entrada.
        KeyError: si un grupo no está en `FEATURES_CONFIG`.
        ValueError: si un grupo cambia el número de filas o duplica columnas.
    """

    # --------------------------------------------------------
    # 1. Cargar dataset de entrada
    # --------------------------------------------------------

    if df is None:

        if ruta_entrada is None:
            ruta_entrada = config.DATASET_PATH

        ruta_entrada = Path(ruta_entrada)

        if not ruta_entrada.exists():
            raise FileNotFoundError(
                f"No se encontró el dataset de entrada: "
                f"{ruta_entrada}"
            )

        print(f"Leyendo dataset: {ruta_entrada}")

        df = pd.read_parquet(ruta_entrada)

    else:
        df = df.copy()

    # Conservar las columnas originales y el orden de las filas.
    df = df.reset_index(drop=True)

    columnas_originales = df.columns.tolist()

    resultado = df.copy()

    # --------------------------------------------------------
    # 2. Definir las funciones y parámetros de cada grupo
    # --------------------------------------------------------

    grupos = {

        "rendimiento_reciente": {
            "funcion": crear_features_rendimiento_reciente,
            "parametros": {
                "ventanas": (
                    config.VENTANAS_MOVILES_FEATURES_RENDIMIENTO_RECIENTE
                ),
                "min_periods": (
                    config.MIN_PERIODS_FEATURES_RENDIMIENTO_RECIENTE
                ),
                "incluir_localia": (
                    config.INCLUIR_LOCALIA_FEATURES_RENDIMIENTO_RECIENTE
                ),
            },
        },

        "temporada": {
            "funcion": crear_features_temporada,
            "parametros": {
                "incluir_localia": (
                    config.INCLUIR_LOCALIA_FEATURES_TEMPORADA
                ),
            },
        },

        "ema": {
            "funcion": crear_features_ema,
            "parametros": {
                "spans": config.SPAN_EMA_FEATURES_TEMPORADA,
                "incluir_localia": (
                    config.INCLUIR_LOCALIA_FEATURES_EMA
                ),
                "reiniciar_por_temporada": (
                    config.REINICIAR_POR_TEMPORADA_FEATURES_EMA
                ),
            },
        },

        "fortaleza": {
            "funcion": crear_features_fortaleza,
            "parametros": {
                "incluir_localia": (
                    config.INCLUIR_LOCALIA_FEATURES_FORTALEZA
                ),
                "prior_matches": (
                    config.PRIOR_MATCHES_FEATURES_FORTALEZA
                ),
            },
        },

        "h2h": {
            "funcion": crear_features_h2h,
            "parametros": {
                "last_n": config.PRIOR_MATCHES_FEATURES_H2H,
            },
        },

        "calendario": {
            "funcion": crear_features_calendario,
            "parametros": {},
        },

        "elo": {
            "funcion": crear_features_elo,
            "parametros": {
                "initial_rating": config.INITIAL_RATING_FEATURES_ELO,
                "k_factor": config.K_FACTOR_FEATURES_ELO,
                "home_advantage": config.HOME_ADVANTAGE_FEATURES_ELO,
                "season_regression": (
                    config.SEASON_REGRESSION_FEATURES_ELO
                ),
            },
        },
    }

    # --------------------------------------------------------
    # 3. Ejecutar grupos habilitados
    # --------------------------------------------------------

    for nombre_grupo, definicion in grupos.items():

        configuracion_grupo = config.FEATURES_CONFIG.get(
            nombre_grupo
        )

        if configuracion_grupo is None:
            raise KeyError(
                f"No existe configuración para el grupo "
                f"'{nombre_grupo}' en FEATURES_CONFIG."
            )

        if not configuracion_grupo.get("enabled", False):
            print(f"Omitiendo grupo: {nombre_grupo}")
            continue

        print(f"Generando grupo: {nombre_grupo}")

        # Ejecutar la función correspondiente sobre el dataset
        # original. Así todos los grupos usan la misma entrada.
        df_grupo = definicion["funcion"](
            df,
            **definicion["parametros"]
        )

        # Validar que no se hayan perdido o agregado filas.
        if len(df_grupo) != len(df):
            raise ValueError(
                f"El grupo '{nombre_grupo}' modificó el número "
                "de filas del dataset."
            )

        # Seleccionar las variables solicitadas.
        variables = configuracion_grupo.get("variables")

        features_seleccionadas = seleccionar_variables_grupo(
            df_features=df_grupo,
            columnas_originales=columnas_originales,
            nombre_grupo=nombre_grupo,
            variables=variables
        )

        # Validar que no existan columnas duplicadas entre grupos.
        duplicadas = [
            col for col in features_seleccionadas.columns
            if col in resultado.columns
        ]

        if duplicadas:
            raise ValueError(
                f"El grupo '{nombre_grupo}' intenta incorporar "
                f"columnas que ya existen: {duplicadas}"
            )

        # Incorporar las variables al resultado.
        resultado = pd.concat(
            [
                resultado,
                features_seleccionadas.reset_index(drop=True)
            ],
            axis=1
        )

        print(
            f"  Variables incorporadas: "
            f"{len(features_seleccionadas.columns)}"
        )

    # --------------------------------------------------------
    # 4. Guardar dataset final
    # --------------------------------------------------------

    if guardar:

        if ruta_salida is None:
            ruta_salida = config.PROCESSED_FEATURES_DATASET_PATH

        ruta_salida = Path(ruta_salida)

        # Crear directorios si todavía no existen.
        ruta_salida.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        resultado.to_parquet(
            ruta_salida,
            index=False
        )

        print("\nFeature engineering finalizado.")
        print(f"Dataset guardado en: {ruta_salida}")
        print(f"Filas: {len(resultado):,}")
        print(
            f"Columnas originales: {len(columnas_originales)}"
        )
        print(
            f"Columnas finales: {len(resultado.columns)}"
        )
        print(
            f"Variables derivadas: "
            f"{len(resultado.columns) - len(columnas_originales)}"
        )

    return resultado


# ============================================================
# 12. EJECUCIÓN DESDE LÍNEA DE COMANDOS
# ============================================================

if __name__ == "__main__":

    import argparse

    # --------------------------------------------------------
    # 1. Configuración del parser
    # --------------------------------------------------------

    parser = argparse.ArgumentParser(
        description=(
            "Generación y selección de características "
            "para el dataset de LaLiga."
        )
    )

    sub = parser.add_subparsers(
        dest="comando",
        required=True
    )

    # --------------------------------------------------------
    # 2. Subcomando: generar
    # --------------------------------------------------------

    p_g = sub.add_parser(
        "generar",
        help="Genera el dataset final de características."
    )

    p_g.add_argument(
        "--entrada",
        default=None,
        help="Ruta del dataset histórico de entrada."
    )

    p_g.add_argument(
        "--salida",
        default=None,
        help="Ruta del dataset final de características."
    )

    p_g.add_argument(
        "--no-guardar",
        action="store_true",
        help="Devuelve el resultado sin guardarlo en disco."
    )

    # --------------------------------------------------------
    # 3. Subcomando: resumen
    # --------------------------------------------------------

    sub.add_parser(
        "resumen",
        help="Muestra la configuración de feature engineering."
    )

    # --------------------------------------------------------
    # 4. Subcomando: validar
    # --------------------------------------------------------

    p_v = sub.add_parser(
        "validar",
        help="Valida el dataset final generado."
    )

    p_v.add_argument(
        "--ruta",
        default=None,
        help="Ruta del dataset final que se desea validar."
    )

    # --------------------------------------------------------
    # 5. Procesar argumentos
    # --------------------------------------------------------

    args = parser.parse_args()

    # --------------------------------------------------------
    # 6. Ejecutar comando seleccionado
    # --------------------------------------------------------

    if args.comando == "generar":

        generar_dataset_features(
            ruta_entrada=args.entrada,
            ruta_salida=args.salida,
            guardar=not args.no_guardar
        )

    elif args.comando == "resumen":

        print("\nCONFIGURACIÓN DE FEATURE ENGINEERING")
        print("=" * 60)

        for grupo, parametros in config.FEATURES_CONFIG.items():

            estado = (
                "HABILITADO"
                if parametros["enabled"]
                else "DESHABILITADO"
            )

            variables = parametros["variables"]

            if variables is None:
                seleccion = "Todas las variables disponibles"
            elif len(variables) == 0:
                seleccion = "Ninguna variable"
            else:
                seleccion = f"{len(variables)} variables seleccionadas"

            print(f"\nGrupo: {grupo}")
            print(f"Estado: {estado}")
            print(f"Selección: {seleccion}")

            if isinstance(variables, list):
                for variable in variables:
                    print(f"  - {variable}")

        print("\n" + "=" * 60)

    elif args.comando == "validar":

        ruta = (
            Path(args.ruta)
            if args.ruta is not None
            else config.PROCESSED_FEATURES_DATASET_PATH
        )


        if not ruta.exists():
            raise FileNotFoundError(
                f"No existe el dataset final: {ruta}"
            )

        df = pd.read_parquet(ruta)

        columnas_originales = pd.read_parquet(
            config.DATASET_PATH
        ).columns.tolist()

        columnas_features = [
            col for col in df.columns
            if col not in columnas_originales
        ]

        print("\nVALIDACIÓN DEL DATASET FINAL")
        print("=" * 60)
        print(f"Ruta: {ruta}")
        print(f"Filas: {len(df):,}")
        print(f"Columnas: {len(df.columns):,}")
        print(f"Variables derivadas: {len(columnas_features):,}")

        print("\nVariables generadas:")
        for columna in columnas_features:
            print(f"  - {columna}")

        print("\nValidación finalizada.")

    print("\nProceso finalizado.")