

import pandas as pd
import numpy as np

try:
    from . import config
except ImportError:
    import config


# ============================================================
# 1. PREPARACIÓN DEL DATASET
# ============================================================

def preparar_dataset_features(df):
    """
    Valida y prepara el dataset para generar características.

    La fecha de corte de cada jornada corresponde al inicio
    del primer día en que se disputa algún partido de esa jornada.

    Esto permite excluir todos los partidos del mismo día,
    aunque sus horarios sean diferentes.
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

    # La fecha de corte es la medianoche del primer día
    # en que se disputa la jornada.
    resultado["_fecha_corte"] = (
        resultado["date"]
        .dt.normalize()
        .groupby([
            resultado["league"],
            resultado["season"],
            resultado["matchday"]
        ])
        .transform("min")
    )

    return resultado


# ============================================================
# 2. CONSTRUCCIÓN DEL HISTORIAL POR EQUIPO
# ============================================================

def construir_historial_equipos(df):
    """
    Transforma cada partido en dos registros:
    uno para el local y otro para el visitante.

    Conserva liga, temporada y jornada para poder determinar
    qué información estaba disponible al predecir cada partido.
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
    """
    Construye el historial de temporada por equipo.

    Mantiene el nombre de la función original para conservar
    compatibilidad con el resto del proyecto.
    """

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
    Obtiene exclusivamente los partidos disponibles antes
    de la jornada del encuentro objetivo.

    Reglas:
    - Solo partidos con resultado disponible.
    - Solo partidos anteriores a la fecha de corte.
    - Se excluyen todas las jornadas posteriores o iguales
      a la jornada objetivo de la temporada actual.
    - Se pueden conservar temporadas anteriores.
    - Los partidos aplazados posteriores al corte se excluyen.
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

    jornada_anterior = (
        historial["matchday"] < partido["matchday"]
    )

    if conservar_temporadas_anteriores:

        temporada_elegible = (
            historial["season"] <= partido["season"]
        )

        jornada_elegible = (
            ~misma_temporada | jornada_anterior
        )

    else:

        temporada_elegible = misma_temporada
        jornada_elegible = jornada_anterior

    mascara = (
        misma_liga &
        antes_del_corte &
        resultado_disponible &
        temporada_elegible &
        jornada_elegible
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
    Devuelve el historial elegible de un equipo.

    venue:
        None  -> todos sus partidos.
        home  -> solamente sus partidos como local.
        away  -> solamente sus partidos como visitante.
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
    Calcula promedios móviles sobre el historial elegible.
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
    Calcula acumulados y promedios de la temporada actual.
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
    Calcula EMA utilizando exclusivamente el historial elegible.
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
    Función central que genera las características de cada partido.

    Cada encuentro utiliza su propio historial elegible.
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
    Calcula ventanas móviles sobre un historial previamente
    filtrado y ordenado.

    Función auxiliar compatible con el enfoque anterior.
    Para generar características sin leakage, utiliza
    crear_features_rendimiento_reciente().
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
    Genera características de rendimiento reciente.

    Utiliza ventanas móviles de los partidos elegibles
    anteriores a la jornada objetivo.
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
    Calcula acumulados excluyendo el partido actual.

    Se conserva como función auxiliar para análisis de un
    historial ordenado. La función pública de generación
    utiliza el filtro por jornada.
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
    Genera acumulados de temporada para local y visitante.

    Los acumulados se reinician por temporada y excluyen
    todos los partidos de la jornada objetivo.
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
    Calcula EMA excluyendo el registro actual.

    Se conserva para trabajar con historiales previamente
    ordenados y filtrados.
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
    Genera características EMA para local y visitante.

    Cada EMA se calcula exclusivamente con los resultados
    elegibles anteriores a la jornada objetivo.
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



