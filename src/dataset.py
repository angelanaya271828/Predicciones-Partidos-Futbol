"""
Extracción y actualización de partidos de fútbol, organizada por liga.

Flujo general:

    1. Cada liga tiene su propia carpeta en data/raw/<slug>/ con su
       histórico, su staging incremental y sus backups.
    2. El consolidado multiliga (data/raw/consolidado/ligas_historico.parquet)
       se construye siempre a partir de los históricos por liga.

Uso por línea de comandos (ejecutar desde la raíz del proyecto):

    python -m src.dataset historico            # reconstruye todas las ligas + consolidado
    python -m src.dataset actualizar           # incremental completo, todas las ligas
    python -m src.dataset incremental          # solo descarga a staging
    python -m src.dataset validar              # valida el staging
    python -m src.dataset consolidar           # staging -> histórico de cada liga
    python -m src.dataset consolidado          # reconstruye el consolidado multiliga
    python -m src.dataset jornada              # recalcula jornadas en cada histórico

Todos los comandos aceptan --leagues (nombre oficial o slug) para limitar
la operación a algunas ligas, por ejemplo: --leagues premier_league
"""

import os
os.environ.setdefault("SOCCERDATA_LOGLEVEL", "CRITICAL")

import logging
import warnings

import numpy as np
import pandas as pd
import requests
import soccerdata as sd

# Apaga todos los logs (soccerdata, urllib3, tls_requests, etc.)
logging.disable(logging.CRITICAL)
warnings.filterwarnings("ignore")

import shutil
from datetime import date
from io import StringIO
from pathlib import Path

import src.config as config


# Códigos de ligas para Football-Data.co.uk
LEAGUE_CODES = {
    "ESP-La Liga": "SP1",
    "ENG-Premier League": "E0",
    "GER-Bundesliga": "D1",
    "ITA-Serie A": "I1",
    "FRA-Ligue 1": "F1"
}

# Llave que identifica un partido
KEYS = ["league", "season", "date_key", "home_team", "away_team"]

# Columnas que no deben venir vacías en partidos ya jugados
COLUMNAS_CRITICAS = ["FTHG", "FTAG"]

# Columnas que agrega detectar_bloques_jornada
COLUMNAS_BLOQUE = [
    "bloque_id",
    "fecha_inicio_bloque",
    "fecha_fin_bloque",
    "es_reprogramado",
    "jornada_oficial_inferida",
]


# ============================================================
# 0. UTILIDADES
# ============================================================

def _log(*args):
    """
    Imprime solo si config.VERBOSE_EXTRACTION está activo.

    Args:
        *args: valores a imprimir (igual que print).
    """
    if config.VERBOSE_EXTRACTION:
        print(*args)


def _a_timestamp(valor):
    """
    Convierte un valor de fecha a pd.Timestamp.

    Args:
        valor: str, date, datetime o None.

    Returns:
        pd.Timestamp, o None si el valor es None.
    """
    return None if valor is None else pd.Timestamp(valor)


def _a_path(valor):
    """
    Convierte una ruta a Path.

    Args:
        valor: str, Path o None.

    Returns:
        Path, o None si el valor es None.
    """
    return None if valor is None else Path(valor)


def resolver_liga(valor):
    """
    Normaliza el nombre de una liga.

    Acepta el nombre oficial ("ENG-Premier League") o el alias corto de
    config.LEAGUE_SLUGS ("premier_league"), útil en la línea de comandos.

    Args:
        valor: nombre oficial o alias de la liga.

    Returns:
        El nombre oficial de la liga (llave de config.LEAGUE_PATHS).

    Raises:
        ValueError: si la liga no está registrada en config.
    """
    if valor in config.LEAGUE_PATHS:
        return valor
    for nombre, slug in config.LEAGUE_SLUGS.items():
        if valor == slug:
            return nombre
    raise ValueError(
        f"Liga desconocida: '{valor}'. Disponibles: "
        f"{list(config.LEAGUE_PATHS)} o {list(config.LEAGUE_SLUGS.values())}"
    )


def ruta_historico_liga(league):
    """
    Ruta del parquet histórico de una liga, definida en config.LEAGUE_PATHS.

    Args:
        league: nombre oficial o alias de la liga.

    Returns:
        Path del histórico de la liga.
    """
    return config.LEAGUE_PATHS[resolver_liga(league)]["historico"]


def ruta_staging_liga(league):
    """
    Ruta del parquet temporal (staging) de la carga incremental de una liga,
    definida en config.LEAGUE_PATHS.

    Args:
        league: nombre oficial o alias de la liga.

    Returns:
        Path del staging de la liga.
    """
    return config.LEAGUE_PATHS[resolver_liga(league)]["staging"]


def _ligas_a_procesar(leagues):
    """
    Normaliza la lista de ligas a procesar.

    Args:
        leagues: lista de nombres oficiales o slugs, o None para usar
            config.LEAGUES.

    Returns:
        Lista de nombres oficiales de liga, sin repetidos y en el orden dado.

    Raises:
        ValueError: si alguna liga no está registrada en config.LEAGUE_SLUGS.
    """
    leagues = leagues if leagues is not None else config.LEAGUES
    if isinstance(leagues, str):
        leagues = [leagues]
    return list(dict.fromkeys(resolver_liga(l) for l in leagues))


def temporada_de_fecha(fecha):
    """
    Calcula la temporada (año de inicio) a la que pertenece una fecha.

    Una temporada empieza en julio. Ej.: 2026-10-31 -> 2026 ;
    2027-03-01 -> 2026.

    Args:
        fecha: str, date o Timestamp.

    Returns:
        int con el año de inicio de la temporada.
    """
    fecha = pd.Timestamp(fecha)
    return fecha.year if fecha.month >= 7 else fecha.year - 1


def _con_date_key(df):
    """
    Asegura que 'date' sea datetime y agrega 'date_key' (solo el día).

    Args:
        df: DataFrame con columna 'date'.

    Returns:
        Copia del DataFrame con 'date' en datetime y 'date_key' normalizada.
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["date_key"] = df["date"].dt.normalize()
    return df


def _guardar_parquet(df, ruta):
    """
    Guarda un DataFrame en parquet, ordenado y sin la columna auxiliar
    'date_key'. Crea la carpeta destino si no existe.

    Args:
        df: DataFrame a guardar.
        ruta: Path del archivo parquet.
    """
    ruta.parent.mkdir(parents=True, exist_ok=True)
    orden = [c for c in ("date", "league", "home_team", "away_team") if c in df.columns]
    (
        df.drop(columns=["date_key"], errors="ignore")
        .sort_values(orden)
        .reset_index(drop=True)
        .to_parquet(ruta, index=False)
    )


def _guardar_atomico(df, ruta):
    """
    Escritura segura: guarda en un archivo temporal y luego reemplaza el
    destino, para no dejar un parquet corrupto si el proceso se interrumpe.

    Args:
        df: DataFrame a guardar.
        ruta: Path del archivo parquet final.
    """
    tmp = ruta.with_suffix(".tmp.parquet")
    _guardar_parquet(df, tmp)
    tmp.replace(ruta)


def _respaldar(ruta):
    """
    Crea un respaldo diario del archivo en la subcarpeta 'backups' que está
    junto a él (ej. data/raw/la_liga/backups/). Si ya existe un respaldo de
    hoy, lo sobrescribe.

    Args:
        ruta: Path del parquet a respaldar.

    Returns:
        Path del archivo de respaldo creado.
    """
    backup_dir = ruta.parent / "backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    marca = date.today().strftime("%Y%m%d")
    destino = backup_dir / f"{ruta.stem}_{marca}{ruta.suffix}"
    shutil.copy2(ruta, destino)
    return destino


def _resumen_descarga(df_log):
    """
    Imprime un resumen corto de la descarga; detalla solo lo que falló o
    usó la fuente de respaldo (requests).

    Args:
        df_log: DataFrame de registros con columnas league, season, source,
            matches, status (y error cuando falló).
    """
    if df_log.empty:
        print("Resumen: no se intentó ninguna descarga.")
        return

    ok = df_log[df_log["status"] == "success"]
    fallidas = df_log[df_log["status"] == "failed"]

    print(f"\nResumen: {len(ok)}/{len(df_log)} temporadas descargadas, "
          f"{int(ok['matches'].sum())} partidos.")

    respaldo = ok[ok["source"] == "requests"]
    if not respaldo.empty:
        temporadas = ", ".join(f"{r.league} {r.season}" for r in respaldo.itertuples())
        print(f"  Se usó el respaldo (requests) en: {temporadas}")

    if not fallidas.empty:
        print("  Fallaron:")
        for r in fallidas.itertuples():
            print(f"   - {r.league} {r.season}: {r.error}")


# ============================================================
# 1. JORNADAS Y BLOQUES
# ============================================================

def _jornadas_primer_hueco(local, visita):
    """
    Asigna jornadas de forma voraz: cada partido, en orden cronológico, va a
    la jornada más baja en la que ninguno de sus dos equipos ha jugado aún.

    Es rápido pero se equivoca cuando dos equipos con partidos pendientes se
    enfrentan entre sí antes de recuperarlos. Se usa solo como respaldo de
    `_jornadas_optimas`.

    Args:
        local: lista de equipos locales, en orden cronológico.
        visita: lista de equipos visitantes, en el mismo orden.

    Returns:
        np.ndarray con la jornada (1, 2, ...) de cada partido.
    """
    ocupadas = {}   # equipo -> máscara de bits con las jornadas ya jugadas
    jornadas = []
    for h, a in zip(local, visita):
        ocupado = ocupadas.get(h, 0) | ocupadas.get(a, 0)
        jornada = (~ocupado & (ocupado + 1)).bit_length()   # primer bit libre
        bit = 1 << (jornada - 1)
        ocupadas[h] = ocupadas.get(h, 0) | bit
        ocupadas[a] = ocupadas.get(a, 0) | bit
        jornadas.append(jornada)
    return np.array(jornadas)


def _jornadas_optimas(local, visita, limite_seg=30):
    """
    Asigna la jornada de cada partido resolviendo TODA la temporada a la vez
    (programación lineal entera con scipy).

    Reglas del problema:
      - cada partido pertenece a exactamente una jornada;
      - cada equipo juega como máximo una vez por jornada;
      - la jornada de un partido debe parecerse a max(partidos jugados por el
        local, partidos jugados por el visitante), que es correcta salvo en
        partidos aplazados; el resto lo decide la estructura del calendario.

    Atajo: si esa estimación ya es un calendario válido (no hay aplazados ni
    adelantados) se devuelve sin resolver nada.

    Args:
        local: lista de equipos locales, en orden cronológico.
        visita: lista de equipos visitantes, en el mismo orden.
        limite_seg: tiempo máximo del solver, en segundos.

    Returns:
        np.ndarray con la jornada de cada partido, o None si scipy no está
        disponible o el solver no encontró solución.
    """
    try:
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import coo_matrix
    except ImportError:
        return None

    n_p = len(local)
    equipos = sorted(set(local) | set(visita))
    ix = {e: i for i, e in enumerate(equipos)}
    n_e = len(equipos)

    # Estimación inicial: partidos jugados por cada equipo hasta ese momento
    jugados = np.zeros(n_e, dtype=int)
    c = np.zeros(n_p, dtype=int)
    for m, (h, a) in enumerate(zip(local, visita)):
        jugados[ix[h]] += 1
        jugados[ix[a]] += 1
        c[m] = max(jugados[ix[h]], jugados[ix[a]])

    # Atajo: sin aplazados ni adelantados la estimación ya es válida
    vistos = set()
    valido = True
    for m, (h, a) in enumerate(zip(local, visita)):
        if (h, c[m]) in vistos or (a, c[m]) in vistos:
            valido = False
            break
        vistos.update([(h, c[m]), (a, c[m])])
    if valido:
        return c

    R = max(2 * (n_e - 1), int(c.max()))
    rondas = np.arange(1, R + 1)

    # Costo: distancia a la estimación + desempate cronológico (lo más
    # temprano prefiere jornadas bajas)
    pos = (1 - np.arange(n_p) / n_p)[:, None]
    costo = np.abs(rondas[None, :] - c[:, None]) + 1e-3 / R * rondas[None, :] * pos

    n_v = n_p * R
    # Cada partido en exactamente una jornada
    A1 = coo_matrix(
        (np.ones(n_v), (np.repeat(np.arange(n_p), R), np.arange(n_v))),
        shape=(n_p, n_v),
    )
    # Cada equipo, a lo sumo un partido por jornada
    filas, cols = [], []
    for m, (h, a) in enumerate(zip(local, visita)):
        for e in (ix[h], ix[a]):
            filas.extend(e * R + np.arange(R))
            cols.extend(m * R + np.arange(R))
    A2 = coo_matrix((np.ones(len(filas)), (filas, cols)), shape=(n_e * R, n_v))

    res = milp(
        c=costo.ravel(),
        constraints=[LinearConstraint(A1.tocsr(), 1, 1),
                     LinearConstraint(A2.tocsr(), 0, 1)],
        integrality=np.ones(n_v),
        bounds=Bounds(0, 1),
        options={"time_limit": limite_seg},
    )
    if res.x is None:
        return None
    return res.x.reshape(n_p, R).argmax(axis=1) + 1


def inferir_jornadas(df_season):
    """
    Infiere la jornada a la que pertenece cada partido de UNA liga y
    temporada, incluidos los partidos aplazados que se juegan semanas
    después (vuelven a su jornada original).

    Usa `_jornadas_optimas`; si no está disponible, `_jornadas_primer_hueco`
    (con un aviso).

    Args:
        df_season: DataFrame de una sola liga/temporada con 'date',
            'home_team' y 'away_team'.

    Returns:
        DataFrame ordenado por fecha con la columna 'jornada_oficial_inferida'
        (Int64, disponible para TODOS los partidos).
    """
    df = df_season.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["date", "home_team", "away_team"], kind="stable").reset_index(drop=True)

    local, visita = df["home_team"].tolist(), df["away_team"].tolist()
    jornadas = _jornadas_optimas(local, visita)
    if jornadas is None:
        print("  Aviso: no se pudo resolver la jornada de forma global (¿scipy?); "
              "se usa el método simple, menos fiable con partidos aplazados.")
        jornadas = _jornadas_primer_hueco(local, visita)

    df["jornada_oficial_inferida"] = pd.array(jornadas, dtype="Int64")
    return df


def detectar_bloques_jornada(df_season, dias_entre_pendientes=2):
    """
    Agrupa los partidos de UNA liga y temporada en bloques temporales.

    1. Infiere la jornada de cada partido (ver inferir_jornadas).
    2. Toma la fecha típica de inicio de cada jornada (percentil 25 de sus
       fechas, para que un adelantado aislado no la distorsione).
    3. Un partido es 'reprogramado' si se juega después de la fecha típica
       de inicio de la jornada siguiente (aplazados / partidos pendientes).
    4. Bloques: los partidos normales de cada jornada forman un bloque; los
       reprogramados de una misma jornada forman bloques aparte (separados si
       entre dos de ellos pasan más de `dias_entre_pendientes` días).

    Ejemplo (La Liga 2026-27): jornada 1 del 15 al 19/08 -> bloque 1;
    jornada 2 del 20 al 24/08 -> bloque 2; pendientes de la jornada 1 jugados
    del 25 al 27/08 -> bloque 3 (es_reprogramado=True, jornada 1).

    Columnas que agrega (COLUMNAS_BLOQUE): bloque_id (1..k en orden
    cronológico, único solo dentro de la liga/temporada), fecha_inicio_bloque,
    fecha_fin_bloque, es_reprogramado y jornada_oficial_inferida.

    Args:
        df_season: DataFrame de una sola liga/temporada con 'date',
            'home_team' y 'away_team'.
        dias_entre_pendientes: separación máxima, en días, para que dos
            partidos pendientes de la misma jornada compartan bloque.

    Returns:
        DataFrame ordenado por fecha con las columnas de bloque agregadas.
    """
    df = inferir_jornadas(df_season)
    dia = df["date"].dt.normalize()
    jornada = df["jornada_oficial_inferida"].astype(int)

    # Fecha típica de inicio de cada jornada y de la siguiente jornada existente
    inicio_tipico = dia.groupby(jornada).agg(lambda s: s.sort_values().iloc[len(s) // 4])
    inicio_siguiente = inicio_tipico.sort_index().shift(-1)

    df["es_reprogramado"] = (dia > jornada.map(inicio_siguiente)).fillna(False).astype(bool)

    # Los pendientes de una misma jornada se separan si hay un hueco grande
    df["_grupo"] = 0
    pend = df[df["es_reprogramado"]]
    if not pend.empty:
        grupo = (
            dia[pend.index].groupby(jornada[pend.index])
            .transform(lambda s: (s.diff().dt.days > dias_entre_pendientes).cumsum())
        )
        df.loc[pend.index, "_grupo"] = grupo

    clave = ["jornada_oficial_inferida", "es_reprogramado", "_grupo"]
    df["fecha_inicio_bloque"] = df.groupby(clave)["date"].transform("min")
    df["fecha_fin_bloque"] = df.groupby(clave)["date"].transform("max")
    df["bloque_id"] = df.groupby(["fecha_inicio_bloque"] + clave, sort=True).ngroup() + 1

    return df.drop(columns="_grupo")


def asignar_bloques(df):
    """
    Aplica detectar_bloques_jornada por liga/temporada y conserva el orden
    de df. 'bloque_id' solo es único DENTRO de cada liga/temporada.

    Args:
        df: DataFrame con 'league', 'season', 'date', 'home_team', 'away_team'.

    Returns:
        DataFrame con las columnas COLUMNAS_BLOQUE recalculadas.
    """
    df = df.drop(columns=COLUMNAS_BLOQUE, errors="ignore")

    partes = [
        detectar_bloques_jornada(g)
        for _, g in df.groupby(["league", "season"], sort=False)
    ]
    df = pd.concat(partes, ignore_index=True)

    df["jornada_oficial_inferida"] = df["jornada_oficial_inferida"].astype("Int64")
    return df


def asignar_jornada(df):
    """
    Agrega matchday_home_team, matchday_away_team y matchday (= máximo de
    ambos), y los bloques temporales (ver detectar_bloques_jornada).

    Cuenta, por liga/temporada/equipo, cuántos partidos lleva cada equipo
    ordenados por fecha. Debe aplicarse sobre la temporada COMPLETA y sin
    duplicados. Es idempotente: se puede recalcular sobre datos ya
    procesados, y funciona con una o varias ligas a la vez.

    Args:
        df: DataFrame de partidos con 'league', 'season', 'date',
            'home_team' y 'away_team'.

    Returns:
        DataFrame ordenado por liga/temporada/fecha con las columnas de
        jornada ubicadas justo después de 'season'.
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.drop(
        columns=["matchday_home_team", "matchday_away_team", "matchday"] + COLUMNAS_BLOQUE,
        errors="ignore",
    )

    df = (
        df.sort_values(["league", "season", "date", "home_team", "away_team"])
        .reset_index(drop=True)
    )

    local = df[["league", "season", "home_team"]].rename(columns={"home_team": "equipo"})
    local["lado"] = "local"
    visita = df[["league", "season", "away_team"]].rename(columns={"away_team": "equipo"})
    visita["lado"] = "visitante"

    largo = pd.concat([local, visita])            # el índice conserva el orden cronológico
    largo = largo.sort_index(kind="stable")
    largo["n"] = largo.groupby(["league", "season", "equipo"]).cumcount() + 1

    df["matchday_home_team"] = largo.loc[largo["lado"] == "local", "n"]
    df["matchday_away_team"] = largo.loc[largo["lado"] == "visitante", "n"]
    df["matchday"] = df[["matchday_home_team", "matchday_away_team"]].max(axis=1)

    for c in ("matchday_home_team", "matchday_away_team", "matchday"):
        df[c] = df[c].astype("Int64")

    df = asignar_bloques(df)

    # Reordenar: columnas de jornada justo después de 'season'
    cols_jornada = ["matchday_home_team", "matchday_away_team", "matchday"] + COLUMNAS_BLOQUE
    otras = [c for c in df.columns if c not in cols_jornada]
    pos = otras.index("season") + 1
    df = df[otras[:pos] + cols_jornada + otras[pos:]]

    return df


# ============================================================
# 2. DESCARGA DE UNA TEMPORADA
# ============================================================

def descargar_temporada(league, season):
    """
    Descarga una temporada de una liga utilizando soccerdata.
    Si falla, utiliza Football-Data.co.uk vía requests como alternativa.

    Args:
        league: nombre oficial de la liga (ej. "ENG-Premier League").
        season: año de inicio de la temporada (ej. 2024 = 2024-2025).

    Returns:
        df: DataFrame de partidos con jornada asignada.
        source: fuente utilizada ("soccerdata" o "requests").

    Raises:
        ValueError: si las fechas descargadas no corresponden a la temporada.
    """

    try:
        # Intento 1: soccerdata (preferido)
        mh = sd.MatchHistory(
            leagues=league,
            seasons=f"{season}-{season + 1}"     # "2021-2022", no 2021
        )

        df = mh.read_games().reset_index()

        source = "soccerdata"

    except Exception as e:

        print(f"  Error con soccerdata: {e}")
        print("  Intentando con requests...")

        # Intento 2: Football-Data.co.uk
        season_code = (
            f"{season % 100:02d}"
            f"{(season + 1) % 100:02d}"
        )

        url = (
            f"https://www.football-data.co.uk/"
            f"mmz4281/{season_code}/"
            f"{LEAGUE_CODES[league]}.csv"
        )

        response = requests.get(url, timeout=30)
        response.raise_for_status()

        df = pd.read_csv(
            StringIO(response.content.decode("latin1"))
        )

        df.columns = df.columns.str.strip()

        df = df.rename(columns={
            "Date": "date",
            "HomeTeam": "home_team",
            "AwayTeam": "away_team"
        })

        # Incorporar fecha y hora cuando estén disponibles
        if "Time" in df.columns:
            df["date"] = (
                df["date"].astype(str)
                + " "
                + df["Time"].fillna("00:00").astype(str)
            )
            df = df.drop(columns="Time")

        source = "requests"

    # Información de liga y temporada
    df["league"] = league
    df["season"] = season

    # Normalizar fechas
    df["date"] = pd.to_datetime(
        df["date"],
        dayfirst=True,
        errors="coerce"
    )

    # Validar información esencial
    df = df.dropna(subset=["date", "home_team", "away_team"])
    df = df.drop_duplicates(subset=["date", "home_team", "away_team"])

    # Validar que las fechas correspondan a la temporada pedida
    inicio = pd.Timestamp(season, 7, 1)
    fin = pd.Timestamp(season + 1, 7, 31)
    fuera = df[(df["date"] < inicio) | (df["date"] > fin)]
    if len(fuera) > 0:
        raise ValueError(
            f"{league} {season}: {len(fuera)} partidos fuera de "
            f"{inicio.date()} - {fin.date()}. Temporada mal descargada."
        )

    df = asignar_jornada(df)

    return df, source


def _descargar_ligas_temporadas(leagues, seasons, fecha_inicio, fecha_fin):
    """
    Descarga varias temporadas, filtra por fechas y deduplica.

    Se usa por liga (leagues con un solo elemento), de modo que los datos de
    cada liga nunca se mezclan en disco con los de otra.

    Args:
        leagues: lista de nombres oficiales de liga.
        seasons: lista de temporadas (año de inicio).
        fecha_inicio: Timestamp o None; descarta partidos anteriores.
        fecha_fin: Timestamp o None; descarta partidos posteriores (inclusive
            el día completo).

    Returns:
        df_nuevo: DataFrame con 'date_key' (vacío si no se descargó nada).
        df_log: DataFrame con el registro de cada descarga.
    """

    dataframes = []
    registros = []

    for league in leagues:
        for season in seasons:

            print(f"\n{league} | Temporada {season}")

            try:
                df_temp, source = descargar_temporada(league, season)

                if fecha_inicio is not None:
                    df_temp = df_temp[df_temp["date"] >= fecha_inicio]

                if fecha_fin is not None:
                    df_temp = df_temp[
                        df_temp["date"] < fecha_fin + pd.Timedelta(days=1)
                    ]

                dataframes.append(df_temp)

                registros.append({
                    "league": league, "season": season, "source": source,
                    "matches": len(df_temp), "status": "success"
                })

                print(f"  {len(df_temp)} partidos descargados con {source}.")

            except Exception as e:
                _log(f"  Error: {e}")
                registros.append({
                    "league": league, "season": season, "source": "failed",
                    "matches": 0, "status": "failed", "error": str(e)
                })

    df_log = pd.DataFrame(registros)

    if not dataframes:
        return pd.DataFrame(), df_log

    df_nuevo = _con_date_key(
        pd.concat(dataframes, ignore_index=True, sort=False)
    )

    # Eliminar duplicados dentro de la descarga (se queda el más completo)
    df_nuevo["_completitud"] = df_nuevo.notna().sum(axis=1)
    df_nuevo = (
        df_nuevo
        .sort_values("_completitud", ascending=False)
        .drop_duplicates(subset=KEYS, keep="first")
        .drop(columns="_completitud")
    )

    return df_nuevo, df_log


def _resolver_temporadas(modo, seasons, temporada_inicio, fecha_fin, df_existente):
    """
    Define la lista de temporadas a descargar.

    Args:
        modo: "historico" o "incremental".
        seasons: int, lista de int o None. Si se da, tiene prioridad.
        temporada_inicio: primera temporada del histórico (o None).
        fecha_fin: Timestamp de corte (o None).
        df_existente: histórico ya almacenado DE LA LIGA (vacío en modo
            histórico).

    Returns:
        Lista ordenada de temporadas (año de inicio).
    """

    if seasons is not None:
        return [seasons] if isinstance(seasons, int) else list(seasons)

    if modo == "historico":
        if temporada_inicio is not None:
            # Desde temporada_inicio hasta la temporada que contiene fecha_fin
            # (o la actual si no hay fecha_fin)
            fin = temporada_de_fecha(fecha_fin or date.today())
            return list(range(temporada_inicio, fin + 1))
        return list(config.SEASONS)

    # Incremental: temporada actual + última temporada almacenada
    temporadas = {temporada_de_fecha(date.today())}

    if not df_existente.empty:
        ultima_fecha = df_existente["date"].max()
        if pd.notna(ultima_fecha):
            temporadas.add(temporada_de_fecha(ultima_fecha))

    return sorted(temporadas)


# ============================================================
# 3. CONSTRUIR / ACTUALIZAR UNA LIGA
# ============================================================

def actualizar_liga(
    league,
    modo=None,
    seasons=None,
    temporada_inicio=None,
    fecha_inicio=None,
    fecha_fin=None,
):
    """
    Construye el histórico o genera la carga incremental de UNA liga.

    Los archivos se leen/escriben en data/raw/<slug>/ (ver config.py).

    modo="historico":
        Descarga desde `temporada_inicio` (o config.SEASONS) hasta
        `fecha_fin` (corte, ej. "2026-10-31") y REEMPLAZA el histórico de
        la liga (con respaldo previo si ya existía).

    modo="incremental":
        Descarga la temporada actual y la última almacenada, conserva solo
        los partidos que NO están en el histórico de la liga y los guarda en
        su staging. NO modifica el histórico: eso lo decide
        `consolidar_incremental` después de `validar_incremental`.

    Args:
        league: nombre oficial o slug de la liga.
        modo: "historico" o "incremental" (por defecto config.DATASET_MODE).
        seasons: temporada(s) específica(s) a descargar (año de inicio).
        temporada_inicio: primera temporada del histórico.
        fecha_inicio: no guardar partidos anteriores a esta fecha.
        fecha_fin: fecha de corte; no guardar partidos posteriores.

    Returns:
        df: histórico completo de la liga (modo histórico) o partidos
            nuevos (incremental).
        df_log: registro de descargas.

    Raises:
        ValueError: si `modo` no es válido.
        FileNotFoundError: en modo incremental si la liga no tiene histórico.
    """

    # --------------------------------------------------------
    # A. CONFIGURACIÓN
    # --------------------------------------------------------

    league = resolver_liga(league)

    modo = modo or config.DATASET_MODE
    if modo not in ("historico", "incremental"):
        raise ValueError("modo debe ser 'historico' o 'incremental'")

    fecha_inicio = _a_timestamp(
        fecha_inicio if fecha_inicio is not None else config.DATASET_START_DATE
    )
    fecha_fin = _a_timestamp(
        fecha_fin if fecha_fin is not None else config.DATASET_END_DATE
    )

    ruta = ruta_historico_liga(league)
    ruta_staging = ruta_staging_liga(league)

    # --------------------------------------------------------
    # B. DATASET EXISTENTE (solo incremental)
    # --------------------------------------------------------

    if modo == "incremental":
        if not ruta.exists():
            raise FileNotFoundError(
                f"No existe el histórico de {league} en {ruta}. "
                f"Ejecuta primero: python -m src.dataset historico --leagues {league!r}"
            )
        df_existente = _con_date_key(pd.read_parquet(ruta))
        print(f"Dataset existente de {league}: {len(df_existente)} partidos")
    else:
        df_existente = pd.DataFrame()

    # --------------------------------------------------------
    # C. TEMPORADAS
    # --------------------------------------------------------

    seasons = _resolver_temporadas(
        modo, seasons, temporada_inicio, fecha_fin, df_existente
    )

    print(f"\nModo: {modo}")
    print(f"Liga: {league}")
    print(f"Temporadas: {seasons}")
    if fecha_fin is not None:
        print(f"Fecha de corte: {fecha_fin.date()}")

    # --------------------------------------------------------
    # D. DESCARGA
    # --------------------------------------------------------

    df_nuevo, df_log = _descargar_ligas_temporadas(
        [league], seasons, fecha_inicio, fecha_fin
    )
    _resumen_descarga(df_log)

    # --------------------------------------------------------
    # E. HISTÓRICO: reemplaza el archivo de la liga
    # --------------------------------------------------------

    if modo == "historico":

        if df_nuevo.empty:
            print(f"\nNo hay información para guardar de {league}.")
            return df_nuevo, df_log

        if ruta.exists():
            respaldo = _respaldar(ruta)
            print(f"\nHistórico previo respaldado en: {respaldo}")

        _guardar_parquet(df_nuevo, ruta)

        print(f"Histórico guardado: {ruta}")
        print(f"Total de partidos almacenados: {len(df_nuevo)}")

        return df_nuevo.drop(columns="date_key"), df_log

    # --------------------------------------------------------
    # F. INCREMENTAL: solo partidos nuevos -> staging de la liga
    # --------------------------------------------------------

    if not df_nuevo.empty:
        idx_existente = pd.MultiIndex.from_frame(df_existente[KEYS])
        idx_nuevo = pd.MultiIndex.from_frame(df_nuevo[KEYS])
        df_nuevo = df_nuevo[~idx_nuevo.isin(idx_existente)]

    print(f"\nPartidos nuevos de {league}: {len(df_nuevo)}")

    if df_nuevo.empty:
        if ruta_staging.exists():
            ruta_staging.unlink()  # evita consolidar un staging viejo
        print("No hay partidos nuevos; no se generó staging.")
        return df_nuevo, df_log

    _guardar_parquet(df_nuevo, ruta_staging)
    print(f"Staging guardado: {ruta_staging}")
    print("Siguiente paso: validar_incremental() y luego consolidar_incremental().")

    return df_nuevo.drop(columns="date_key"), df_log


def actualizar_dataset(
    modo=None,
    leagues=None,
    seasons=None,
    temporada_inicio=None,
    fecha_inicio=None,
    fecha_fin=None,
):
    """
    Ejecuta `actualizar_liga` para cada liga, de forma independiente: cada
    una escribe solo en su propia carpeta.

    En modo "historico" NO reconstruye el consolidado multiliga; para eso
    usa `construir_consolidado` (o el comando `historico` de la CLI, que lo
    hace automáticamente).

    Args:
        modo: "historico" o "incremental" (por defecto config.DATASET_MODE).
        leagues: lista de ligas (nombre oficial o slug); None = config.LEAGUES.
        seasons: temporada(s) específica(s) a descargar.
        temporada_inicio: primera temporada del histórico.
        fecha_inicio: no guardar partidos anteriores a esta fecha.
        fecha_fin: fecha de corte.

    Returns:
        df: datos de todas las ligas procesadas, concatenados.
        df_log: registro de descargas de todas las ligas.
    """
    dfs, logs = [], []

    for league in _ligas_a_procesar(leagues):
        print(f"\n{'=' * 60}\n{league}\n{'=' * 60}")
        df, df_log = actualizar_liga(
            league,
            modo=modo,
            seasons=seasons,
            temporada_inicio=temporada_inicio,
            fecha_inicio=fecha_inicio,
            fecha_fin=fecha_fin,
        )
        dfs.append(df)
        logs.append(df_log)

    df_total = pd.concat(dfs, ignore_index=True, sort=False) if dfs else pd.DataFrame()
    df_log_total = pd.concat(logs, ignore_index=True, sort=False) if logs else pd.DataFrame()
    return df_total, df_log_total


# ============================================================
# 4. VALIDAR LA CARGA INCREMENTAL ANTES DE CONSOLIDAR
# ============================================================

def validar_incremental(league, tolerancia_partidos=2):
    """
    Compara, por temporada, cuántos partidos hay antes y cuántos habría
    después de consolidar el staging de UNA liga, y detecta incompletitud.

    Revisiones:
      - duplicados al unir histórico + staging
      - temporadas ya cerradas con menos/más de n*(n-1) partidos
      - temporada en curso con más partidos de los posibles
      - desbalance de partidos jugados entre equipos (> tolerancia_partidos)
      - nulos en columnas críticas (goles) del staging
      - partidos con fecha futura

    Args:
        league: nombre oficial o slug de la liga.
        tolerancia_partidos: diferencia máxima aceptada de partidos jugados
            entre equipos de una misma temporada.

    Returns:
        reporte: DataFrame con una fila por temporada.
        ok: True si todas las filas están en estado OK.

    Raises:
        FileNotFoundError: si no existe el staging de la liga.
    """

    league = resolver_liga(league)
    ruta = ruta_historico_liga(league)
    ruta_staging = ruta_staging_liga(league)

    if not ruta_staging.exists():
        raise FileNotFoundError(
            f"No hay staging de {league} en {ruta_staging}. "
            "Ejecuta primero el modo incremental."
        )

    hist = _con_date_key(pd.read_parquet(ruta))
    nuevo = _con_date_key(pd.read_parquet(ruta_staging))
    union = pd.concat([hist, nuevo], ignore_index=True, sort=False)

    temporada_actual = temporada_de_fecha(date.today())
    hoy = pd.Timestamp(date.today())

    criticas = [c for c in COLUMNAS_CRITICAS if c in nuevo.columns]

    filas = []

    for (liga, season), g_union in union.groupby(["league", "season"]):

        g_hist = hist[(hist["league"] == liga) & (hist["season"] == season)]
        g_new = nuevo[(nuevo["league"] == liga) & (nuevo["season"] == season)]

        antes, nuevos, despues = len(g_hist), len(g_new), len(g_union)

        equipos = pd.concat([g_union["home_team"], g_union["away_team"]])
        n_equipos = equipos.nunique()
        esperado = n_equipos * (n_equipos - 1)

        pj = equipos.value_counts()
        dif_pj = int(pj.max() - pj.min())

        duplicados = int(g_union.duplicated(subset=KEYS).sum())
        nulos = int(g_new[criticas].isna().sum().sum()) if criticas else 0
        futuros = int((g_new["date"] > hoy).sum())

        nulos_jornada = int(g_union["matchday"].isna().sum()) if "matchday" in g_union else len(g_union)
        max_jornada = int(g_union["matchday"].max()) if nulos_jornada < len(g_union) else 0

        # Consistencia de las jornadas inferidas (solo en temporadas con datos nuevos)
        max_inferida, incompletas = 0, 0
        if nuevos:
            inferida = inferir_jornadas(g_union.drop_duplicates(subset=KEYS))["jornada_oficial_inferida"]
            max_inferida = int(inferida.max())
            if season < temporada_actual:
                incompletas = int((inferida.value_counts() != n_equipos // 2).sum())

        problemas = []

        if duplicados:
            problemas.append(f"{duplicados} duplicados")
        if season < temporada_actual and despues != esperado:
            problemas.append(f"temporada cerrada con {despues}/{esperado}")
        if despues > esperado:
            problemas.append(f"excede el máximo posible ({esperado})")
        if dif_pj > tolerancia_partidos:
            problemas.append(f"desbalance de partidos por equipo ({dif_pj})")
        if nulos:
            problemas.append(f"{nulos} nulos en {criticas}")
        if futuros:
            problemas.append(f"{futuros} partidos con fecha futura")
        if nulos_jornada:
            problemas.append(f"{nulos_jornada} partidos sin jornada (¿histórico sin migrar?)")
        if max_jornada > 2 * (n_equipos - 1):
            problemas.append(f"jornada {max_jornada} excede {2 * (n_equipos - 1)}")
        if max_inferida > 2 * (n_equipos - 1):
            problemas.append(f"jornada inferida {max_inferida} excede {2 * (n_equipos - 1)}")
        if incompletas:
            problemas.append(f"{incompletas} jornadas inferidas sin {n_equipos // 2} partidos")

        filas.append({
            "league": liga,
            "season": season,
            "antes": antes,
            "nuevos": nuevos,
            "despues": despues,
            "maximo_temporada": esperado,
            "dif_partidos_equipos": dif_pj,
            "estado": "REVISAR" if problemas else "OK",
            "observaciones": "; ".join(problemas),
            "matchday_max": max_jornada,
        })

    reporte = pd.DataFrame(filas)
    ok = bool((reporte["estado"] == "OK").all())

    print(f"\n===== VALIDACIÓN INCREMENTAL: {league} =====")
    print(reporte.to_string(index=False))
    print(f"\nTotal antes: {reporte['antes'].sum()} | "
          f"nuevos: {reporte['nuevos'].sum()} | "
          f"después: {reporte['despues'].sum()}")
    print("Resultado:", "OK para consolidar" if ok else "REVISAR antes de consolidar")

    return reporte, ok


# ============================================================
# 5. CONSOLIDAR STAGING EN EL HISTÓRICO DE LA LIGA
# ============================================================

def consolidar_incremental(league, forzar=False, tolerancia_partidos=2):
    """
    Valida y, si todo está bien (o forzar=True), agrega el staging al
    histórico de UNA liga. Antes de escribir respalda el histórico y al
    terminar elimina el staging.

    No actualiza el consolidado multiliga: llama después a
    `construir_consolidado`.

    Args:
        league: nombre oficial o slug de la liga.
        forzar: si es True, consolida aunque la validación reporte problemas.
        tolerancia_partidos: ver `validar_incremental`.

    Returns:
        True si consolidó, False si no (validación fallida sin forzar).
    """

    league = resolver_liga(league)
    ruta = ruta_historico_liga(league)
    ruta_staging = ruta_staging_liga(league)

    reporte, ok = validar_incremental(league, tolerancia_partidos)

    if not ok and not forzar:
        print(f"\nNo se consolidó {league}. Revisa el reporte o usa --forzar.")
        return False

    respaldo = _respaldar(ruta)
    print(f"\nRespaldo del histórico de {league}: {respaldo}")

    hist = _con_date_key(pd.read_parquet(ruta))
    nuevo = _con_date_key(pd.read_parquet(ruta_staging))

    final = pd.concat([hist, nuevo], ignore_index=True, sort=False)
    final = final.drop_duplicates(subset=KEYS, keep="first")

    # Recalcular jornadas solo en las temporadas que recibieron partidos nuevos
    # (el resto ya las tiene; para recalcularlas todas usa el comando `jornada`)
    afectadas = list(set(zip(nuevo["league"], nuevo["season"])))
    es_afectada = pd.MultiIndex.from_frame(final[["league", "season"]]).isin(afectadas)
    final = pd.concat(
        [asignar_jornada(final[es_afectada]), final[~es_afectada]],
        ignore_index=True, sort=False,
    )

    _guardar_atomico(final, ruta)

    ruta_staging.unlink()

    print(f"Histórico de {league} actualizado: {len(hist)} -> {len(final)} partidos")
    return True


def agregar_jornada_a_historico(league):
    """
    Recalcula las columnas de jornada y bloques sobre el histórico ya
    guardado de UNA liga (con respaldo previo).

    Args:
        league: nombre oficial o slug de la liga.

    Returns:
        DataFrame del histórico con la jornada recalculada.

    Raises:
        FileNotFoundError: si la liga no tiene histórico.
    """
    league = resolver_liga(league)
    ruta = ruta_historico_liga(league)
    if not ruta.exists():
        raise FileNotFoundError(f"No existe el histórico de {league} en {ruta}.")

    respaldo = _respaldar(ruta)
    print(f"Respaldo: {respaldo}")

    df = asignar_jornada(pd.read_parquet(ruta))
    _guardar_atomico(_con_date_key(df), ruta)

    print(f"Jornada agregada a {len(df)} partidos de {league}.")
    return df


# ============================================================
# 6. CONSOLIDADO MULTILIGA
# ============================================================

def construir_consolidado(leagues=None, ruta=None):
    """
    Construye el dataset consolidado uniendo los históricos de cada liga.

    Siempre lee los históricos por liga (data/raw/<slug>/) y reemplaza el
    consolidado completo (con respaldo previo en consolidado/backups), así
    nunca queda desactualizado respecto a las ligas. Es el archivo que
    consumen features y modelado (config.DATASET_PATH).

    Args:
        leagues: ligas a incluir (nombre oficial o slug); None = todas las
            de config.LEAGUES. Se recomienda no limitarlo para que el
            consolidado contenga todas las ligas.
        ruta: Path de salida; por defecto config.DATASET_PATH.

    Returns:
        DataFrame consolidado (sin 'date_key').

    Raises:
        FileNotFoundError: si alguna liga no tiene histórico (evita generar
            un consolidado incompleto sin avisar).
        ValueError: si se detectan partidos duplicados al unir las ligas.
    """
    ligas = _ligas_a_procesar(leagues)
    ruta = _a_path(ruta) or config.DATASET_PATH

    faltantes = [l for l in ligas if not ruta_historico_liga(l).exists()]
    if faltantes:
        raise FileNotFoundError(
            f"Faltan históricos para: {faltantes}. Ejecuta primero "
            "`python -m src.dataset historico` para esas ligas."
        )

    partes = [
        _con_date_key(pd.read_parquet(ruta_historico_liga(l)))
        for l in ligas
    ]
    df = pd.concat(partes, ignore_index=True, sort=False)

    duplicados = int(df.duplicated(subset=KEYS).sum())
    if duplicados:
        raise ValueError(
            f"El consolidado tendría {duplicados} partidos duplicados; "
            "revisa los históricos por liga."
        )

    if ruta.exists():
        respaldo = _respaldar(ruta)
        print(f"Consolidado previo respaldado en: {respaldo}")

    _guardar_atomico(df, ruta)

    print(f"\n===== CONSOLIDADO: {ruta} =====")
    resumen = (
        df.groupby("league")
        .agg(
            partidos=("date", "size"),
            temporada_min=("season", "min"),
            temporada_max=("season", "max"),
            ultima_fecha=("date", "max"),
        )
        .reset_index()
    )
    print(resumen.to_string(index=False))
    print(f"Total de partidos: {len(df)}")

    return df.drop(columns="date_key")


def actualizar_todo(leagues=None, forzar=False, tolerancia_partidos=2):
    """
    Pipeline incremental completo: para cada liga descarga lo nuevo,
    valida y consolida en su histórico; al final reconstruye el consolidado
    multiliga.

    Si alguna liga no pasa la validación (y no se usa `forzar`), NO se
    reconstruye el consolidado para no mezclar ligas con distinto nivel de
    actualización; las ligas que sí pasaron quedan actualizadas en su
    carpeta.

    Args:
        leagues: ligas a actualizar; None = todas las de config.LEAGUES.
        forzar: consolidar aunque la validación reporte problemas.
        tolerancia_partidos: ver `validar_incremental`.

    Returns:
        True si todas las ligas quedaron actualizadas y se reconstruyó el
        consolidado; False en caso contrario.
    """
    pendientes = []

    for league in _ligas_a_procesar(leagues):
        print(f"\n{'=' * 60}\n{league}\n{'=' * 60}")
        actualizar_liga(league, modo="incremental")

        if ruta_staging_liga(league).exists():
            if not consolidar_incremental(league, forzar, tolerancia_partidos):
                pendientes.append(league)

    if pendientes:
        print(
            f"\nNo se reconstruyó el consolidado: {pendientes} no pasaron la "
            "validación. Revisa el reporte y usa --forzar si procede."
        )
        return False

    construir_consolidado()
    return True


# ============================================================
# 7. EJECUCIÓN DESDE LÍNEA DE COMANDOS
# ============================================================

if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser(
        description="Extracción y actualización de partidos de fútbol por liga."
    )

    # Argumentos comunes a todos los subcomandos
    comun = argparse.ArgumentParser(add_help=False)
    comun.add_argument("--verbose", action="store_true",
                       help="Muestra el detalle de la descarga")
    comun.add_argument("--leagues", nargs="+", default=None, type=resolver_liga,
                       help="Ligas a procesar (nombre oficial o slug). Por defecto, todas.")

    sub = parser.add_subparsers(dest="comando", required=True)

    p_h = sub.add_parser("historico", parents=[comun],
                         help="Reconstruye el histórico de cada liga y luego el consolidado")
    p_h.add_argument("--temporada-inicio", type=int, default=None)
    p_h.add_argument("--fecha-inicio", default=None)
    p_h.add_argument("--fecha-fin", default=None)
    p_h.add_argument("--sin-consolidado", action="store_true",
                     help="No reconstruir el consolidado multiliga al terminar")

    p_i = sub.add_parser("incremental", parents=[comun],
                         help="Descarga lo nuevo al staging de cada liga")
    p_i.add_argument("--seasons", nargs="+", type=int, default=None)

    p_v = sub.add_parser("validar", parents=[comun],
                         help="Compara histórico vs. histórico+staging por liga")

    p_c = sub.add_parser("consolidar", parents=[comun],
                         help="Valida y consolida el staging en el histórico de cada liga")
    p_c.add_argument("--forzar", action="store_true")

    p_j = sub.add_parser("jornada", parents=[comun],
                         help="Recalcula la jornada en el histórico de cada liga")

    p_k = sub.add_parser("consolidado", parents=[comun],
                         help="Reconstruye el consolidado multiliga desde los históricos")

    p_a = sub.add_parser("actualizar", parents=[comun],
                         help="Pipeline incremental completo + consolidado")
    p_a.add_argument("--forzar", action="store_true")

    args = parser.parse_args()

    config.VERBOSE_EXTRACTION = getattr(args, "verbose", False)

    if args.verbose:
        logging.disable(logging.NOTSET)

    if args.comando == "historico":
        actualizar_dataset(
            modo="historico",
            leagues=args.leagues,
            temporada_inicio=args.temporada_inicio,
            fecha_inicio=args.fecha_inicio,
            fecha_fin=args.fecha_fin,
        )
        if not args.sin_consolidado:
            construir_consolidado()

    elif args.comando == "incremental":
        actualizar_dataset(
            modo="incremental",
            leagues=args.leagues,
            seasons=args.seasons,
        )

    elif args.comando == "validar":
        for liga in _ligas_a_procesar(args.leagues):
            if ruta_staging_liga(liga).exists():
                validar_incremental(liga)
            else:
                print(f"{liga}: sin staging, nada que validar.")

    elif args.comando == "consolidar":
        for liga in _ligas_a_procesar(args.leagues):
            if ruta_staging_liga(liga).exists():
                consolidar_incremental(liga, forzar=args.forzar)
            else:
                print(f"{liga}: sin staging, nada que consolidar.")
        print("\nRecuerda ejecutar `consolidado` para actualizar el archivo multiliga.")

    elif args.comando == "jornada":
        for liga in _ligas_a_procesar(args.leagues):
            agregar_jornada_a_historico(liga)

    elif args.comando == "consolidado":
        construir_consolidado(args.leagues)

    elif args.comando == "actualizar":
        actualizar_todo(args.leagues, forzar=args.forzar)

    print("\nProceso finalizado.")