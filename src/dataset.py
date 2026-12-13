
import os
os.environ.setdefault("SOCCERDATA_LOGLEVEL", "CRITICAL") 

import logging
import warnings

import pandas as pd
import requests
import soccerdata as sd

# Apaga todos los logs (soccerdata, urllib3, tls_requests, etc.)
logging.disable(logging.CRITICAL)
warnings.filterwarnings("ignore")

import shutil
from datetime import date, datetime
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


# ============================================================
# 0. UTILIDADES
# ============================================================

def _log(*args):
    """Imprime solo si config.VERBOSE_EXTRACTION está activo."""
    if config.VERBOSE_EXTRACTION:
        print(*args)


def _a_timestamp(valor):
    """Convierte str/date/None a pd.Timestamp (o None)."""
    return None if valor is None else pd.Timestamp(valor)


def _a_path(valor):
    """Convierte str/None a Path (o None)."""
    return None if valor is None else Path(valor)


def temporada_de_fecha(fecha):
    """Temporada (año de inicio) a la que pertenece una fecha.
    Ej.: 2026-10-31 -> 2026 ; 2027-03-01 -> 2026."""
    fecha = pd.Timestamp(fecha)
    return fecha.year if fecha.month >= 7 else fecha.year - 1


def _con_date_key(df):
    """Asegura 'date' como datetime y agrega 'date_key' (solo día)."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["date_key"] = df["date"].dt.normalize()
    return df


def _guardar_parquet(df, ruta):
    ruta.parent.mkdir(parents=True, exist_ok=True)
    (
        df.drop(columns=["date_key"], errors="ignore")
        .sort_values("date")
        .reset_index(drop=True)
        .to_parquet(ruta, index=False)
    )


def _respaldar(ruta):
    """Respaldo diario en BACKUP_DIR. Si ya hay uno de hoy, lo sobrescribe."""
    config.BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    marca = date.today().strftime("%Y%m%d")
    destino = config.BACKUP_DIR / f"{ruta.stem}_{marca}{ruta.suffix}"
    shutil.copy2(ruta, destino)
    return destino


def _resumen_descarga(df_log):
    """Resumen corto; detalla solo lo que falló o usó el respaldo."""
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


def asignar_jornada(df):
    """
    Agrega matchday_home_team, matchday_away_team y matchday (= max de ambos).

    Cuenta, por liga/temporada/equipo, cuántos partidos lleva cada equipo
    ordenados por fecha. Debe aplicarse sobre la temporada COMPLETA y sin
    duplicados. Es idempotente: se puede recalcular sobre datos ya procesados.
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.drop(columns=["matchday_home_team", "matchday_away_team", "matchday"], errors="ignore")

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

    # Reordenar: columnas de jornada justo después de 'season'
    cols_jornada = ["matchday_home_team", "matchday_away_team", "matchday"]
    otras = [c for c in df.columns if c not in cols_jornada]
    pos = otras.index("season") + 1
    df = df[otras[:pos] + cols_jornada + otras[pos:]]
    
    return df


# ============================================================
# 1. DESCARGA DE UNA TEMPORADA
# ============================================================

def descargar_temporada(league, season):
    """
    Descarga una temporada utilizando soccerdata.
    Si falla, utiliza requests como alternativa.

    Retorna:
        df: DataFrame de partidos.
        source: Fuente utilizada.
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


# ============================================================
# 2. DESCARGA DE VARIAS LIGAS / TEMPORADAS (auxiliar)
# ============================================================

def _descargar_ligas_temporadas(leagues, seasons, fecha_inicio, fecha_fin):
    """Descarga, filtra por fechas y deduplica. Devuelve (df_nuevo, df_log)."""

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
    """Define la lista de temporadas a descargar."""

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
# 3. CONSTRUIR / ACTUALIZAR DATASET
# ============================================================

def actualizar_dataset(
    modo=None,
    leagues=None,
    seasons=None,
    temporada_inicio=None,
    fecha_inicio=None,
    fecha_fin=None,
    ruta=None,
    ruta_staging=None
):
    """
    Construye el histórico o genera una carga incremental provisional.

    modo="historico":
        Descarga desde `temporada_inicio` (o config.SEASONS) hasta
        `fecha_fin` (corte, ej. "2026-10-31") y REEMPLAZA el histórico
        (con respaldo previo si ya existía).

    modo="incremental":
        Descarga la temporada actual y la última almacenada, conserva solo
        los partidos que NO están en el histórico y los guarda en
        `ruta_staging`. NO modifica el histórico: eso lo decide
        `consolidar_incremental` después de `validar_incremental`.

    Retorna:
        df: histórico completo (modo histórico) o partidos nuevos (incremental).
        df_log: registro de descargas.
    """

    # --------------------------------------------------------
    # A. CONFIGURACIÓN
    # --------------------------------------------------------

    modo = modo or config.DATASET_MODE
    if modo not in ("historico", "incremental"):
        raise ValueError("modo debe ser 'historico' o 'incremental'")

    leagues = leagues if leagues is not None else config.LEAGUES

    fecha_inicio = _a_timestamp(
        fecha_inicio if fecha_inicio is not None else config.DATASET_START_DATE
    )
    fecha_fin = _a_timestamp(
        fecha_fin if fecha_fin is not None else config.DATASET_END_DATE
    )

    ruta = _a_path(ruta) or config.DATASET_PATH
    ruta_staging = _a_path(ruta_staging) or config.DATASET_STAGING_PATH

    # --------------------------------------------------------
    # B. DATASET EXISTENTE (solo incremental)
    # --------------------------------------------------------

    if modo == "incremental":
        if not ruta.exists():
            raise FileNotFoundError(
                f"No existe el histórico en {ruta}. "
                "Ejecuta primero modo='historico'."
            )
        df_existente = _con_date_key(pd.read_parquet(ruta))
        print(f"Dataset existente: {len(df_existente)} partidos")
    else:
        df_existente = pd.DataFrame()

    # --------------------------------------------------------
    # C. TEMPORADAS
    # --------------------------------------------------------

    seasons = _resolver_temporadas(
        modo, seasons, temporada_inicio, fecha_fin, df_existente
    )

    print(f"\nModo: {modo}")
    print(f"Ligas: {leagues}")
    print(f"Temporadas: {seasons}")
    if fecha_fin is not None:
        print(f"Fecha de corte: {fecha_fin.date()}")

    # --------------------------------------------------------
    # D. DESCARGA
    # --------------------------------------------------------

    df_nuevo, df_log = _descargar_ligas_temporadas(
        leagues, seasons, fecha_inicio, fecha_fin
    )
    _resumen_descarga(df_log)

    # --------------------------------------------------------
    # E. HISTÓRICO: reemplaza el archivo
    # --------------------------------------------------------

    if modo == "historico":

        if df_nuevo.empty:
            print("\nNo hay información para guardar.")
            return df_nuevo, df_log

        if ruta.exists():
            respaldo = _respaldar(ruta)
            print(f"\nHistórico previo respaldado en: {respaldo}")

        _guardar_parquet(df_nuevo, ruta)

        print(f"Histórico guardado: {ruta}")
        print(f"Total de partidos almacenados: {len(df_nuevo)}")

        return df_nuevo.drop(columns="date_key"), df_log

    # --------------------------------------------------------
    # F. INCREMENTAL: solo partidos nuevos -> staging
    # --------------------------------------------------------

    if not df_nuevo.empty:
        idx_existente = pd.MultiIndex.from_frame(df_existente[KEYS])
        idx_nuevo = pd.MultiIndex.from_frame(df_nuevo[KEYS])
        df_nuevo = df_nuevo[~idx_nuevo.isin(idx_existente)]

    print(f"\nPartidos nuevos: {len(df_nuevo)}")

    if df_nuevo.empty:
        if ruta_staging.exists():
            ruta_staging.unlink()  # evita consolidar un staging viejo
        print("No hay partidos nuevos; no se generó staging.")
        return df_nuevo, df_log

    _guardar_parquet(df_nuevo, ruta_staging)
    print(f"Staging guardado: {ruta_staging}")
    print("Siguiente paso: validar_incremental() y luego consolidar_incremental().")

    return df_nuevo.drop(columns="date_key"), df_log


# ============================================================
# 4. VALIDAR LA CARGA INCREMENTAL ANTES DE CONSOLIDAR
# ============================================================

def validar_incremental(ruta=None, ruta_staging=None, tolerancia_partidos=2):
    """
    Compara, por liga y temporada, cuántos partidos hay antes y cuántos
    habría después de consolidar el staging, y detecta incompletitud.

    Revisiones:
      - duplicados al unir histórico + staging
      - temporadas ya cerradas con menos/más de n*(n-1) partidos
      - temporada en curso con más partidos de los posibles
      - desbalance de partidos jugados entre equipos (> tolerancia_partidos)
      - nulos en columnas críticas (goles) del staging
      - partidos con fecha futura

    Retorna:
        reporte: DataFrame con una fila por liga/temporada.
        ok: True si todas las filas están en estado OK.
    """

    ruta = _a_path(ruta) or config.DATASET_PATH
    ruta_staging = _a_path(ruta_staging) or config.DATASET_STAGING_PATH

    if not ruta_staging.exists():
        raise FileNotFoundError(
            f"No hay staging en {ruta_staging}. Ejecuta modo='incremental'."
        )

    hist = _con_date_key(pd.read_parquet(ruta))
    nuevo = _con_date_key(pd.read_parquet(ruta_staging))
    union = pd.concat([hist, nuevo], ignore_index=True, sort=False)

    temporada_actual = temporada_de_fecha(date.today())
    hoy = pd.Timestamp(date.today())

    criticas = [c for c in COLUMNAS_CRITICAS if c in nuevo.columns]

    filas = []

    for (league, season), g_union in union.groupby(["league", "season"]):

        g_hist = hist[(hist["league"] == league) & (hist["season"] == season)]
        g_new = nuevo[(nuevo["league"] == league) & (nuevo["season"] == season)]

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

        filas.append({
            "league": league,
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

    print("\n===== VALIDACIÓN INCREMENTAL =====")
    print(reporte.to_string(index=False))
    print(f"\nTotal antes: {reporte['antes'].sum()} | "
          f"nuevos: {reporte['nuevos'].sum()} | "
          f"después: {reporte['despues'].sum()}")
    print("Resultado:", "OK para consolidar" if ok else "REVISAR antes de consolidar")

    return reporte, ok


# ============================================================
# 5. CONSOLIDAR STAGING EN EL HISTÓRICO
# ============================================================

def consolidar_incremental(ruta=None, ruta_staging=None, forzar=False,
                           tolerancia_partidos=2):
    """
    Valida y, si todo está bien (o forzar=True), agrega el staging al
    histórico. Antes de escribir respalda el histórico y al terminar
    elimina el staging.

    Retorna True si consolidó, False si no.
    """

    ruta = _a_path(ruta) or config.DATASET_PATH
    ruta_staging = _a_path(ruta_staging) or config.DATASET_STAGING_PATH

    reporte, ok = validar_incremental(ruta, ruta_staging, tolerancia_partidos)

    if not ok and not forzar:
        print("\nNo se consolidó. Revisa el reporte o usa forzar=True.")
        return False

    respaldo = _respaldar(ruta)
    print(f"\nRespaldo del histórico: {respaldo}")

    hist = _con_date_key(pd.read_parquet(ruta))
    nuevo = _con_date_key(pd.read_parquet(ruta_staging))

    final = pd.concat([hist, nuevo], ignore_index=True, sort=False)
    final = final.drop_duplicates(subset=KEYS, keep="first")
    final = asignar_jornada(final)

    # Escritura segura: archivo temporal y reemplazo
    tmp = ruta.with_suffix(".tmp.parquet")
    _guardar_parquet(final, tmp)
    tmp.replace(ruta)

    ruta_staging.unlink()

    print(f"Histórico actualizado: {len(hist)} -> {len(final)} partidos")
    return True

def agregar_jornada_a_historico(ruta=None):
    """Calcula jornada sobre un histórico ya guardado (con respaldo previo)."""
    ruta = _a_path(ruta) or config.DATASET_PATH
    if not ruta.exists():
        raise FileNotFoundError(f"No existe el histórico en {ruta}.")

    respaldo = _respaldar(ruta)
    print(f"Respaldo: {respaldo}")

    df = asignar_jornada(pd.read_parquet(ruta))
    tmp = ruta.with_suffix(".tmp.parquet")
    _guardar_parquet(_con_date_key(df), tmp)
    tmp.replace(ruta)

    print(f"Jornada agregada a {len(df)} partidos.")
    return df

# ============================================================
# 6. EJECUCIÓN DESDE LÍNEA DE COMANDOS
# ============================================================

if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser(
        description="Extracción y actualización de partidos de fútbol."
    )

    # Argumentos comunes a todos los subcomandos
    comun = argparse.ArgumentParser(add_help=False)
    comun.add_argument("--verbose", action="store_true",
                       help="Muestra el detalle de la descarga")

    sub = parser.add_subparsers(dest="comando", required=True)

    p_h = sub.add_parser("historico", parents = [comun], help="Construye el histórico desde cero")
    p_h.add_argument("--leagues", nargs="+", default=None)
    p_h.add_argument("--temporada-inicio", type=int, default=None)
    p_h.add_argument("--fecha-inicio", default=None)
    p_h.add_argument("--fecha-fin", default=None)
    p_h.add_argument("--ruta", default=None)

    p_i = sub.add_parser("incremental", parents = [comun], help="Descarga lo nuevo a staging")
    p_i.add_argument("--leagues", nargs="+", default=None)
    p_i.add_argument("--seasons", nargs="+", type=int, default=None)
    p_i.add_argument("--ruta", default=None)
    p_i.add_argument("--ruta-staging", default=None)

    p_v = sub.add_parser("validar", parents = [comun], help="Compara histórico vs. histórico+staging")
    p_v.add_argument("--ruta", default=None)
    p_v.add_argument("--ruta-staging", default=None)

    p_c = sub.add_parser("consolidar", parents = [comun], help="Valida y consolida el staging")
    p_c.add_argument("--ruta", default=None)
    p_c.add_argument("--ruta-staging", default=None)
    p_c.add_argument("--forzar", action="store_true")

    p_j = sub.add_parser("jornada", parents=[comun], help="Agrega la jornada a un histórico existente")
    p_j.add_argument("--ruta", default=None)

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
            ruta=args.ruta,
        )

    elif args.comando == "incremental":
        actualizar_dataset(
            modo="incremental",
            leagues=args.leagues,
            seasons=args.seasons,
            ruta=args.ruta,
            ruta_staging=args.ruta_staging,
        )

    elif args.comando == "validar":
        validar_incremental(args.ruta, args.ruta_staging)

    elif args.comando == "consolidar":
        consolidar_incremental(args.ruta, args.ruta_staging, forzar=args.forzar)

    elif args.comando == "jornada":
        agregar_jornada_a_historico(args.ruta)

    print("\nProceso finalizado.")
