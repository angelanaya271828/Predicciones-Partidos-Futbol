"""Calcula las features del histórico y de la próxima jornada (sin token).

Sustituye a `python -m src.features generar`:

    python -m src.proxima_jornada

Fuentes por liga, en orden:
    1. data/external/fixtures.csv  (manual, solo si tiene partidos futuros)
    2. openfootball                (calendario de la temporada completa)
    3. football-data.co.uk         (solo los partidos más próximos)

El histórico crudo NO se modifica. Los partidos futuros se guardan aparte.
"""

import json
from io import StringIO

import numpy as np
import pandas as pd
import requests

from src import config
from src.dataset import LEAGUE_CODES, temporada_de_fecha
from src.features import generar_dataset_features

# Mismo proveedor que el histórico, así que los nombres de equipos coinciden
URL_FIXTURES = "https://www.football-data.co.uk/fixtures.csv"
RUTA_PROXIMA = config.PROCESSED_DATA_DIR / "proxima_jornada_features.parquet"


URL_CALENDARIO = "https://raw.githubusercontent.com/openfootball/football.json/master"
CODIGOS_CALENDARIO = {"ESP-La Liga": "es.1", "ENG-Premier League": "en.1"}
RUTA_MANUAL = config.EXTERNAL_DATA_DIR / "fixtures.csv"
PARTIDOS_POR_JORNADA = 10

# Nombre en openfootball -> nombre en el histórico (football-data.co.uk)
ALIAS = {
    "Athletic Club": "Ath Bilbao", "CA Osasuna": "Osasuna",
    "Club Atlético de Madrid": "Ath Madrid", "Deportivo Alavés": "Alaves",
    "Elche CF": "Elche", "FC Barcelona": "Barcelona", "Getafe CF": "Getafe",
    "Levante UD": "Levante", "Málaga CF": "Malaga", "RC Celta de Vigo": "Celta",
    "RC Deportivo La Coruña": "La Coruna", "RCD Espanyol de Barcelona": "Espanol",
    "Rayo Vallecano de Madrid": "Vallecano", "Real Betis Balompié": "Betis",
    "Real Madrid CF": "Real Madrid", "Real Racing Club de Santander": "Santander",
    "Real Sociedad de Fútbol": "Sociedad", "Sevilla FC": "Sevilla",
    "Valencia CF": "Valencia", "Villarreal CF": "Villarreal",
    "AFC Bournemouth": "Bournemouth", "Arsenal FC": "Arsenal",
    "Aston Villa FC": "Aston Villa", "Brentford FC": "Brentford",
    "Brighton & Hove Albion FC": "Brighton", "Chelsea FC": "Chelsea",
    "Coventry City FC": "Coventry", "Crystal Palace FC": "Crystal Palace",
    "Everton FC": "Everton", "Fulham FC": "Fulham", "Hull City AFC": "Hull",
    "Ipswich Town FC": "Ipswich", "Leeds United FC": "Leeds",
    "Liverpool FC": "Liverpool", "Manchester City FC": "Man City",
    "Manchester United FC": "Man United", "Newcastle United FC": "Newcastle",
    "Nottingham Forest FC": "Nott'm Forest", "Sunderland AFC": "Sunderland",
    "Tottenham Hotspur FC": "Tottenham",
}


def _desde_csv(origen, liga: str) -> pd.DataFrame:
    df = pd.read_csv(origen, encoding="utf-8-sig")
    df.columns = df.columns.str.strip()
    df = df[df["Div"] == LEAGUE_CODES[liga]]
    hora = df["Time"].fillna("00:00") if "Time" in df.columns else "00:00"
    fecha = pd.to_datetime(df["Date"] + " " + hora, dayfirst=True, errors="coerce")
    return pd.DataFrame({"date": fecha, "home_team": df["HomeTeam"], "away_team": df["AwayTeam"]})


def fuente_manual(liga: str) -> pd.DataFrame:
    return _desde_csv(RUTA_MANUAL, liga) if RUTA_MANUAL.exists() else pd.DataFrame()


def fuente_openfootball(liga: str) -> pd.DataFrame:
    inicio = temporada_de_fecha(pd.Timestamp.today())
    nombre = f"{inicio}-{(inicio + 1) % 100:02d}/{CODIGOS_CALENDARIO[liga]}.json"
    cache = config.EXTERNAL_DATA_DIR / nombre.replace("/", "_")
    try:
        r = requests.get(f"{URL_CALENDARIO}/{nombre}", timeout=30)
        r.raise_for_status()
        datos = r.json()
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(r.text, encoding="utf-8")
    except (requests.RequestException, ValueError):
        if not cache.exists():
            raise
        print(f"[WARN] {liga}: sin conexión con el calendario; se usa la copia guardada.")
        datos = json.loads(cache.read_text(encoding="utf-8"))
    return pd.DataFrame([{
        "date": pd.Timestamp(f"{m['date']} {m.get('time') or '00:00'}"),
        "home_team": ALIAS.get(m["team1"], m["team1"]),
        "away_team": ALIAS.get(m["team2"], m["team2"]),
        "ronda": m.get("round"),
    } for m in datos["matches"] if not m.get("score")])


def fuente_football_data(liga: str) -> pd.DataFrame:
    r = requests.get(URL_FIXTURES, timeout=30)
    r.raise_for_status()
    return _desde_csv(StringIO(r.content.decode("utf-8-sig", errors="replace")), liga)


FUENTES = {
    "archivo manual": fuente_manual,
    "openfootball": fuente_openfootball,
    "football-data.co.uk": fuente_football_data,
}


def siguiente_jornada(liga: str, jugados: set) -> pd.DataFrame:
    """Primera fuente que tenga partidos pendientes en los próximos 14 días."""
    hoy = pd.Timestamp.today().normalize()
    for nombre, fuente in FUENTES.items():
        try:
            f = fuente(liga)
        except Exception as error:  # una fuente caída no detiene a las demás
            print(f"[WARN] {liga}: falló {nombre}: {error}")
            continue
        if f.empty:
            continue
        f = f[f["date"].between(hoy, hoy + pd.Timedelta(days=14))].sort_values("date")
        f = f[[(h, a) not in jugados for h, a in zip(f["home_team"], f["away_team"])]]
        if f.empty:
            continue
        if "ronda" in f.columns:
            # La ronda más cercana con al menos 5 partidos (ignora reprogramados sueltos)
            tam = f.groupby("ronda", sort=False).size()
            completas = tam[tam >= 5]
            f = f[f["ronda"] == (completas if len(completas) else tam).index[0]]
        f = f.head(PARTIDOS_POR_JORNADA)
        print(f"[INFO] {liga}: {len(f)} partidos desde {nombre}.")
        if len(f) < PARTIDOS_POR_JORNADA:
            print(f"[WARN] {liga}: jornada incompleta, revisa la lista.")
        return f[["date", "home_team", "away_team"]].copy()
    print(f"[WARN] {liga}: ninguna fuente tiene partidos próximos.")
    return pd.DataFrame()


def filas_proximas(historico: pd.DataFrame) -> pd.DataFrame:
    partes = []
    temporada = temporada_de_fecha(pd.Timestamp.today())
    for liga in config.LEAGUES:
        actual = historico[(historico["league"] == liga) & (historico["season"] == temporada)]
        f = siguiente_jornada(liga, set(zip(actual["home_team"], actual["away_team"])))
        if f.empty:
            continue
        f["league"] = liga
        f["season"] = f["date"].map(temporada_de_fecha)

        previos = historico[(historico["league"] == liga)
                            & historico["season"].isin(f["season"])]
        conocidos = set(historico.loc[historico["league"] == liga,
                                      ["home_team", "away_team"]].stack())
        nuevos = (set(f["home_team"]) | set(f["away_team"])) - conocidos
        if nuevos:
            raise ValueError(f"{liga}: equipos que no están en el histórico: {sorted(nuevos)}")
        conteo = pd.concat([previos["home_team"], previos["away_team"]]).value_counts()
        f["matchday"] = [max(conteo.get(h, 0), conteo.get(a, 0)) + 1
                         for h, a in zip(f["home_team"], f["away_team"])]
        # Corte: solo cuentan resultados anteriores al primer partido de la jornada
        f["fecha_inicio_bloque"] = f["date"].min()
        partes.append(f)

    if not partes:
        raise SystemExit("No se obtuvieron partidos futuros de ninguna fuente.")
    return pd.concat(partes, ignore_index=True)


def main() -> None:
    historico = pd.read_parquet(config.DATASET_PATH).reset_index(drop=True)
    proximos = filas_proximas(historico)
    print(proximos[["league", "date", "home_team", "away_team"]].to_string(index=False))
    proximos[["FTHG", "FTAG"]] = np.nan

    # Una sola pasada: el corte por fecha impide que las filas futuras afecten al pasado
    todo = generar_dataset_features(
        pd.concat([historico, proximos], ignore_index=True), guardar=False)
    n = len(historico)
    features = [c for c in todo.columns
                if c not in historico.columns and c not in proximos.columns]

    config.PROCESSED_FEATURES_DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.concat([historico, todo.iloc[:n][features].reset_index(drop=True)], axis=1).to_parquet(
        config.PROCESSED_FEATURES_DATASET_PATH, index=False)
    todo.iloc[n:].reset_index(drop=True).to_parquet(RUTA_PROXIMA, index=False)
    print(f"\n[OK] Histórico: {config.PROCESSED_FEATURES_DATASET_PATH}")
    print(f"[OK] Próxima jornada: {RUTA_PROXIMA}")


if __name__ == "__main__":
    main()