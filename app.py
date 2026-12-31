"""Tablero Streamlit: predicción de partidos de fútbol (La Liga y Premier League).

Ejecutar desde la raíz del proyecto:  streamlit run app.py
Logos: se toman de src/config_logos.py (LOGOS_A_COLOR y LOGOS_B_AND_W). El modo
inicial lo define MODO_LOGOS ("color" o "bn") y se puede cambiar en la barra lateral.
Si a un equipo le falta el logo en blanco y negro, se usa el de color en escala de grises.

Filtro por liga (barra lateral): el dataset consolidado trae todas las ligas.
Clasificación y jornadas se calculan siempre dentro de UNA liga (bloque_id solo es
único por liga y temporada); el comparativo entre ligas está en "Resumen del torneo".

Jornadas y partidos pendientes: si el dataset trae las columnas de bloque
(bloque_id, fecha_inicio_bloque, fecha_fin_bloque, es_reprogramado,
jornada_oficial_inferida) la app navega por bloques; si no, usa matchday.
"""
from __future__ import annotations

import base64
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# ==========================================
# RUTAS Y CONFIGURACIÓN
# ==========================================
AQUI = Path(__file__).resolve().parent
RAIZ = next((p for p in (AQUI, AQUI.parent) if (p / "src").exists()), AQUI)
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

try:
    from src import config as _config
except Exception:  # sin src/ o sin dependencias (p. ej. python-dotenv en la nube)
    _config = None


def _cfg(nombre: str, defecto):
    """Valor de src/config.py o, si no existe, el valor por defecto."""
    return getattr(_config, nombre, defecto)


FEATURES_PATH = _cfg(
    "PROCESSED_FEATURES_DATASET_PATH",
    _cfg(
        "FEATURES_OUTPUT_PATH",
        RAIZ / "data" / "processed" / "ligas_historico_features.parquet",
    ),
)
COLUMNA_TARGET = _cfg("COLUMNA_TARGET", "FTR")

# MLflow y respaldo en parquet (pestaña "Comparador de modelos")
MLFLOW_DB_PATH = Path(_cfg("MLFLOW_DB_PATH", RAIZ / "mlflow.db"))
MLFLOW_TRACKING_URI = _cfg("MLFLOW_TRACKING_URI", f"sqlite:///{MLFLOW_DB_PATH.as_posix()}")
EXPERIMENT_NAME = _cfg("EXPERIMENT_NAME", "futbol-modelado")
REGISTERED_MODEL_NAME = _cfg("REGISTERED_MODEL_NAME", "futbol-xgboost")
MODELOS_REGISTRADOS = _cfg(
    "MODELOS_REGISTRADOS",
    {
        "xgboost": REGISTERED_MODEL_NAME,
        "logistic_regression": "futbol-logit",
    },
)
MODEL_FAMILY_LABELS = _cfg(
    "MODEL_FAMILY_LABELS",
    {
        "xgboost": "XGBoost",
        "logistic_regression": "Regresión logística",
    },
)
RESPALDO_DIR = Path(_cfg("MLFLOW_RESPALDO_DIR", RAIZ / "respaldo_mlflow"))
SELECCION = {
    "metrica": _cfg("SELECTION_METRIC", "validation_log_loss"),
    "direccion": _cfg("SELECTION_DIRECTION", "min"),
    "baseline_referencia": _cfg("BASELINE_REFERENCE", "elo_logit"),
    "mejora_minima": _cfg("MIN_IMPROVEMENT_METRICA", 0.003),
}

try:  # solo necesita pandas: no exige mlflow instalado
    from src.modeling import respaldo as _respaldo
except Exception:
    _respaldo = None

try:
    from src import config_logos as cfg_logos
except ImportError:
    cfg_logos = None

FEATURES_PATH = Path(FEATURES_PATH)
PROCESSED_DIR = RAIZ / "data" / "processed"

COL_LIGA = "league"
COL_TEMPORADA = "season"
COL_JORNADA = "matchday"
COL_FECHA = "date"
COL_HOME = "home_team"
COL_AWAY = "away_team"
COL_FTHG = "FTHG"
COL_FTAG = "FTAG"
COL_FTR = COLUMNA_TARGET
COL_ELO_H = "home_elo_rating"
COL_ELO_A = "away_elo_rating"

# Columnas de bloque (generadas en dataset.asignar_jornada)
COL_BLOQUE = "bloque_id"
COL_INI = "fecha_inicio_bloque"
COL_FIN = "fecha_fin_bloque"
COL_REPRO = "es_reprogramado"
COL_JOR_OF = "jornada_oficial_inferida"
COLS_BLOQUE = [COL_BLOQUE, COL_INI, COL_FIN, COL_REPRO, COL_JOR_OF]

ETIQUETA_RESULTADO = {"H": "Victoria local", "D": "Empate", "A": "Victoria visitante"}

NOMBRES_LIGA = {"ESP-La Liga": "La Liga", "ENG-Premier League": "Premier League"}


def nombre_liga(liga: str) -> str:
    """Nombre para mostrar: 'ESP-La Liga' -> 'La Liga' (si no está en el mapa, quita el prefijo)."""
    return NOMBRES_LIGA.get(liga, str(liga).split("-", 1)[-1])


def ligas_disponibles(df: pd.DataFrame) -> list[str]:
    """Ligas del dataset, en el orden de config.LEAGUES (las demás, alfabéticas al final)."""
    orden = list(_cfg("LEAGUES", []))
    ligas = [l for l in df[COL_LIGA].dropna().unique()]
    return sorted(ligas, key=lambda l: (orden.index(l) if l in orden else len(orden), str(l)))


st.set_page_config(page_title="Predicción de fútbol · tablero", page_icon="⚽", layout="wide")

st.markdown(
    """
    <style>
    .match-header{display:flex;align-items:center;justify-content:space-around;
        padding:1.2rem 0;border-radius:16px;background:rgba(255,255,255,.04);}
    .match-header .team{text-align:center;flex:1}
    .match-header .team h3{margin:.5rem 0 0 0}
    .match-header .team span{opacity:.6;font-size:.85rem}
    .match-header .score{text-align:center;flex:1}
    .match-header .marcador{font-size:3rem;font-weight:700;line-height:1}
    .match-header .res{opacity:.75;margin-top:.4rem}
    .card{display:flex;align-items:center;gap:.9rem;padding:.8rem 1rem;border-radius:14px;
        background:rgba(255,255,255,.05);margin-bottom:.7rem}
    .card .tit{opacity:.65;font-size:.8rem}
    .card .val{font-weight:600;font-size:1.05rem}
    .logo-ph{display:inline-flex;align-items:center;justify-content:center;
        border-radius:50%;background:rgba(255,255,255,.08)}
    </style>
    """,
    unsafe_allow_html=True,
)

# ==========================================
# LOGOS (según config_logos.py)
# ==========================================
MODOS_LOGO = {"color": "A color", "bn": "Blanco y negro"}
_CATALOGO_POR_MODO = {"color": "LOGOS_A_COLOR", "bn": "LOGOS_B_AND_W"}
_modo_cfg = getattr(cfg_logos, "MODO_LOGOS", "color")
MODO_LOGOS_DEFECTO = _modo_cfg if _modo_cfg in MODOS_LOGO else "color"


def modo_logos_actual() -> str:
    """'color' o 'bn': el elegido en la barra lateral (o MODO_LOGOS de config_logos.py)."""
    return st.session_state.get("modo_logos", MODO_LOGOS_DEFECTO)


def catalogo_logos(modo: str | None = None) -> dict:
    """Catálogo de logos del modo pedido (por defecto, el actual)."""
    if cfg_logos is None:
        return {}
    modo = modo or modo_logos_actual()
    cat = getattr(cfg_logos, _CATALOGO_POR_MODO.get(modo, ""), None)
    if isinstance(cat, dict):
        return cat
    for nombre in ("LOGOS_ACTIVOS", "LOGOS"):
        cat = getattr(cfg_logos, nombre, None)
        if isinstance(cat, dict):
            return cat
    return {}


@st.cache_data(show_spinner=False)
def indice_logos(modo: str) -> dict[str, str]:
    """{equipo en minúsculas: ruta} de todas las ligas del catálogo de ese modo."""
    indice: dict[str, str] = {}
    for datos in catalogo_logos(modo).values():
        for equipo, ruta in datos.get("equipos", {}).items():
            indice[str(equipo).strip().lower()] = str(ruta)
    return indice


def resolver_logo(equipo: str) -> tuple[str | None, bool]:
    """(ruta, pasar_a_grises). En blanco y negro, si falta el archivo se usa el de color en grises."""
    clave = str(equipo).strip().lower()
    modo = modo_logos_actual()
    ruta = indice_logos(modo).get(clave)
    if ruta and Path(ruta).exists():
        return ruta, False
    if modo == "bn":
        ruta_color = indice_logos("color").get(clave)
        if ruta_color and Path(ruta_color).exists():
            return ruta_color, True
    return None, False


@st.cache_data(show_spinner=False)
def logo_data_uri(ruta: str | None, lado: int = 128, gris: bool = False) -> str | None:
    """Miniatura en base64 (rápida aunque el original sea de 1500x1500)."""
    if not ruta:
        return None
    from PIL import Image

    with Image.open(ruta) as im:
        im = im.convert("RGBA")
        im.thumbnail((lado, lado))
        if gris:
            g = im.convert("L")
            im = Image.merge("RGBA", (g, g, g, im.getchannel("A")))
        buf = io.BytesIO()
        im.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def uri_logo(equipo: str, lado: int) -> str | None:
    ruta, gris = resolver_logo(equipo)
    return logo_data_uri(ruta, lado, gris)


def logo_html(equipo: str, lado: int = 90) -> str:
    uri = uri_logo(equipo, max(lado * 2, 64))
    if uri:
        return f'<img src="{uri}" width="{lado}" height="{lado}" style="object-fit:contain">'
    return f'<span class="logo-ph" style="width:{lado}px;height:{lado}px;font-size:{lado // 2}px">🛡️</span>'


# ==========================================
# CARGA DE DATOS
# ==========================================
@st.cache_data(show_spinner="Cargando dataset…")
def cargar_dataset() -> pd.DataFrame | None:
    if FEATURES_PATH.exists():
        df = pd.read_parquet(FEATURES_PATH)
    else:
        archivos = sorted(PROCESSED_DIR.glob("*.parquet"), key=lambda p: p.stat().st_mtime)
        if not archivos:
            return None
        df = pd.read_parquet(archivos[-1])

    for c in (COL_FECHA, COL_INI, COL_FIN):
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce")
    if COL_REPRO in df.columns:
        df[COL_REPRO] = df[COL_REPRO].fillna(False).astype(bool)

    orden = [c for c in (COL_TEMPORADA, COL_JORNADA) if c in df.columns]
    return df.sort_values(orden).reset_index(drop=True) if orden else df


def mlflow_local_disponible() -> bool:
    """True si hay una base SQLite local o un servidor MLflow configurado."""
    uri = str(MLFLOW_TRACKING_URI)
    if uri.startswith("sqlite:///"):
        return Path(uri.removeprefix("sqlite:///")).exists()
    return uri.startswith(("http://", "https://"))


@st.cache_data(ttl=60, show_spinner="Consultando MLflow…")
def cargar_mlflow_en_vivo(uri: str, experimento: str, modelos: dict | str) -> dict | None:
    """Tablas leídas directamente de MLflow (solo en local, con mlflow.db)."""
    if _respaldo is None or not mlflow_local_disponible():
        return None
    try:
        return _respaldo.construir_tablas(uri, experimento, modelos, SELECCION)
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def firma_respaldo() -> float:
    """mtime del manifiesto: cambia cada vez que se regenera el respaldo."""
    ruta = RESPALDO_DIR / "manifiesto.json"
    return ruta.stat().st_mtime if ruta.exists() else 0.0


@st.cache_data(show_spinner="Leyendo respaldo…")
def cargar_respaldo(directorio: str, firma: float) -> dict | None:
    if _respaldo is None:
        return None
    return _respaldo.leer_respaldo(directorio)


def fmt_valor(v) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    if isinstance(v, (float, np.floating)):
        return f"{v:.4f}"
    return str(v)


def tabla_features(fila: pd.Series, columnas: list[str]) -> pd.DataFrame:
    return pd.DataFrame({"Variable": columnas, "Valor": [fmt_valor(fila[c]) for c in columnas]})


def calidad_datos(df: pd.DataFrame) -> int:
    """Partidos duplicados (misma fecha/equipos o misma temporada/equipos)."""
    clave = [COL_FECHA, COL_HOME, COL_AWAY] if COL_FECHA in df.columns else [COL_TEMPORADA, COL_HOME, COL_AWAY]
    clave = [c for c in clave if c in df.columns]
    return int(df.duplicated(subset=clave).sum()) if clave else 0


# ==========================================
# BLOQUES (JORNADAS Y PARTIDOS REPROGRAMADOS)
# ==========================================
def bloques_temporada(df_t: pd.DataFrame) -> pd.DataFrame:
    b = (
        df_t.groupby(COL_BLOQUE)
        .agg(
            inicio=(COL_INI, "min"),
            fin=(COL_FIN, "max"),
            reprogramado=(COL_REPRO, "max"),
            jornada=(COL_JOR_OF, "min"),
        )
        .reset_index()
        .sort_values("inicio")
        .reset_index(drop=True)
    )
    b["etiqueta"] = [
        f"Reprogramados · {r.inicio:%d/%m/%Y}" if r.reprogramado or pd.isna(r.jornada)
        else f"Jornada {int(r.jornada)}"
        for r in b.itertuples()
    ]
    return b


def resumen_resultados(df_j: pd.DataFrame, con_reprogramado: bool) -> pd.DataFrame:
    res = df_j.sort_values(COL_FECHA) if COL_FECHA in df_j.columns else df_j
    jugado = res[COL_FTHG].notna() & res[COL_FTAG].notna()

    marcador = pd.Series("—", index=res.index, dtype="object")
    marcador[jugado] = (
        res.loc[jugado, COL_FTHG].astype(int).astype(str)
        + " - "
        + res.loc[jugado, COL_FTAG].astype(int).astype(str)
    )

    out = pd.DataFrame({
        "Fecha": pd.to_datetime(res[COL_FECHA]).dt.strftime("%d/%m/%Y") if COL_FECHA in res.columns else "—",
        "Local": res[COL_HOME],
        "Marcador": marcador,
        "Visitante": res[COL_AWAY],
    })
    if con_reprogramado:
        out["Reprogramado"] = np.where(res[COL_REPRO], "Sí", "No")
    return out.reset_index(drop=True)


# ==========================================
# CLASIFICACIÓN
# ==========================================
def tabla_posiciones(df: pd.DataFrame) -> pd.DataFrame:
    jugados = df.dropna(subset=[COL_FTR, COL_FTHG, COL_FTAG])
    col_orden = COL_FECHA if COL_FECHA in jugados.columns else COL_JORNADA
    local = pd.DataFrame({
        "Equipo": jugados[COL_HOME], "Orden": jugados[col_orden],
        "GF": jugados[COL_FTHG], "GC": jugados[COL_FTAG],
        "G": (jugados[COL_FTR] == "H").astype(int),
        "E": (jugados[COL_FTR] == "D").astype(int),
        "P": (jugados[COL_FTR] == "A").astype(int),
    })
    visita = pd.DataFrame({
        "Equipo": jugados[COL_AWAY], "Orden": jugados[col_orden],
        "GF": jugados[COL_FTAG], "GC": jugados[COL_FTHG],
        "G": (jugados[COL_FTR] == "A").astype(int),
        "E": (jugados[COL_FTR] == "D").astype(int),
        "P": (jugados[COL_FTR] == "H").astype(int),
    })
    largo = pd.concat([local, visita], ignore_index=True).sort_values("Orden", kind="stable")
    largo["Res"] = np.select([largo["G"] == 1, largo["E"] == 1], ["🟢", "🟡"], "🔴")

    t = largo.groupby("Equipo").agg(
        PJ=("GF", "size"), G=("G", "sum"), E=("E", "sum"), P=("P", "sum"),
        GF=("GF", "sum"), GC=("GC", "sum"),
    )
    t["DG"] = t["GF"] - t["GC"]
    t["Pts"] = t["G"] * 3 + t["E"]
    t["Forma"] = largo.groupby("Equipo")["Res"].apply(lambda s: "".join(s.tail(5)))
    t = t.sort_values(["Pts", "DG", "GF"], ascending=False).reset_index()
    t.insert(0, "Pos", range(1, len(t) + 1))
    t.insert(1, "Logo", t["Equipo"].map(lambda e: uri_logo(e, 64)))
    return t


def comparativo_ligas(df: pd.DataFrame) -> pd.DataFrame:
    jugados = df.dropna(subset=[COL_FTR, COL_FTHG, COL_FTAG])
    filas = []
    for liga in ligas_disponibles(jugados):
        j = jugados[jugados[COL_LIGA] == liga]
        n = len(j)
        filas.append({
            "Liga": nombre_liga(liga),
            "Partidos": n,
            "Goles por partido": float((j[COL_FTHG] + j[COL_FTAG]).mean()),
            "% Local": 100 * float((j[COL_FTR] == "H").mean()),
            "% Empate": 100 * float((j[COL_FTR] == "D").mean()),
            "% Visitante": 100 * float((j[COL_FTR] == "A").mean()),
        })
    return pd.DataFrame(filas)


def tarjeta(equipo: str, titulo: str, valor: str) -> None:
    st.markdown(
        f'<div class="card">{logo_html(equipo, 48)}'
        f'<div><div class="tit">{titulo}</div><div class="val">{valor}</div></div></div>',
        unsafe_allow_html=True,
    )


# ==========================================
# DATOS + BARRA LATERAL
# ==========================================
df_data = cargar_dataset()
HAS_BLOQUES = False

if df_data is not None:
    requeridas = [COL_TEMPORADA, COL_JORNADA, COL_HOME, COL_AWAY, COL_FTHG, COL_FTAG, COL_FTR]
    faltan = [c for c in requeridas if c not in df_data.columns]
    if faltan:
        st.error(f"Al dataset le faltan estas columnas: {faltan}")
        st.write("Columnas disponibles:")
        st.code(list(df_data.columns))
        st.stop()
    HAS_BLOQUES = all(c in df_data.columns for c in COLS_BLOQUE)

st.sidebar.title("⚽ Predicción de fútbol")
seccion = st.sidebar.radio(
    "Navegación",
    ["🔍 Análisis de encuentro", "📊 Resumen del torneo", "🤖 Comparador de modelos",
     "🔮 Predicciones de partidos"],
)

st.sidebar.radio(
    "Logos", list(MODOS_LOGO), format_func=MODOS_LOGO.get, horizontal=True,
    index=list(MODOS_LOGO).index(MODO_LOGOS_DEFECTO), key="modo_logos",
)

cat = catalogo_logos()
with st.sidebar.expander("Estado", expanded=False):
    st.caption(f"Dataset: `{FEATURES_PATH.name}`")
    st.caption(f"Ligas con logos: {', '.join(cat) if cat else 'ninguna (revisa config_logos.py)'}")
    st.caption(f"Equipos con logo ({MODOS_LOGO[modo_logos_actual()].lower()}): {len(indice_logos(modo_logos_actual()))}")
    if df_data is not None:
        equipos_ds = pd.unique(pd.concat([df_data[COL_HOME], df_data[COL_AWAY]]).dropna())
        sin_logo = sorted(e for e in equipos_ds if resolver_logo(e)[0] is None)
        if sin_logo:
            st.caption(
                f"Equipos del dataset sin logo ({len(sin_logo)}): {', '.join(sin_logo[:10])}"
                + ("…" if len(sin_logo) > 10 else "")
            )
    if df_data is not None:
        st.caption("Bloques de jornada: " + ("sí" if HAS_BLOQUES else "no (usa matchday)"))
        if COL_LIGA in df_data.columns:
            st.caption("Ligas en el dataset: " + ", ".join(nombre_liga(l) for l in ligas_disponibles(df_data)))

df_todas = df_data
SUFIJO_LIGA = ""
if df_data is not None and COL_LIGA in df_data.columns:
    ligas = ligas_disponibles(df_data)
    if len(ligas) > 1:
        liga_sel = st.sidebar.selectbox(
            "Liga", ligas, format_func=nombre_liga, key="filtro_liga",
            help="Filtra el análisis, el resumen del torneo y las predicciones. "
                 "El comparador de modelos usa todas las ligas.",
        )
        df_data = df_data[df_data[COL_LIGA] == liga_sel]
        SUFIJO_LIGA = f" · {nombre_liga(liga_sel)}"
        st.sidebar.caption(
            f"{len(df_data):,} partidos en {nombre_liga(liga_sel)} · {len(df_todas):,} en total"
        )
    elif len(ligas) == 1:
        SUFIJO_LIGA = f" · {nombre_liga(ligas[0])}"

if df_data is not None:
    n_dup = calidad_datos(df_data)
    if n_dup:
        st.sidebar.warning(f"Se detectaron {n_dup} partidos duplicados en el dataset.")

# ==========================================
# SECCIÓN 1: ANÁLISIS DE ENCUENTRO
# ==========================================
if seccion == "🔍 Análisis de encuentro":
    st.title("🔍 Análisis de encuentro" + SUFIJO_LIGA)

    if df_data is None or df_data.empty:
        st.warning(f"No se encontró el dataset procesado en `{FEATURES_PATH}`.")
        st.stop()

    f1, f2, f3 = st.columns([1, 1, 2])
    temporada = f1.selectbox("Temporada", sorted(df_data[COL_TEMPORADA].unique(), reverse=True))
    df_t = df_data[df_data[COL_TEMPORADA] == temporada]

    if HAS_BLOQUES:
        bloques = bloques_temporada(df_t)
        etiquetas = dict(zip(bloques[COL_BLOQUE], bloques["etiqueta"]))
        bloque_sel = f2.selectbox(
            "Jornada / bloque",
            bloques[COL_BLOQUE].tolist(),
            index=len(bloques) - 1,
            format_func=lambda b: etiquetas[b],
        )
        df_j = df_t[df_t[COL_BLOQUE] == bloque_sel]
        info_bloque = bloques[bloques[COL_BLOQUE] == bloque_sel].iloc[0]
        titulo_bloque = etiquetas[bloque_sel]
    else:
        jornada = f2.selectbox("Jornada", sorted(df_t[COL_JORNADA].dropna().unique()))
        df_j = df_t[df_t[COL_JORNADA] == jornada]
        info_bloque = None
        titulo_bloque = f"Jornada {int(jornada)}"

    if COL_FECHA in df_j.columns:
        df_j = df_j.sort_values(COL_FECHA)

    idx = f3.selectbox(
        "Partido", df_j.index.tolist(),
        format_func=lambda i: f"{df_j.at[i, COL_HOME]} vs {df_j.at[i, COL_AWAY]}",
    )

    if info_bloque is not None:
        st.caption(
            f"Ventana del bloque: {info_bloque['inicio']:%d/%m/%Y} – {info_bloque['fin']:%d/%m/%Y} "
            f"· {len(df_j)} partidos"
        )

    fila = df_j.loc[idx]
    home, away = fila[COL_HOME], fila[COL_AWAY]
    jugado = pd.notna(fila.get(COL_FTHG)) and pd.notna(fila.get(COL_FTAG))

    marcador = f"{int(fila[COL_FTHG])} - {int(fila[COL_FTAG])}" if jugado else "vs"
    etiqueta = ETIQUETA_RESULTADO.get(fila.get(COL_FTR), "Por jugarse" if not jugado else "—")

    st.markdown(
        '<div class="match-header">'
        f'<div class="team">{logo_html(home, 110)}<h3>{home}</h3><span>Local</span></div>'
        f'<div class="score"><div class="marcador">{marcador}</div><div class="res">{etiqueta}</div></div>'
        f'<div class="team">{logo_html(away, 110)}<h3>{away}</h3><span>Visitante</span></div>'
        "</div>",
        unsafe_allow_html=True,
    )
    if COL_FECHA in fila.index and pd.notna(fila[COL_FECHA]):
        reprog = " · partido reprogramado" if HAS_BLOQUES and bool(fila[COL_REPRO]) else ""
        st.caption(f"Fecha del partido: {pd.to_datetime(fila[COL_FECHA]):%d/%m/%Y}{reprog}")

    elo_h, elo_a = fila.get(COL_ELO_H), fila.get(COL_ELO_A)
    m1, m2, m3 = st.columns(3)
    m1.metric(f"Elo {home}", f"{elo_h:.1f}" if pd.notna(elo_h) else "N/A")
    m2.metric(f"Elo {away}", f"{elo_a:.1f}" if pd.notna(elo_a) else "N/A")
    m3.metric(
        "Diferencia de Elo (local − visitante)",
        f"{elo_h - elo_a:+.1f}" if pd.notna(elo_h) and pd.notna(elo_a) else "N/A",
    )

    st.subheader("📊 Desglose de características")
    GRUPOS = {
        "⚔️ H2H": ["h2h"],
        "🛡️ Fortaleza": ["fortaleza", "ataque", "defensa", "strength"],
        "📈 Forma reciente / EMA": ["ema", "reciente", "last", "racha", "form"],
    }
    pestañas = st.tabs(list(GRUPOS) + ["📋 Todas"])

    for pestaña, (nombre, claves) in zip(pestañas, GRUPOS.items()):
        with pestaña:
            cols = [c for c in fila.index if any(k in c.lower() for k in claves)]
            if cols:
                st.dataframe(tabla_features(fila, cols), width="stretch", hide_index=True)
            else:
                st.info("No se identificaron columnas de este grupo.")

    with pestañas[-1]:
        buscar = st.text_input("Filtrar variables", placeholder="ej. elo, ema, shots…")
        cols = [c for c in fila.index if buscar.lower() in c.lower()]
        st.dataframe(tabla_features(fila, cols), width="stretch", hide_index=True, height=420)

    st.subheader(f"🗓️ Resultados · {titulo_bloque}")
    st.dataframe(
        resumen_resultados(df_j, con_reprogramado=HAS_BLOQUES),
        width="stretch",
        hide_index=True,
    )

# ==========================================
# SECCIÓN 2: RESUMEN DEL TORNEO
# ==========================================
elif seccion == "📊 Resumen del torneo":
    st.title("📊 Resumen del torneo" + SUFIJO_LIGA)

    if df_data is None or df_data.empty:
        st.warning("No se encontró el dataset procesado.")
        st.stop()

    c1, c2 = st.columns(2)
    temporada = c1.selectbox("Temporada", sorted(df_data[COL_TEMPORADA].unique(), reverse=True))
    df_t = df_data[df_data[COL_TEMPORADA] == temporada]

    max_j = int(df_t[COL_JOR_OF].dropna().max()) if HAS_BLOQUES and df_t[COL_JOR_OF].notna().any() else 0

    if max_j >= 1:
        corte = c2.slider("Acumulado hasta la jornada", 1, max_j, max_j) if max_j > 1 else 1
        if corte == max_j:
            df_corte = df_t
        else:
            limite = df_t.loc[df_t[COL_JOR_OF] == corte, COL_FIN].max()
            df_corte = df_t[df_t[COL_FECHA] <= limite]
    else:
        max_j = int(df_t[COL_JORNADA].max())
        corte = c2.slider("Acumulado hasta la jornada", 1, max_j, max_j) if max_j > 1 else 1
        df_corte = df_t[df_t[COL_JORNADA] <= corte]

    tabla = tabla_posiciones(df_corte)

    if tabla.empty:
        st.info("Aún no hay partidos jugados en este rango.")
        st.stop()

    izq, der = st.columns([2.2, 1])
    with izq:
        st.subheader(f"🏆 Clasificación (jornada {corte})")
        st.dataframe(
            tabla,
            width="stretch",
            hide_index=True,
            height=min(38 * (len(tabla) + 1), 780),
            column_config={
                "Logo": st.column_config.ImageColumn("", width="small"),
                "Pts": st.column_config.NumberColumn("Pts", format="%d"),
            },
        )
    with der:
        st.subheader("⚡ Destacados")
        lider = tabla.iloc[0]
        ataque = tabla.sort_values("GF", ascending=False).iloc[0]
        defensa = tabla.sort_values("GC").iloc[0]
        tarjeta(lider["Equipo"], "🥇 Líder", f"{lider['Equipo']} · {lider['Pts']} pts · DG {lider['DG']:+d}")
        tarjeta(ataque["Equipo"], "⚽ Mejor ataque", f"{ataque['Equipo']} · {ataque['GF']} goles")
        tarjeta(defensa["Equipo"], "🛡️ Mejor defensa", f"{defensa['Equipo']} · {defensa['GC']} recibidos")

    st.subheader("Puntos por equipo")
    st.bar_chart(tabla.set_index("Equipo")["Pts"], horizontal=True)

    if COL_LIGA in df_todas.columns and df_todas[COL_LIGA].nunique() > 1:
        st.subheader(f"🌍 Comparativo entre ligas · temporada {temporada}")
        comp = comparativo_ligas(df_todas[df_todas[COL_TEMPORADA] == temporada])
        if comp.empty:
            st.info("Aún no hay partidos jugados en esta temporada.")
        else:
            st.dataframe(
                comp, width="stretch", hide_index=True,
                column_config={
                    "Goles por partido": st.column_config.NumberColumn(format="%.2f"),
                    "% Local": st.column_config.NumberColumn(format="%.1f"),
                    "% Empate": st.column_config.NumberColumn(format="%.1f"),
                    "% Visitante": st.column_config.NumberColumn(format="%.1f"),
                },
            )
            st.caption("Toda la temporada jugada hasta hoy, sin importar el corte de jornada de arriba.")

# ==========================================
# SECCIÓN 3: COMPARADOR DE MODELOS (MLflow + respaldo en parquet)
# ==========================================
elif seccion == "🤖 Comparador de modelos":
    st.title("🤖 Comparador de modelos (MLflow)")

    CATEGORIAS_UI = {
        "baseline": "Baselines",
        "trial": "Trials de búsqueda",
        "busqueda": "Búsquedas (run padre)",
        "candidato": "Candidatos finales",
        "suite_baselines": "Suite de baselines (run padre)",
        "otro": "Otros",
    }
    HIPERPARAMETROS = (
        "learning_rate", "n_estimators", "max_depth", "min_child_weight",
        "subsample", "colsample_bytree", "reg_lambda",
        "C", "max_iter",
    )

    def se_minimiza(metrica: str, sel: dict) -> bool:
        if metrica == sel["metrica"]:
            return sel["direccion"] == "min"
        return any(k in metrica for k in ("loss", "brier", "rps", "error", "ece", "mae", "rmse"))

    def fmt(v) -> str:
        if v is None or (not isinstance(v, (list, dict)) and pd.isna(v)):
            return "—"
        if isinstance(v, (float, np.floating)):
            return f"{v:.4f}"
        if isinstance(v, pd.Timestamp):
            return f"{v:%Y-%m-%d %H:%M} UTC"
        return str(v)

    def a_numerico(df: pd.DataFrame, columnas: list[str]) -> pd.DataFrame:
        out = df.copy()
        for c in columnas:
            conv = pd.to_numeric(out[c], errors="coerce")
            if conv.notna().sum() == out[c].notna().sum():
                out[c] = conv
        return out

    def tiene_alias(texto, alias: str) -> bool:
        return alias in [a.strip() for a in str(texto or "").split(",")]

    def cols_con(df: pd.DataFrame, prefijo: str) -> list[str]:
        return [c for c in df.columns if c.startswith(prefijo)]

    if _respaldo is None:
        st.error(
            "No se pudo importar `src.modeling.respaldo`. Verifica que exista "
            "`src/modeling/respaldo.py` y que `src` y `src/modeling` sean importables."
        )
        st.stop()

    en_vivo = cargar_mlflow_en_vivo(MLFLOW_TRACKING_URI, EXPERIMENT_NAME, MODELOS_REGISTRADOS)
    error_vivo = None
    if en_vivo is not None and "error" in en_vivo:
        error_vivo, en_vivo = en_vivo["error"], None
    respaldo = cargar_respaldo(str(RESPALDO_DIR), firma_respaldo())

    fuentes = {}
    if en_vivo is not None:
        fuentes["🟢 MLflow local (en vivo)"] = en_vivo
    if respaldo is not None:
        fuentes["📦 Respaldo en parquet"] = respaldo

    c_fuente, c_act, c_resp = st.columns([4, 1.2, 1.6])
    if c_act.button("🔄 Actualizar", width="stretch"):
        cargar_mlflow_en_vivo.clear()
        cargar_respaldo.clear()
        st.rerun()
    if c_resp.button(
        "💾 Guardar respaldo",
        width="stretch",
        disabled=en_vivo is None,
        help="Exporta MLflow a parquet (carpeta de respaldo). Requiere MLflow local.",
    ):
        _respaldo.guardar_respaldo(en_vivo, RESPALDO_DIR)
        cargar_respaldo.clear()
        st.toast(f"Respaldo guardado en {RESPALDO_DIR.name}/", icon="💾")

    if error_vivo:
        st.warning(f"No se pudo leer MLflow en vivo; se usa el respaldo si existe. Detalle: {error_vivo}")
    if not fuentes:
        st.info(
            f"No hay datos de MLflow. No se encontró `{MLFLOW_DB_PATH.name}` ni un respaldo en "
            f"`{RESPALDO_DIR.name}/`. Ejecuta `python -m src.modeling.respaldo` desde la raíz "
            "del proyecto y sube esa carpeta al repositorio."
        )
        st.stop()

    if len(fuentes) > 1:
        nombre_fuente = c_fuente.radio("Fuente de datos", list(fuentes), horizontal=True)
    else:
        nombre_fuente = next(iter(fuentes))
        c_fuente.markdown(f"**Fuente:** {nombre_fuente}")
    datos = fuentes[nombre_fuente]

    runs, folds, modelos, meta = datos["runs"], datos["folds"], datos["modelos"], datos["meta"]
    analisis_por_fam = datos.get("analisis") or {}
    sel = {**SELECCION, **(meta.get("seleccion") or {})}
    metrica_sel = f"metrics.{sel['metrica']}"
    metrica_test = f"metrics.{sel['metrica'].replace('validation_', 'test_')}"

    st.caption(
        f"Experimento `{meta.get('experimento', EXPERIMENT_NAME)}` · modelos registrados "
        f"`{', '.join(MODELOS_REGISTRADOS.values())}` · "
        f"{meta.get('n_runs', len(runs))} runs · {meta.get('n_versiones_modelo', len(modelos))} versiones · "
        + ("datos en vivo" if nombre_fuente.startswith("🟢") else f"respaldo exportado el {meta.get('exportado_en', 'fecha desconocida')}")
        + f" · selección: `{sel['metrica']}` ({'menor' if sel['direccion'] == 'min' else 'mayor'} es mejor; el test es solo reporte)"
    )

    st.caption("Los modelos se entrenan y validan con todas las ligas juntas: las métricas son globales, no por liga.")

    if runs.empty:
        st.info("El experimento no tiene runs todavía.")
        st.stop()

    t_res, t_runs, t_mod, t_det, t_ana = st.tabs(
        ["🏁 Resumen", "🧪 Runs", "📦 Modelos registrados", "🔎 Detalle de run", "📈 Análisis"]
    )

    # ---------- RESUMEN ----------
    with t_res:
        if metrica_sel not in runs.columns:
            st.warning(f"Ningún run tiene la métrica de selección `{sel['metrica']}`.")
        else:
            validos = runs[runs[metrica_sel].notna()]
            minimizar = sel["direccion"] == "min"

            def mejor_de(df: pd.DataFrame) -> pd.Series | None:
                if df.empty:
                    return None
                return df.sort_values(metrica_sel, ascending=minimizar).iloc[0]

            baselines = validos[validos["categoria"] == "baseline"].sort_values(
                "start_time", ascending=False
            ).drop_duplicates("tag.model_family")
            filas = []
            for _, b in baselines.iterrows():
                filas.append(("Baseline · " + str(b["tag.model_family"]), b))
            col_fam = "tag.model_family"
            en_modelos = validos["categoria"].isin(["trial", "candidato"])
            familias_modelo = (
                sorted(validos.loc[en_modelos, col_fam].dropna().unique())
                if col_fam in validos.columns else []
            )
            for fam in familias_modelo or [None]:
                solo_fam = validos if fam is None else validos[validos[col_fam] == fam]
                sufijo = f" · {fam}" if fam else ""
                mt = mejor_de(solo_fam[solo_fam["categoria"] == "trial"])
                if mt is not None:
                    filas.append((f"Mejor trial de búsqueda{sufijo}", mt))
                mc = mejor_de(solo_fam[solo_fam["categoria"] == "candidato"])
                if mc is not None:
                    filas.append((f"Mejor candidato final{sufijo}", mc))

            champion = (
                modelos[modelos["aliases"].map(lambda a: tiene_alias(a, "champion"))]
                if not modelos.empty else modelos
            )
            ref = baselines[baselines["tag.model_family"] == sel["baseline_referencia"]]
            valor_ref = ref.iloc[0][metrica_sel] if not ref.empty else None

            k1, k2, k3 = st.columns(3)
            if not champion.empty:
                ch = champion.iloc[0]
                valor_ch = ch.get(metrica_sel, ch.get("valor_seleccion"))
                k1.metric(f"🏆 Champion · v{int(ch['version'])}", fmt(valor_ch),
                          help=f"{sel['metrica']} del modelo con alias champion. "
                               f"Familia: {fmt(ch.get('model_family') or ch.get('tag.model_family'))}")
            else:
                k1.metric("🏆 Champion", "sin asignar")
                valor_ch = None
            k2.metric(f"Baseline de referencia · {sel['baseline_referencia']}", fmt(valor_ref))
            if valor_ch is not None and valor_ref is not None and pd.notna(valor_ch):
                mejora = (valor_ref - valor_ch) if minimizar else (valor_ch - valor_ref)
                k3.metric(
                    "Mejora del champion vs baseline", f"{mejora:+.4f}",
                    delta="cumple el mínimo" if mejora >= sel["mejora_minima"] else "por debajo del mínimo",
                    delta_color="normal" if mejora >= sel["mejora_minima"] else "inverse",
                    help=f"Mínimo exigido para promover: {sel['mejora_minima']}",
                )
            else:
                k3.metric("Mejora del champion vs baseline", "—")

            if filas:
                resumen = pd.DataFrame({
                    "Tipo": [t for t, _ in filas],
                    "Run": [r["run_name"] for _, r in filas],
                    "Validación": [r[metrica_sel] for _, r in filas],
                    "Test (solo reporte)": [r.get(metrica_test) for _, r in filas],
                    "Alias en Registry": [r.get("registry_aliases") or "" for _, r in filas],
                    "run_id": [r["run_id"] for _, r in filas],
                })
                st.subheader("Comparación por tipo de modelo")
                st.bar_chart(resumen.set_index("Tipo")["Validación"], horizontal=True)
                st.dataframe(resumen, width="stretch", hide_index=True)
            else:
                st.info("Aún no hay baselines, trials ni candidatos con la métrica de selección.")

            st.subheader("Runs por categoría")
            conteo = runs["categoria"].value_counts().rename(index=CATEGORIAS_UI)
            st.dataframe(
                conteo.rename("Runs").reset_index().rename(columns={"categoria": "Categoría"}),
                width="stretch", hide_index=True,
            )

    # ---------- RUNS ----------
    with t_runs:
        f1, f2, f3 = st.columns(3)
        cats_disp = [c for c in CATEGORIAS_UI if c in set(runs["categoria"])]
        cats = f1.multiselect(
            "Categoría", cats_disp,
            default=[c for c in ("baseline", "trial", "candidato") if c in cats_disp],
            format_func=CATEGORIAS_UI.get,
        )
        fam_disp = sorted(runs["tag.model_family"].dropna().unique()) if "tag.model_family" in runs else []
        fams = f2.multiselect("Familia de modelo", fam_disp, default=fam_disp)
        dv_disp = sorted(runs["tag.data_version"].dropna().unique()) if "tag.data_version" in runs else []
        dvs = f3.multiselect("data_version", dv_disp, default=dv_disp)

        vista_runs = runs[runs["categoria"].isin(cats)]
        if fam_disp:
            vista_runs = vista_runs[vista_runs["tag.model_family"].isin(fams) | vista_runs["tag.model_family"].isna()]
        if dv_disp:
            vista_runs = vista_runs[vista_runs["tag.data_version"].isin(dvs) | vista_runs["tag.data_version"].isna()]
        vista_runs = vista_runs.dropna(axis=1, how="all")

        cols_met = cols_con(vista_runs, "metrics.")
        if vista_runs.empty or not cols_met:
            st.info("Los runs filtrados no tienen métricas registradas.")
        else:
            defecto = metrica_sel if metrica_sel in cols_met else cols_met[0]
            metrica = st.selectbox(
                "Métrica de comparación", cols_met, index=cols_met.index(defecto),
                format_func=lambda c: c.removeprefix("metrics."),
            )
            nombre_metrica = metrica.removeprefix("metrics.")
            minimizar_m = se_minimiza(nombre_metrica, sel)
            ordenados = vista_runs.sort_values(metrica, ascending=minimizar_m, na_position="last")
            ordenados = ordenados[ordenados[metrica].notna()]

            if ordenados.empty:
                st.info("Ningún run filtrado tiene esa métrica.")
            else:
                mejor = ordenados.iloc[0]
                st.success(
                    f"🏅 Mejor run: **{mejor['run_name']}** ({CATEGORIAS_UI.get(mejor['categoria'], mejor['categoria'])}) · "
                    f"{nombre_metrica} = {mejor[metrica]:.4f} "
                    f"({'menor' if minimizar_m else 'mayor'} es mejor)"
                )
                graf = ordenados.head(20).copy()
                graf["run"] = graf["run_name"].fillna("") + " · " + graf["run_id"].str[:6]
                st.bar_chart(graf.set_index("run")[metrica], horizontal=True)

            mostrar_hp = st.checkbox("Incluir hiperparámetros del modelo", value=False)
            cols_info = [c for c in (
                "run_name", "categoria", "tag.model_family", "start_time", "status",
                "registry_aliases", "run_id",
            ) if c in ordenados.columns]
            cols_hp = [f"params.{h}" for h in HIPERPARAMETROS if f"params.{h}" in ordenados.columns] if mostrar_hp else []
            tabla = a_numerico(ordenados[cols_info + cols_met + cols_hp], cols_hp)
            tabla = tabla.rename(columns=lambda c: (
                c.removeprefix("metrics.").replace("params.", "hp_").replace("tag.model_family", "familia")
                .replace("run_name", "run")
            ))
            st.subheader(f"📋 Registro de runs ({len(tabla)})")
            st.dataframe(tabla, width="stretch", hide_index=True)

    # ---------- MODELOS REGISTRADOS ----------
    with t_mod:
        if modelos.empty:
            st.info(
                "Todavía no hay versiones en el Model Registry. Se crean con "
                "`python -m src.modeling.registry promote --approve`."
            )
        else:
            familias_reg = sorted(modelos["model_family"].dropna().unique()) if "model_family" in modelos.columns else []
            fam_mod = st.selectbox("Filtrar por familia", ["Todas"] + familias_reg, key="filtro_fam_mod")
            vista_m = modelos if fam_mod == "Todas" else modelos[modelos["model_family"] == fam_mod]

            champion = vista_m[vista_m["aliases"].map(lambda a: tiene_alias(a, "champion"))]
            if not champion.empty:
                ch = champion.iloc[0]
                st.success(
                    f"🏆 Champion ({ch.get('name', REGISTERED_MODEL_NAME)}): **v{int(ch['version'])}** · "
                    f"{sel['metrica']} = {fmt(ch.get(metrica_sel, ch.get('valor_seleccion')))}"
                )
                st.caption(f"Carga en código: `models:/{ch.get('name', REGISTERED_MODEL_NAME)}@champion`")
            else:
                st.warning("Ninguna versión filtrada tiene el alias `champion`.")

            cols_m = [c for c in vista_m.columns if c.startswith("metrics.") and
                      (c.startswith("metrics.validation_") or c.startswith("metrics.test_"))]
            base = [c for c in (
                "name", "model_family", "version", "aliases", "valor_seleccion", "tag.data_version",
                "tag.git_commit", "tag.git_worktree_dirty", "creation_time", "run_id",
            ) if c in vista_m.columns]
            tabla_m = vista_m[base + cols_m].rename(columns=lambda c: (
                c.removeprefix("metrics.").replace("tag.", "").replace("valor_seleccion", "valor_seleccion (validación)")
            ))
            if "git_commit" in tabla_m.columns:
                tabla_m["git_commit"] = tabla_m["git_commit"].astype(str).str[:8]
            st.dataframe(tabla_m, width="stretch", hide_index=True)

            st.subheader("Justificación y trazabilidad por versión")
            for _, v in vista_m.iterrows():
                etiqueta = f"{v.get('name', '')} · v{int(v['version'])}" + (f" · {v['aliases']}" if v["aliases"] else "")
                with st.expander(etiqueta):
                    st.write(v.get("description") or "Sin descripción.")
                    tags_v = {c.removeprefix("tag."): v[c] for c in cols_con(vista_m, "tag.") if pd.notna(v[c])}
                    if tags_v:
                        st.dataframe(
                            pd.DataFrame({"Etiqueta": list(tags_v), "Valor": [str(x) for x in tags_v.values()]}),
                            width="stretch", hide_index=True,
                        )

    # ---------- DETALLE DE RUN ----------
    with t_det:
        orden = runs.sort_values("start_time", ascending=False)
        ids = orden["run_id"].tolist()

        def etiqueta_run(r) -> str:
            partes = [CATEGORIAS_UI.get(r.categoria, r.categoria), str(r.run_name)]
            alias = getattr(r, "registry_aliases", "")
            if isinstance(alias, str) and alias:
                partes.append(f"🏆 {alias}")
            return " · ".join(partes)

        etiquetas = {r.run_id: etiqueta_run(r) for r in orden.itertuples()}
        rid = st.selectbox("Run", ids, format_func=lambda i: etiquetas[i])
        r = runs[runs["run_id"] == rid].iloc[0]

        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Categoría", CATEGORIAS_UI.get(r["categoria"], r["categoria"]))
        d2.metric("Estado", fmt(r["status"]))
        d3.metric("Duración", f"{r['duracion_s']:.0f} s" if pd.notna(r.get("duracion_s")) else "—")
        d4.metric("Registry", fmt(r.get("registry_aliases") or r.get("registry_versiones") or None))
        st.caption(f"`{rid}` · inicio {fmt(r['start_time'])}")

        izq, der = st.columns(2)
        met = {c.removeprefix("metrics."): r[c] for c in cols_con(runs, "metrics.") if pd.notna(r[c])}
        with izq:
            st.subheader("Métricas")
            if met:
                st.dataframe(
                    pd.DataFrame({"Métrica": list(met), "Valor": [fmt(v) for v in met.values()]}),
                    width="stretch", hide_index=True,
                )
            else:
                st.info("Sin métricas.")
        with der:
            st.subheader("Etiquetas")
            tg = {c.removeprefix("tag."): r[c] for c in cols_con(runs, "tag.") if pd.notna(r[c])}
            st.dataframe(
                pd.DataFrame({"Etiqueta": list(tg), "Valor": [str(v) for v in tg.values()]}),
                width="stretch", hide_index=True,
            )

        with st.expander("Parámetros", expanded=r["categoria"] in ("trial", "candidato")):
            par = {c.removeprefix("params."): r[c] for c in cols_con(runs, "params.") if pd.notna(r[c])}
            st.dataframe(
                pd.DataFrame({"Parámetro": list(par), "Valor": [str(v) for v in par.values()]}),
                width="stretch", hide_index=True,
            )

        f_run = folds[folds["run_id"] == rid] if not folds.empty else folds
        if not f_run.empty:
            st.subheader("Validación walk-forward por temporada")
            m_fold = st.selectbox("Métrica por fold", sorted(f_run["metrica"].unique()))
            pivote = f_run[f_run["metrica"] == m_fold].sort_values("temporada").set_index("temporada")["valor"]
            st.line_chart(pivote)
            st.dataframe(pivote.rename(m_fold).reset_index(), width="stretch", hide_index=True)

        if r["categoria"] in ("busqueda", "suite_baselines"):
            hijos = runs[runs["parent_run_id"] == rid]
            if not hijos.empty:
                st.subheader(f"Runs hijos ({len(hijos)})")
                if metrica_sel in hijos.columns:
                    hijos = hijos.sort_values(metrica_sel, ascending=sel["direccion"] == "min")
                cols_h = [f"params.{h}" for h in HIPERPARAMETROS if f"params.{h}" in hijos.columns]
                mostrar = hijos[
                    ["run_name", "tag.model_family"]
                    + [c for c in (metrica_sel, metrica_test) if c in hijos.columns]
                    + cols_h
                ]
                mostrar = a_numerico(mostrar, cols_h).rename(columns=lambda c: (
                    c.removeprefix("metrics.").replace("params.", "hp_").replace("tag.model_family", "familia")
                    .replace("run_name", "run")
                ))
                st.dataframe(mostrar, width="stretch", hide_index=True)

        uri_modelo = r.get("tag.candidate_model_uri")
        if isinstance(uri_modelo, str) and uri_modelo:
            st.caption("URI del modelo guardado en MLflow (el artefacto no está en el respaldo):")
            st.code(uri_modelo, language=None)

    # ---------- ANÁLISIS (IMPORTANCIA 100% + ELO + MATRIZ DE CONFUSIÓN + PREDICCIONES) ----------
    with t_ana:
        familias_disp = list(dict.fromkeys([*MODELOS_REGISTRADOS.keys(), *analisis_por_fam.keys()]))
        fam_sel = st.selectbox(
            "Filtrar análisis por modelo",
            familias_disp,
            format_func=lambda k: f"{MODEL_FAMILY_LABELS.get(k, k)} ({MODELOS_REGISTRADOS.get(k, k)})",
            key="filtro_analisis_familia",
        )
        info_fam = analisis_por_fam.get(fam_sel) or {}
        elo_info = info_fam.get("elo")
        cm_info = info_fam.get("confusion")
        imp_df = info_fam.get("importancia")
        pred_df = info_fam.get("predicciones")
        png_path = info_fam.get("grafico_path")

        if elo_info:
            e1, e2, e3 = st.columns(3)
            e1.metric("Prob. local modelo (prom.)", fmt(elo_info.get("prob_local_modelo_mean")))
            e2.metric("Prob. local Elo (prom.)", fmt(elo_info.get("prob_local_elo_mean")))
            e3.metric("Correlación vs Elo", fmt(elo_info.get("correlacion_elo")))
            extras = []
            if elo_info.get("prob_empate_modelo_mean") is not None:
                extras.append(f"Empate prom.: {fmt(elo_info['prob_empate_modelo_mean'])}")
            if elo_info.get("prob_visitante_modelo_mean") is not None:
                extras.append(f"Visitante prom.: {fmt(elo_info['prob_visitante_modelo_mean'])}")
            extras.append(f"Partidos test: {elo_info.get('n_partidos', '—')}")
            extras.append(f"run_id: `{elo_info.get('run_id', '—')}`")
            st.caption(" · ".join(extras))
        else:
            st.info(f"Sin comparativa Elo respaldada para {MODEL_FAMILY_LABELS.get(fam_sel, fam_sel)}.")

        st.subheader("Importancia de variables (normalizada al 100%)")
        col_g, col_t = st.columns([1.4, 1])
        with col_g:
            if png_path and Path(png_path).exists():
                st.image(
                    str(png_path),
                    caption=f"Importancia (% del total) · {MODEL_FAMILY_LABELS.get(fam_sel, fam_sel)}",
                    width="stretch",
                )
            elif isinstance(imp_df, pd.DataFrame) and not imp_df.empty and "Importancia_Pct" in imp_df.columns:
                st.bar_chart(imp_df.head(20).set_index("Feature")["Importancia_Pct"], horizontal=True)
            else:
                st.info("Sin gráfico de importancia respaldado para este modelo.")
        with col_t:
            if isinstance(imp_df, pd.DataFrame) and not imp_df.empty:
                cols_mostrar = [c for c in ("Feature", "Importancia", "Importancia_Pct") if c in imp_df.columns]
                st.dataframe(imp_df[cols_mostrar].head(30), width="stretch", hide_index=True)
                if "Importancia_Pct" in imp_df.columns:
                    st.caption(f"Suma total de todas las variables: {imp_df['Importancia_Pct'].sum():.2f}%")
            else:
                st.info("Sin tabla de importancia respaldada para este modelo.")

        st.subheader("Matriz de confusión (última temporada / test)")
        if cm_info and cm_info.get("counts"):
            labels = cm_info.get("labels", ["Local", "Empate", "Visitante"])
            modo_cm = st.radio(
                "Vista de matriz",
                ["Conteos", "Normalizada por fila (%)"],
                horizontal=True,
                key=f"modo_cm_{fam_sel}",
            )
            matriz_vals = cm_info["counts"] if modo_cm == "Conteos" else cm_info.get("normalized_row", cm_info["counts"])
            df_cm = pd.DataFrame(matriz_vals, index=[f"Real: {l}" for l in labels], columns=[f"Pred: {l}" for l in labels])

            c_m1, c_m2, c_m3, c_m4 = st.columns(4)
            c_m1.metric("Accuracy", fmt(cm_info.get("accuracy")))
            c_m2.metric("Evaluados", str(cm_info.get("n_evaluados", "—")))
            c_m3.metric("Aciertos", str(cm_info.get("n_aciertos", "—")))
            c_m4.metric("Fallos", str(cm_info.get("n_fallos", "—")))

            if modo_cm == "Conteos":
                st.dataframe(df_cm, width="stretch")
            else:
                st.dataframe(df_cm.map(lambda x: f"{float(x):.1f}%"), width="stretch")
        else:
            st.info("Sin matriz de confusión respaldada para este modelo.")

        st.subheader("Predicciones puntuales y auditoría de aciertos / fallos")
        if isinstance(pred_df, pd.DataFrame) and not pred_df.empty:
            vista_p = pred_df.copy()
            f_p1, f_p2, f_p3 = st.columns([1.2, 1.2, 1.6])
            estado_sel = f_p1.selectbox("Estado", ["Todos", "Solo aciertos", "Solo fallos"], key=f"estado_pred_{fam_sel}")

            ligas_pred = sorted(vista_p["league"].dropna().astype(str).unique()) if "league" in vista_p.columns else []
            liga_pred_sel = f_p2.selectbox(
                "Liga",
                ["Todas"] + ligas_pred,
                format_func=lambda l: "Todas" if l == "Todas" else nombre_liga(l),
                key=f"liga_pred_{fam_sel}",
            )
            buscar_eq = f_p3.text_input("Buscar equipo", placeholder="ej. Real Madrid, Arsenal…", key=f"eq_pred_{fam_sel}")

            if liga_pred_sel != "Todas" and "league" in vista_p.columns:
                vista_p = vista_p[vista_p["league"].astype(str) == liga_pred_sel]

            if "acierto" in vista_p.columns:
                acierto_bool = vista_p["acierto"].fillna(False).astype(bool)
                if estado_sel == "Solo aciertos":
                    vista_p = vista_p[acierto_bool]
                elif estado_sel == "Solo fallos":
                    vista_p = vista_p[~acierto_bool]

            if buscar_eq.strip():
                q = buscar_eq.strip().lower()
                mask_eq = (
                    vista_p["home_team"].astype(str).str.lower().str.contains(q, na=False)
                    | vista_p["away_team"].astype(str).str.lower().str.contains(q, na=False)
                )
                vista_p = vista_p[mask_eq]

            if vista_p.empty:
                st.info("No hay partidos que coincidan con los filtros seleccionados.")
            else:
                vista_p = vista_p.copy()
                vista_p["Liga"] = vista_p["league"].map(nombre_liga) if "league" in vista_p.columns else "—"
                vista_p["Fecha"] = pd.to_datetime(vista_p["date"], errors="coerce").dt.strftime("%d/%m/%Y")
                marcador_real = np.where(
                    pd.notna(vista_p["FTHG"]) & pd.notna(vista_p["FTAG"]),
                    vista_p["FTHG"].fillna(0).astype(int).astype(str) + " - " + vista_p["FTAG"].fillna(0).astype(int).astype(str),
                    "—",
                )
                vista_p["Marcador"] = marcador_real
                vista_p["Estado"] = np.where(vista_p["acierto"].fillna(False).astype(bool), "✅ Acierto", "❌ Fallo")

                cols_tabla = [
                    "Fecha", "Liga", "matchday", "home_team", "Marcador", "away_team",
                    "resultado_real", "resultado_predicho", "Estado",
                    "prob_local", "prob_empate", "prob_visitante", "confianza_max",
                ]
                cols_tabla = [c for c in cols_tabla if c in vista_p.columns]
                tabla_pred = vista_p[cols_tabla].rename(columns={
                    "matchday": "Jornada",
                    "home_team": "Local",
                    "away_team": "Visitante",
                    "resultado_real": "Real",
                    "resultado_predicho": "Predicción",
                    "prob_local": "P(Local)",
                    "prob_empate": "P(Empate)",
                    "prob_visitante": "P(Visitante)",
                    "confianza_max": "Confianza",
                })
                st.dataframe(tabla_pred, width="stretch", hide_index=True, height=440)
                st.download_button(
                    "⬇️ Descargar predicciones filtradas (CSV)",
                    data=tabla_pred.to_csv(index=False).encode("utf-8"),
                    file_name=f"predicciones_{fam_sel}_{estado_sel.lower().replace(' ', '_')}.csv",
                    mime="text/csv",
                )
        else:
            st.info("Sin predicciones de la última temporada respaldadas para este modelo.")

# ==========================================
# SECCIÓN 4: PREDICCIONES DE PARTIDOS
# ==========================================
else:
    st.title("🔮 Predicciones de partidos" + SUFIJO_LIGA)

    dir_pred = RESPALDO_DIR / _cfg("ANALYSIS_RESPALDO_SUBDIR", "analisis")
    probas = {"prob_local": "P(Local)", "prob_empate": "P(Empate)", "prob_visitante": "P(Visitante)"}
    resultados = {"H": "Local", "D": "Empate", "A": "Visitante"}
    liga_pred = globals().get("liga_sel")  # selector de la barra lateral

    def leer_pred(nombre: str) -> pd.DataFrame:
        ruta = dir_pred / nombre
        if not ruta.exists():
            return pd.DataFrame()
        df = pd.read_parquet(ruta)
        return df[df["liga"] == liga_pred] if liga_pred else df

    tab_prox, tab_desemp = st.tabs(["Próxima jornada", "Desempeño"])

    with tab_prox:
        prox = leer_pred("proxima_jornada.parquet")
        if prox.empty:
            st.info("Sin predicciones. Ejecuta: `python -m src.modeling.predict --set jornada`")
        else:
            prox = prox.copy()
            prox["Partido"] = prox["home_team"] + " vs " + prox["away_team"]
            st.caption(f"Datos con resultados hasta {prox['ultimo_resultado'].max():%d/%m/%Y}")
            if prox["date"].max() < pd.Timestamp.today().normalize():
                st.warning("Esta jornada ya pasó: actualiza los datos y vuelve a predecir.")

            acuerdo = prox.groupby(["liga", "Partido"])["prediccion"].nunique().eq(1)
            st.metric("Partidos en que ambos modelos coinciden", f"{acuerdo.sum()} de {len(acuerdo)}")

            barras = {v: st.column_config.ProgressColumn(v, format="percent", min_value=0, max_value=1)
                      for v in probas.values()}
            for modelo, g in prox.groupby("modelo"):
                st.subheader(f"{modelo} (v{g['version'].iloc[0]})")
                tabla = g.sort_values(["date", "Partido"]).rename(
                    columns={**probas, "date": "Fecha", "prediccion": "Predicción"})
                st.dataframe(
                    tabla[["Fecha", "Partido", *probas.values(), "Predicción"]],
                    column_config={**barras, "Fecha": st.column_config.DateColumn(format="DD/MM/YYYY")},
                    hide_index=True, width="stretch",
                )

    with tab_desemp:
        hist = leer_pred("predicciones_historicas.parquet")
        if hist.empty:
            st.info("Aún no hay predicciones históricas.")
        else:
            conjuntos = [c for c in ("test", "nuevo", "valid", "train") if c in set(hist["conjunto"])]
            conjunto = st.selectbox("Conjunto", conjuntos, key="pred_conjunto")
            hist = hist[(hist["conjunto"] == conjunto) & hist["resultado_real"].notna()]
            if conjunto == "train":
                st.caption("Train es in-sample: el desempeño se ve optimista.")
            if hist.empty:
                st.info("No hay partidos jugados con ese filtro.")
            else:
                orden = list(resultados.values())
                for col, (modelo, g) in zip(st.columns(hist["modelo"].nunique()), hist.groupby("modelo")):
                    col.metric(f"Accuracy · {modelo}", f"{g['acierto'].astype(float).mean():.1%}",
                               help=f"{len(g)} partidos")
                    matriz = pd.crosstab(g["resultado_real"].map(resultados),
                                         g["prediccion"].map(resultados))
                    col.caption("Matriz de confusión (filas: real, columnas: predicho)")
                    col.dataframe(matriz.reindex(index=orden, columns=orden, fill_value=0))