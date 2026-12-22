"""
Configuración general del proyecto.

Centraliza rutas, parámetros de extracción y variables
de entorno utilizadas en el proyecto.

Estructura de datos crudos (data/raw):

    data/raw/
    ├── la_liga/
    │   ├── la_liga_historico.parquet
    │   ├── la_liga_incremental_staging.parquet   (temporal)
    │   └── backups/
    ├── premier_league/
    │   ├── premier_league_historico.parquet
    │   ├── premier_league_incremental_staging.parquet   (temporal)
    │   └── backups/
    └── consolidado/
        ├── ligas_historico.parquet               (todas las ligas)
        └── backups/
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# ============================================================
# 1. PROJECT PATHS
# ============================================================

# Directorio raíz del proyecto
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Cargar variables de entorno desde la raíz del proyecto
load_dotenv(PROJECT_ROOT / ".env")


# ============================================================
# 2. DATA DIRECTORIES
# ============================================================

DATA_DIR = PROJECT_ROOT / "data"

RAW_DATA_DIR = DATA_DIR / "raw"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EXTERNAL_DATA_DIR = DATA_DIR / "external"

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

# Carpeta del consolidado multiliga (los backups viven en consolidado/backups)
CONSOLIDATED_DIR = RAW_DATA_DIR / "consolidado"

# ============================================================
# 3. PROJECT CONFIGURATION
# ============================================================

PROJECT_NAME = "Predicciones-Partidos-Futbol"
RANDOM_STATE = 42
VERBOSE_EXTRACTION = False

# ============================================================
# 4. DATA EXTRACTION CONFIGURATION
# ============================================================

# Modo predeterminado: historico / incremental
DATASET_MODE = "incremental"

# Ligas activas en el proyecto (nombres tal como los usa soccerdata)
LEAGUES = ["ESP-La Liga", "ENG-Premier League"]

# Alias cortos de cada liga (solo para usarlos en la línea de comandos
LEAGUE_SLUGS = {
    "ESP-La Liga": "la_liga",
    "ENG-Premier League": "premier_league",
}

# Rutas de cada liga, construidas a partir de LEAGUE_SLUGS:
# Los backups se guardan en la carpeta "backups" junto a cada archivo.
# Para agregar una liga nueva: añádela a LEAGUES, LEAGUE_SLUGS y a
# LEAGUE_CODES de dataset.py; las rutas se generan solas.
LEAGUE_PATHS = {
    liga: {
        "historico": RAW_DATA_DIR / slug / f"{slug}_historico.parquet",
        "staging": RAW_DATA_DIR / slug / f"{slug}_incremental_staging.parquet",
    }
    for liga, slug in LEAGUE_SLUGS.items()
}

# Temporadas para carga histórica (año de inicio de la temporada)
SEASONS = tuple(range(2015, 2027))

# Rango de fechas (None = sin límite)
DATASET_START_DATE = None
DATASET_END_DATE = None

# Consolidado final con TODAS las ligas (lo consumen features y modelado)
DATASET_PATH = CONSOLIDATED_DIR / "ligas_historico.parquet"


# ============================================================
# 5. CALENDAR CONFIGURATION
# ============================================================

# Código de competición en football-data.org
FOOTBALL_DATA_CODES = {
    "ESP-La Liga": "PD",
    "ENG-Premier League": "PL",
    "GER-Bundesliga": "BL1",
    "ITA-Serie A": "SA",
    "FRA-Ligue 1": "FL1"
}

# API
FOOTBALL_DATA_API_URL = "https://api.football-data.org/v4"
FOOTBALL_DATA_API_KEY = os.getenv("FOOTBALL_DATA_API_KEY")

# Archivos de calendario
CALENDAR_PATH = RAW_DATA_DIR / "calendario.parquet"
CALENDAR_STAGING_PATH = RAW_DATA_DIR / "calendario_incremental_staging.parquet"


# ============================================================
# 6. FEATURE ENGINEERING CONFIGURATION
# ============================================================

# VARIABLES DE RENDIMIENTO RECIENTE
VENTANAS_MOVILES_FEATURES_RENDIMIENTO_RECIENTE = (5,)
INCLUIR_LOCALIA_FEATURES_RENDIMIENTO_RECIENTE = True
MIN_PERIODS_FEATURES_RENDIMIENTO_RECIENTE = 1

# VARIABLES DE RENDIMIENTO POR TEMPORADA
INCLUIR_LOCALIA_FEATURES_TEMPORADA = True

# VARIABLES DE RENDIMIENTO POR TEMPORADA CON MEDIA MOVIL EXPONENCIAL
SPAN_EMA_FEATURES_TEMPORADA = VENTANAS_MOVILES_FEATURES_RENDIMIENTO_RECIENTE
INCLUIR_LOCALIA_FEATURES_EMA = True
REINICIAR_POR_TEMPORADA_FEATURES_EMA = True

# VARIABLES DE FORTALEZA EN ATAQUE Y DEFENSA
INCLUIR_LOCALIA_FEATURES_FORTALEZA = True
PRIOR_MATCHES_FEATURES_FORTALEZA = 5

# VARIABLES DE H2H (ENFRENTAMIENTOS DIRECTOS)
PRIOR_MATCHES_FEATURES_H2H = 5

# VARIABLES DE ELO
INITIAL_RATING_FEATURES_ELO = 1500
K_FACTOR_FEATURES_ELO = 20
HOME_ADVANTAGE_FEATURES_ELO = 65
SEASON_REGRESSION_FEATURES_ELO = 0.75


# ============================================================
# 7. FEATURE ENGINEERING: SELECCIÓN DE VARIABLES
# ============================================================

# Control de los grupos y de las columnas que se incorporarán
# al dataset final.
#   enabled:
#       True  -> ejecutar el grupo.
#       False -> omitir el grupo.
#   variables:
#       None -> incluir todas las variables generadas por el grupo.
#       []   -> no incluir variables de ese grupo.
#       [...] -> incluir únicamente las columnas indicadas.
# Los nombres deben coincidir exactamente con las columnas
# generadas por cada función de features.py.

FEATURES_CONFIG = {
    "rendimiento_reciente": {
        "enabled": True,
        "variables": None,
    },

    "temporada": {
        "enabled": True,
        "variables": None,
    },

    "ema": {
        "enabled": True,
        "variables": None,
    },

    "fortaleza": {
        "enabled": True,
        "variables": None,
    },

    "h2h": {
        "enabled": True,
        "variables": None,
    },

    "elo": {
        "enabled": True,
        "variables": None,
    },

    # Calendario y liga: day_of_week, is_weekend, month y league_<slug>.
    # Se conocen antes del partido (no usan resultados).
    "calendario": {
        "enabled": True,
        "variables": None,
    },
}

# ============================================================
# 8. FEATURE ENGINEERING: OUTPUT
# ============================================================

# Dataset final con las variables seleccionadas (todas las ligas).
PROCESSED_FEATURES_DATASET_PATH = PROCESSED_DATA_DIR / "ligas_historico_features.parquet"

# ============================================================
# 9. MODELADO Y MLFLOW
# ============================================================

# --- Esquema de validación (temporadas = año de inicio) ---
PRIMERA_TEMPORADA_MODELO = 2016   # 2015 se excluye (arranque en frío)
TEMPORADA_TEST = 2025             # última temporada completa
TEMPORADA_FUTURO = 2026           # en curso: fuera del modelo por ahora
MIN_TEMPORADAS_TRAIN = 4          # primer fold walk-forward valida en 2021

# --- Target ---
COLUMNA_TARGET = "FTR"
MAPA_TARGET = {"H": 0, "D": 1, "A": 2}
CLASES = ("Local", "Empate", "Visitante")

# --- XGBoost ---
XGB_LEARNING_RATE = 0.03
XGB_N_ESTIMATORS_MAX = 1000       # tope; el número final se elige en validación
XGB_PARAM_GRID = {
    "max_depth": [2, 3, 4],
    "min_child_weight": [5, 20],
    "subsample": [0.8],
    "colsample_bytree": [0.7],
    "reg_lambda": [1.0, 10.0],
}
# Espacio de búsqueda para Optuna (cubre y amplía la grilla).
#   int/float: {"type", "low", "high", "log"(opcional)}; categorical: {"type", "choices"}
XGB_OPTUNA_SPACE = {
    "max_depth": {"type": "int", "low": 2, "high": 6},
    "min_child_weight": {"type": "int", "low": 4, "high": 50, "log": True},
    "subsample": {"type": "float", "low": 0.5, "high": 1.0},
    "colsample_bytree": {"type": "float", "low": 0.3, "high": 1.0},
    "reg_lambda": {"type": "float", "low": 0.1, "high": 50.0, "log": True},
}
OPTUNA_N_TRIALS = 40
OPTUNA_SEED = RANDOM_STATE

# Parámetros del candidato cuando no se hace búsqueda previa
XGB_PARAMS_POR_DEFECTO = {
    "max_depth": 3,
    "min_child_weight": 20,
    "subsample": 0.8,
    "colsample_bytree": 0.7,
    "reg_lambda": 10.0,
}

# --- Regresión logística (multinomial, con imputación y estandarización) ---
LOGIT_MODEL_NAME = "logit"                    # nombre del modelo en runs y parámetros
LOGIT_MODEL_FAMILY = "logistic_regression"    # etiqueta model_family de los runs
LOGIT_MAX_ITER = 2000
# C = inverso de la regularización L2 (más chico = más regularizado).
LOGIT_PARAM_GRID = {
    "C": [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0],
}
LOGIT_OPTUNA_SPACE = {
    "C": {"type": "float", "low": 1e-3, "high": 10.0, "log": True},
}
LOGIT_PARAMS_POR_DEFECTO = {"C": 0.05}

# --- MLflow: nombres (único lugar donde se definen) ---
EXPERIMENT_NAME = "laliga-modelado"          # experimento en MLflow
REGISTERED_MODEL_NAME = "laliga-xgboost"     # nombre en el Model Registry
MODEL_NAME = "xgboost"                       # nombre del modelo en runs y parámetros
MODEL_FAMILY = "xgboost"                     # etiqueta model_family de los runs
BASELINE_REFERENCE = "elo_logit"             # baseline que el candidato debe superar

# Métrica con la que se elige y se promueve (siempre de validación, nunca de test)
SELECTION_METRIC = "validation_log_loss"
SELECTION_DIRECTION = "min"                  # "min" o "max"

# --- MLflow: almacenamiento ---
# SQLite relativo a la raíz del proyecto (ejecuta siempre desde la raíz).
MLFLOW_DB_PATH = PROJECT_ROOT / "mlflow.db"
MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI", f"sqlite:///{MLFLOW_DB_PATH.as_posix()}"
)
MLFLOW_ARTIFACTS_DIR = PROJECT_ROOT / "mlartifacts"
MODELING_OUTPUT_DIR = REPORTS_DIR / "modelado"

# Mejora mínima (en la métrica de selección) para promover un modelo:
# frente al baseline de referencia y frente al champion vigente.
MIN_IMPROVEMENT_METRICA = 0.003


# Respaldo de MLflow en parquet (se versiona en git; lo lee la app en Streamlit Cloud
# en lugar de mlflow.db). Se regenera tras entrenar/promover y con
# `python -m src.modeling.respaldo`.
MLFLOW_RESPALDO_DIR = PROJECT_ROOT / "respaldo_mlflow"