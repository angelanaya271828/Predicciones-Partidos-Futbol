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
PRIMERA_TEMPORADA_MODELO = 2016
TEMPORADA_TEST = 2025
TEMPORADA_FUTURO = 2026
MIN_TEMPORADAS_TRAIN = 4

COLUMNA_TARGET = "FTR"
MAPA_TARGET = {"H": 0, "D": 1, "A": 2}
CLASES = ("Local", "Empate", "Visitante")

XGB_LEARNING_RATE = 0.03
XGB_N_ESTIMATORS_MAX = 1000
XGB_PARAM_GRID = {
    "max_depth": [2, 3, 4],
    "min_child_weight": [5, 20],
    "subsample": [0.8],
    "colsample_bytree": [0.7],
    "reg_lambda": [1.0, 10.0],
}
XGB_OPTUNA_SPACE = {
    "max_depth": {"type": "int", "low": 2, "high": 6},
    "min_child_weight": {"type": "int", "low": 4, "high": 50, "log": True},
    "subsample": {"type": "float", "low": 0.5, "high": 1.0},
    "colsample_bytree": {"type": "float", "low": 0.3, "high": 1.0},
    "reg_lambda": {"type": "float", "low": 0.1, "high": 50.0, "log": True},
}
OPTUNA_N_TRIALS = 40
OPTUNA_SEED = RANDOM_STATE
XGB_PARAMS_POR_DEFECTO = {
    "max_depth": 3,
    "min_child_weight": 20,
    "subsample": 0.8,
    "colsample_bytree": 0.7,
    "reg_lambda": 10.0,
}

LOGIT_MODEL_NAME = "logit"
LOGIT_MODEL_FAMILY = "logistic_regression"
LOGIT_MAX_ITER = 2000
LOGIT_PARAM_GRID = {"C": [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]}
LOGIT_OPTUNA_SPACE = {"C": {"type": "float", "low": 1e-3, "high": 10.0, "log": True}}
LOGIT_PARAMS_POR_DEFECTO = {"C": 0.05}

MLFLOW_PREFIX = "futbol"
EXPERIMENT_NAME = f"{MLFLOW_PREFIX}-modelado"
REGISTERED_MODEL_NAME = f"{MLFLOW_PREFIX}-xgboost"
MODEL_NAME = "xgboost"
MODEL_FAMILY = "xgboost"
BASELINE_REFERENCE = "elo_logit"

MODELOS_REGISTRADOS = {
    MODEL_FAMILY: REGISTERED_MODEL_NAME,          # futbol-xgboost
    LOGIT_MODEL_FAMILY: f"{MLFLOW_PREFIX}-logit", # futbol-logit
}

MODEL_FAMILY_LABELS = {
    MODEL_FAMILY: "XGBoost",
    LOGIT_MODEL_FAMILY: "Regresión logística",
}

MODEL_FAMILY_RUN_PATTERNS = {
    MODEL_FAMILY: ("xgboost", "champion"),
    LOGIT_MODEL_FAMILY: ("logit", "champion"),
}

SELECTION_METRIC = "validation_log_loss"
SELECTION_DIRECTION = "min"

MLFLOW_DB_PATH = PROJECT_ROOT / "mlflow.db"
MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI", f"sqlite:///{MLFLOW_DB_PATH.as_posix()}"
)
MLFLOW_ARTIFACTS_DIR = PROJECT_ROOT / "mlartifacts"
MODELING_OUTPUT_DIR = REPORTS_DIR / "modelado"
MIN_IMPROVEMENT_METRICA = 0.003

MLFLOW_RESPALDO_DIR = PROJECT_ROOT / "respaldo_mlflow"

# Nombres de archivos de análisis (locales en MODELING_OUTPUT_DIR y respaldados en MLFLOW_RESPALDO_DIR)
ANALYSIS_IMPORTANCE_PARQUET_TEMPLATE = "importancia_variables_{family}.parquet"
ANALYSIS_IMPORTANCE_PNG_TEMPLATE = "feature_importance_{family}.png"
ANALYSIS_ELO_JSON_TEMPLATE = "comparativa_elo_{family}.json"
ANALYSIS_CONFUSION_JSON_TEMPLATE = "matriz_confusion_{family}.json"
ANALYSIS_PREDICTIONS_PARQUET_TEMPLATE = "predicciones_test_{family}.parquet"
ANALYSIS_RESPALDO_SUBDIR = "analisis"