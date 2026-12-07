
"""
Configuración general del proyecto.

Centraliza rutas, parámetros de extracción y variables
de entorno utilizadas en el proyecto.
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

BACKUP_DIR = RAW_DATA_DIR / "backups"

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

# Ligas
LEAGUES = ["ESP-La Liga"]

# Temporadas para carga histórica
SEASONS = tuple(range(2016, 2027))

# Rango de fechas (None = sin límite)
DATASET_START_DATE = None
DATASET_END_DATE = None

# Archivo de almacenamiento
DATASET_PATH = RAW_DATA_DIR / "la_liga_historico.parquet"
DATASET_STAGING_PATH = RAW_DATA_DIR / "la_liga_incremental_staging.parquet"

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
VENTANAS_MOVILES_FEATURES_RENDIMIENTO_RECIENTE = (3, 5)
INCLUIR_LOCALIA_FEATURES_RENDIMIENTO_RECIENTE = True
MIN_PERIODS_FEATURES_RENDIMIENTO_RECIENTE = 1

# VARIABLES DE RENDIMIENTO POR TEMPORADA
INCLUIR_LOCALIA_FEATURES_TEMPORADA = True

# VARIABLES DE RENDIMIENTO POR TEMPORADA CON MEDIA MOVIL EXPONENCIAL
SPAN_EMA_FEATURES_TEMPORADA = VENTANAS_MOVILES_FEATURES_RENDIMIENTO_RECIENTE
INCLUIR_LOCALIA_FEATURES_EMA = True
REINICIAR_POR_TEMPORADA_FEATURES_EMA = True


