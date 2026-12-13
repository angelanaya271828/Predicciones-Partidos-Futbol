# Predicciones-Partidos-Futbol

Proyecto enfocado en la recolección, procesamiento e ingeniería de características para desarrollar modelos predictivos de partidos de fútbol. El objetivo es construir un dataset histórico de LaLiga que permita analizar el rendimiento de los equipos y predecir resultados.

---

## 📁 Estructura del proyecto

```text
Predicciones-Partidos-Futbol/
│
├── data/
│   ├── raw/                 # Datos originales e históricos
│   ├── interim/             # Datos intermedios
│   └── processed/           # Datasets procesados y features
│
├── docs/                    # Documentación técnica
├── models/                  # Modelos entrenados
├── notebooks/               # Análisis exploratorio y experimentación
├── reports/                 # Métricas y visualizaciones
│   └── modelado/            # Artefactos locales de cada run (no versionado)
│
├── src/
│   ├── config.py            # Configuración general
│   ├── dataset.py           # Extracción y actualización de datos
│   ├── features.py          # Ingeniería de características
│   └── modeling/            # Modelado, seguimiento y registro (MLflow)
│       ├── validation.py    # Datos, selección de features y folds walk-forward
│       ├── metrics.py       # Métricas de clasificación 1X2
│       ├── baselines.py     # Baselines: frecuencias de clase y Elo
│       ├── candidates.py    # Candidato XGBoost: entrenamiento y trials
│       ├── search.py        # Búsqueda de hiperparámetros: grilla u Optuna
│       ├── experiments.py   # Orquestación de baselines, búsqueda y candidato
│       ├── tracking.py      # Registro de runs, parámetros, métricas y artefactos
│       ├── registry.py      # Selección auditada y promoción a champion
│       ├── pyfunc_model.py  # Modelo guardado: devuelve las tres probabilidades
│       └── train.py         # Comandos de entrenamiento
│
├── tests/                   # Pruebas automáticas (pytest)
├── mlflow.db                # Base local de MLflow (no versionado)
├── mlartifacts/             # Artefactos locales de MLflow (no versionado)
│
├── requirements.txt
├── .gitignore
└── README.md
```

**Principales módulos:**

- `config.py`: centraliza rutas, temporadas, parámetros de extracción y configuración de características.
- `dataset.py`: construye y actualiza el histórico de partidos, valida registros y asigna jornadas.
- `features.py`: genera y selecciona variables derivadas para el modelado.
- `modeling/`: entrena y evalúa los modelos con validación temporal, registra los experimentos en MLflow y administra la promoción del mejor modelo.
- `notebooks/`: contiene análisis exploratorios y experimentos.
- `tests/`: pruebas automáticas de las métricas, los folds y la búsqueda de hiperparámetros.
- `docs/`: almacena el diccionario de variables originales, la documentación de Feature Engineering y la documentación de modelado.

Los datasets, la base de MLflow (`mlflow.db`), sus artefactos (`mlartifacts/`) y los resultados locales de cada run (`reports/modelado/`) se almacenan localmente y no forman parte del control de versiones.

---

## ⚙️ Extracción y actualización de datos

El módulo `dataset.py` permite construir y mantener actualizado el histórico de partidos mediante cinco operaciones.

Todos los comandos se ejecutan desde la raíz del repositorio:

```bash
python src/dataset.py <comando> [argumentos]
```

Para consultar las opciones disponibles:

```bash
python src/dataset.py --help
```

### Comandos disponibles

| Comando | Descripción |
|---|---|
| `historico` | Construye el histórico desde cero. |
| `incremental` | Descarga nuevos registros en un archivo temporal (*staging*). |
| `validar` | Compara el histórico con los registros descargados. |
| `consolidar` | Integra los registros de staging al histórico. |
| `jornada` | Agrega o actualiza la jornada oficial de los partidos. |

### Argumentos principales

| Comando | Argumentos |
|---|---|
| `historico` | `--leagues`, `--temporada-inicio`, `--fecha-inicio`, `--fecha-fin`, `--ruta` |
| `incremental` | `--leagues`, `--seasons`, `--ruta`, `--ruta-staging` |
| `validar` | `--ruta`, `--ruta-staging` |
| `consolidar` | `--ruta`, `--ruta-staging`, `--forzar` |
| `jornada` | `--ruta` |

El argumento `--verbose` está disponible en todos los subcomandos para mostrar información detallada durante la ejecución.

### Ejemplos de uso

Construir el histórico con los parámetros de `config.py`:

```bash
python src/dataset.py historico
```

Construir el histórico desde una temporada específica:

```bash
python src/dataset.py historico --temporada-inicio 2015
```

Realizar una actualización incremental:

```bash
python src/dataset.py incremental
```

Especificar temporadas para la actualización:

```bash
python src/dataset.py incremental --seasons 2024 2025 2026
```

Validar y consolidar los nuevos registros:

```bash
python src/dataset.py validar
python src/dataset.py consolidar
```

Actualizar las jornadas:

```bash
python src/dataset.py jornada
```

**Flujo recomendado de actualización:**

```bash
# 1. Descargar nuevos registros
python src/dataset.py incremental

# 2. Validar los registros
python src/dataset.py validar

# 3. Consolidar el histórico
python src/dataset.py consolidar

# 4. Actualizar las jornadas
python src/dataset.py jornada
```

---

## 🧩 Ingeniería de características (Feature Engineering)

El módulo `features.py` transforma las estadísticas históricas en variables derivadas que describen el rendimiento y la fortaleza de los equipos.

Se consideran seis grupos:

1. **Rendimiento reciente:** estadísticas de los últimos partidos mediante ventanas móviles.
2. **Acumulados por temporada:** resultados y estadísticas acumuladas durante la temporada.
3. **EMA:** medias móviles exponenciales que dan mayor peso a los partidos recientes.
4. **Fortaleza:** indicadores de rendimiento ofensivo y defensivo respecto al promedio de la liga.
5. **H2H:** estadísticas de enfrentamientos directos entre los equipos.
6. **Elo:** calificación dinámica de la fortaleza relativa de los equipos.

La configuración y selección de características se controla desde `config.py`, sin necesidad de modificar las funciones de cálculo.

### Configuración de variables

`FEATURES_CONFIG` permite habilitar o deshabilitar cada grupo y seleccionar las variables que se incorporarán al dataset final.

Cada grupo utiliza dos parámetros:

| Parámetro | Descripción |
|---|---|
| `enabled` | Activa (`True`) o desactiva (`False`) el grupo. |
| `variables` | Define las columnas que se incorporarán al resultado. |

El parámetro `variables` admite:

- `None`: incluir todas las variables generadas por el grupo.
- `[]`: no incorporar variables de ese grupo.
- `["variable_1", "variable_2"]`: incluir únicamente las columnas especificadas.

### Ejemplo de configuración

```python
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
        "enabled": False,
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
}
```

Los demás parámetros de cálculo, como ventanas móviles, periodos EMA y parámetros Elo, también se encuentran centralizados en `config.py`.

### Ejecución desde línea de comandos

La estructura general es:

```bash
python src/features.py <comando> [argumentos]
```

Para consultar los comandos disponibles:

```bash
python src/features.py --help
```

| Comando | Descripción |
|---|---|
| `generar` | Ejecuta los grupos habilitados y genera el dataset final. |
| `resumen` | Muestra los grupos activos y las variables seleccionadas. |
| `validar` | Revisa el dataset final generado. |

**Argumentos disponibles:**

| Comando | Argumentos |
|---|---|
| `generar` | `--entrada`, `--salida`, `--no-guardar` |
| `validar` | `--ruta` |

### Ejemplos de uso

Consultar la configuración antes de generar las variables:

```bash
python src/features.py resumen
```

Generar el dataset con los parámetros definidos en `config.py`:

```bash
python src/features.py generar
```

Especificar una ruta alternativa de salida:

```bash
python src/features.py generar --salida data/processed/features_experimento.parquet
```

Ejecutar sin guardar el resultado:

```bash
python src/features.py generar --no-guardar
```

Validar el dataset generado:

```bash
python src/features.py validar
```

**Flujo recomendado:**

```bash
# 1. Consultar la selección de características
python src/features.py resumen

# 2. Generar el dataset final
python src/features.py generar

# 3. Revisar el resultado
python src/features.py validar
```

El dataset final conserva las columnas originales e incorpora únicamente las características seleccionadas.

---

## 🤖 Modelado y seguimiento de experimentos

El paquete `src/modeling/` entrena un clasificador **1X2** (gana local, empate, gana visitante) que devuelve las tres probabilidades de cada partido. Usa XGBoost como modelo candidato, lo compara contra baselines, valida con un esquema temporal y registra todo en **MLflow**: parámetros, métricas, artefactos, código ejecutado y modelo.

El modelo utiliza únicamente las variables generadas por `features.py`. Cualquier columna del dataset original (goles, tiros, tarjetas, cuotas o el propio resultado `FTR`) queda fuera de las variables de entrada.

### Esquema de validación

La evaluación es siempre cronológica y por temporadas completas. La temporada se identifica por su año de inicio (`2025` = 2025-26).

| Conjunto | Temporadas | Uso |
|---|---|---|
| Excluida | 2016 | Arranque en frío de Elo, EMA y H2H. |
| Desarrollo (*pool*) | 2017-2024 | Validación *walk-forward*, búsqueda de hiperparámetros y entrenamiento final. |
| Test | 2025 | Se evalúa una sola vez por candidato; solo se reporta, nunca se usa para decidir. |
| Futuro | 2026 | Temporada en curso; queda fuera del modelo. |

La validación *walk-forward* usa ventana expansiva: cada fold entrena con las temporadas anteriores y valida en la siguiente (entrena 2017-2020 y valida 2021; entrena 2017-2021 y valida 2022; y así hasta 2024). Las variables **no se recalculan por conjunto**: ya se generan en orden cronológico usando solo información previa a cada partido (ver `docs/02_...`), por lo que reiniciarlas por conjunto dejaría el test sin historial.

### Módulos de `src/modeling/`

| Módulo | Responsabilidad |
|---|---|
| `validation.py` | Carga el dataset con features, crea el target desde `FTR`, selecciona las variables de entrada, genera los folds y el manifiesto de datos. |
| `metrics.py` | Log loss, RPS, ROC-AUC, PR-AUC, accuracy, F1, precision y recall, globales y por clase. |
| `baselines.py` | Baselines de referencia: frecuencias de clase (`prior`) y regresión logística con la diferencia de Elo (`elo_logit`). |
| `candidates.py` | Todo el código de entrenamiento de XGBoost: walk-forward, trials y candidato final. |
| `search.py` | Búsqueda de hiperparámetros con grilla u Optuna, con la misma interfaz. |
| `experiments.py` | Orquesta baselines, búsqueda y candidato. |
| `tracking.py` | Registra runs, parámetros, métricas, artefactos, código ejecutado y modelo firmado en MLflow. |
| `registry.py` | Inspección de candidatos y promoción explícita a `champion` o `challenger`. |
| `pyfunc_model.py` | Envoltorio del modelo guardado: devuelve `prob_local`, `prob_empate` y `prob_visitante`. |
| `train.py` | Comandos de línea de comandos para entrenar. |

### Configuración

La sección 9 de `config.py` centraliza el esquema de validación, el target, los hiperparámetros y todos los nombres de MLflow.

| Parámetro | Descripción |
|---|---|
| `PRIMERA_TEMPORADA_MODELO`, `TEMPORADA_TEST`, `MIN_TEMPORADAS_TRAIN` | Temporadas del pool, del test y mínimo de temporadas de entrenamiento del primer fold. |
| `COLUMNA_TARGET`, `MAPA_TARGET` | Columna del resultado (`FTR`) y su codificación (H = 0, D = 1, A = 2). |
| `XGB_LEARNING_RATE`, `XGB_N_ESTIMATORS_MAX` | Tasa de aprendizaje fija y tope de árboles (el número final se elige en validación). |
| `XGB_PARAM_GRID` | Grilla de hiperparámetros para la búsqueda `grid`. |
| `XGB_OPTUNA_SPACE`, `OPTUNA_N_TRIALS`, `OPTUNA_SEED` | Espacio, número de trials y semilla para la búsqueda `optuna`. |
| `XGB_PARAMS_POR_DEFECTO` | Hiperparámetros del candidato cuando no se pasa `--params`. |
| `EXPERIMENT_NAME`, `REGISTERED_MODEL_NAME`, `MODEL_NAME`, `MODEL_FAMILY`, `BASELINE_REFERENCE` | Nombres del experimento, del modelo registrado, del modelo, su familia y el baseline de referencia. |
| `SELECTION_METRIC`, `SELECTION_DIRECTION` | Métrica de validación para elegir y promover (`validation_log_loss`, `min`). |
| `MIN_IMPROVEMENT_METRICA` | Mejora mínima exigida para promover un modelo. |
| `MLFLOW_TRACKING_URI`, `MLFLOW_ARTIFACTS_DIR`, `MODELING_OUTPUT_DIR` | Ubicación de la base y los artefactos de MLflow, y de los resultados locales. |

### Ejecución desde línea de comandos

A diferencia de `dataset.py` y `features.py`, el modelado se ejecuta como módulo desde la raíz del repositorio, porque `src/modeling/` es un paquete:

```bash
python -m src.modeling.train <comando> [argumentos]
python -m src.modeling.registry <comando> [argumentos]
```

| Comando | Descripción |
|---|---|
| `train baselines` | Evalúa los baselines `prior` y `elo_logit` con el mismo walk-forward y test. |
| `train search` | Búsqueda de hiperparámetros (solo con métricas de validación). |
| `train candidate` | Entrena el candidato final, evalúa en test y guarda el modelo en MLflow. |
| `train all` | Ejecuta baselines, búsqueda y candidato con los mejores hiperparámetros. |
| `registry candidates` | Lista los candidatos terminados, ordenados por la métrica de validación. |
| `registry promote` | Vista previa de la promoción; con `--approve` registra el modelo y asigna el alias. |
| `registry status` | Verifica el modelo con alias `champion` y que pueda cargarse. |

**Argumentos disponibles:**

| Comando | Argumentos |
|---|---|
| `train search` | `--method` / `-m` (obligatorio: `grid` u `optuna`), `--n-trials` (solo `optuna`) |
| `train candidate` | `--params` (hiperparámetros en JSON; por defecto `XGB_PARAMS_POR_DEFECTO`) |
| `train all` | `--method` / `-m` (obligatorio), `--n-trials` |
| `registry promote` | `--run-id` y `--reason` (obligatorios), `--approve`, `--alias`, `--force` |

### Ejemplos de uso

Evaluar los baselines, que fijan la referencia que el modelo debe superar:

```bash
python -m src.modeling.train baselines
```

Buscar hiperparámetros con la grilla o con Optuna:

```bash
python -m src.modeling.train search --method grid
python -m src.modeling.train search --method optuna --n-trials 60
```

Entrenar el candidato final con los mejores hiperparámetros encontrados:

```bash
python -m src.modeling.train candidate --params '{"max_depth": 3, "min_child_weight": 20, "subsample": 0.8, "colsample_bytree": 0.7, "reg_lambda": 10.0}'
```

En PowerShell, si las comillas dan problemas, escapa las comillas dobles del JSON o usa `train all`, que no necesita pasar parámetros a mano.

**Flujo recomendado:**

```bash
# 1. Evaluar los baselines
python -m src.modeling.train baselines

# 2. Buscar hiperparámetros
python -m src.modeling.train search --method optuna

# 3. Entrenar el candidato con los mejores hiperparámetros
python -m src.modeling.train candidate --params '<json con best_parameters>'

# 4. Revisar los candidatos y ver la vista previa de la promoción
python -m src.modeling.registry candidates
python -m src.modeling.registry promote --run-id <ID> --reason "<justificación>"

# 5. Registrar el modelo como champion
python -m src.modeling.registry promote --run-id <ID> --reason "<justificación>" --approve
```

### Seguimiento con MLflow

Los experimentos se registran en la base local `mlflow.db`. Para explorarlos, desde la raíz del repositorio:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

La interfaz queda disponible en `http://127.0.0.1:5000`. En el experimento definido por `EXPERIMENT_NAME` se crean tres tipos de runs:

| Run | Contenido |
|---|---|
| `baselines-…` | Un run padre y un hijo por baseline. |
| `xgboost-search-<método>-…` | Un run padre por búsqueda y un hijo por trial (`…-trial-NN`). |
| `xgboost-candidate-…` | Candidato final con métricas de validación y test, artefactos y modelo firmado. |

Cada run guarda la versión de los datos (`data_version`, derivada del hash del dataset de features), el commit de git, el código exacto que se ejecutó y las versiones de las librerías. Las métricas se nombran con el prefijo `validation_` (promedio de los folds) o `test_` (solo reporte).

### Registro y promoción del modelo

La promoción nunca es automática ni usa el test. `registry promote` muestra una vista previa y solo registra el modelo con `--approve`. Para promoverlo a `champion`, el candidato debe:

- ser un run final terminado, con modelo firmado;
- superar al baseline de referencia (`elo_logit`, con la misma `data_version`) por al menos `MIN_IMPROVEMENT_METRICA` en la métrica de validación;
- superar al `champion` vigente por el mismo margen, si ya existe uno.

`--alias challenger` registra la versión sin mover al `champion`, y `--force` omite las dos comparaciones. El estado de git del run (commit y si había cambios sin commit) se registra como dato de auditoría, pero no bloquea la promoción.

### Pruebas

```bash
pytest tests/
```

Las pruebas cubren las métricas, que los folds sean cronológicos y sin solapamiento, y los métodos de búsqueda de hiperparámetros.

### Notas

- Antes de modelar, verifica que el dataset tenga 380 partidos por temporada cerrada y ningún partido duplicado; un error de este tipo contamina las variables de todas las temporadas posteriores.
- Si regeneras las variables (por ejemplo, al activar o desactivar grupos en `FEATURES_CONFIG`), el `data_version` cambia, y los baselines deben volver a ejecutarse para poder promover un modelo.
- Los detalles de métricas, validación, MLflow y solución de problemas están en `docs/03_Documentacion_de_Modelado.md`.

---

## 📚 Documentación

La documentación técnica complementaria se encuentra en `docs/`:

- **Diccionario de variables originales:** descripción de los campos obtenidos durante la extracción de datos.
- **Feature Engineering:** descripción de los seis grupos de características, sus fórmulas y las variables derivadas.
- **Modelado:** esquema de validación, modelos, métricas, seguimiento con MLflow, registro de modelos y solución de problemas.

---

## 🚀 Instalación y configuración

### 1. Clonar el repositorio

```bash
git clone https://github.com/angelanaya271828/Predicciones-Partidos-Futbol
cd Predicciones-Partidos-Futbol
```

### 2. Crear y activar un entorno virtual

En Windows:

```bash
python -m venv venv
venv\Scripts\activate
```

En macOS/Linux:

```bash
python -m venv venv
source venv/bin/activate
```

### 3. Instalar dependencias

```bash
pip install -r requirements.txt
```

### 4. Configurar el proyecto

Revisar `src/config.py` para establecer las rutas, temporadas, parámetros de extracción, opciones de Feature Engineering y la configuración de modelado (sección 9).

El modelado requiere `mlflow`, `xgboost`, `scikit-learn`, `optuna`, `typer`, `pyarrow` y `pytest`, incluidos en `requirements.txt`.

---

## 🔄 Flujo general del proyecto

El proceso de construcción del dataset sigue estas etapas:

1. **Extracción:** construcción del histórico de partidos.
2. **Actualización:** descarga, validación y consolidación de nuevos registros.
3. **Procesamiento:** asignación de jornadas y preparación de los datos.
4. **Feature Engineering:** generación y selección de variables derivadas.
5. **Análisis exploratorio:** evaluación de los datos y características mediante notebooks.
6. **Modelado:** entrenamiento y evaluación de modelos con validación temporal, comparados contra baselines.
7. **Seguimiento y registro:** registro de experimentos en MLflow, selección con métricas de validación y promoción controlada del modelo.

La separación entre extracción, ingeniería de características y modelado permite mantener un flujo modular, reproducible y configurable.