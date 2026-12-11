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
│
├── src/
│   ├── config.py            # Configuración general
│   ├── dataset.py           # Extracción y actualización de datos
│   └── features.py          # Ingeniería de características
│
├── requirements.txt
├── .gitignore
└── README.md
```

**Principales módulos:**

- `config.py`: centraliza rutas, temporadas, parámetros de extracción y configuración de características.
- `dataset.py`: construye y actualiza el histórico de partidos, valida registros y asigna jornadas.
- `features.py`: genera y selecciona variables derivadas para el modelado.
- `notebooks/`: contiene análisis exploratorios y experimentos.
- `docs/`: almacena el diccionario de variables originales y la documentación de Feature Engineering.

Los datasets se almacenan localmente y no forman parte del control de versiones.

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

## 📚 Documentación

La documentación técnica complementaria se encuentra en `docs/`:

- **Diccionario de variables originales:** descripción de los campos obtenidos durante la extracción de datos.
- **Feature Engineering:** descripción de los seis grupos de características, sus fórmulas y las variables derivadas.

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

Revisar `src/config.py` para establecer las rutas, temporadas, parámetros de extracción y opciones de Feature Engineering.

---

## 🔄 Flujo general del proyecto

El proceso de construcción del dataset sigue estas etapas:

1. **Extracción:** construcción del histórico de partidos.
2. **Actualización:** descarga, validación y consolidación de nuevos registros.
3. **Procesamiento:** asignación de jornadas y preparación de los datos.
4. **Feature Engineering:** generación y selección de variables derivadas.
5. **Análisis exploratorio:** evaluación de los datos y características mediante notebooks.
6. **Modelado:** entrenamiento y evaluación de modelos predictivos.

La separación entre extracción, ingeniería de características y modelado permite mantener un flujo modular, reproducible y configurable.
