# Modelado y seguimiento de experimentos

## 1. Introducción

Este documento describe cómo se utilizan las variables derivadas de Feature Engineering (documento `02_…`) para entrenar, evaluar, registrar y promover modelos de predicción de resultados de LaLiga.

El problema se plantea como una **clasificación de tres clases** (1X2):

| Clase | Código | Descripción |
|---|---:|---|
| Local | 0 | Gana el equipo local (`FTR = H`). |
| Empate | 1 | Empatan (`FTR = D`). |
| Visitante | 2 | Gana el equipo visitante (`FTR = A`). |

El modelo no devuelve únicamente una clase: devuelve las tres probabilidades de cada partido. Por esta razón, la calidad de las probabilidades (log loss, RPS) tiene prioridad sobre las métricas que dependen de la clase predicha (accuracy, F1).

El flujo completo se organiza en cinco etapas:

1. **Datos:** carga del dataset con variables, creación del target y selección de las variables de entrada.
2. **Validación:** división cronológica por temporadas con validación *walk-forward*.
3. **Entrenamiento:** baselines, búsqueda de hiperparámetros y candidato final con XGBoost.
4. **Seguimiento:** registro de parámetros, métricas, artefactos, código y modelo en MLflow.
5. **Registro y promoción:** selección auditada del modelo con alias `champion` o `challenger`.

### 1.1. Consideraciones generales

Para que los resultados sean comparables y no estén contaminados por información futura, el modelado respeta las siguientes reglas:

- Las variables de entrada son exclusivamente las generadas por `features.py`. Las columnas del dataset original (goles, tiros, tarjetas, cuotas, `FTR`) nunca forman parte de la entrada.
- La división de los datos es cronológica y por temporadas completas. No se utilizan divisiones aleatorias.
- Las variables **no se recalculan por conjunto**. Ya se construyen en orden cronológico con información anterior a cada partido (sección 9 del documento `02_…`).
- Los hiperparámetros, el número de árboles y la selección del modelo se deciden **solo con métricas de validación**.
- El conjunto de test se evalúa una sola vez por candidato, con el modelo final, y se registra únicamente como reporte.
- Todo modelo debe superar a un baseline de referencia antes de poder promoverse.

### 1.2. Notación

| Símbolo | Descripción |
|---|---|
| $t$ | Partido que se desea predecir. |
| $N$ | Número de partidos evaluados. |
| $K$ | Número de clases ($K=3$). |
| $o_{t,k}$ | Indicador de la clase real: 1 si el partido $t$ pertenece a la clase $k$ y 0 en otro caso. |
| $p_{t,k}$ | Probabilidad predicha para la clase $k$ en el partido $t$. |
| $\hat{y}_t$ | Clase predicha: $\arg\max_k p_{t,k}$. |
| $F$ | Número de folds de validación. |
| $L_f(m)$ | Log loss del fold $f$ usando los primeros $m$ árboles. |
| $\delta$ | Mejora mínima exigida para promover un modelo (`MIN_IMPROVEMENT_METRICA`). |

---

# 2. Datos de entrada

## 2.1. Dataset

El modelo lee el dataset generado por `features.py` (`PROCESSED_FEATURES_DATASET_PATH`). Se conservan únicamente los partidos con resultado (`FTR` disponible) y se crea el target:

| Valor de `FTR` | Target |
|---|---:|
| `H` | 0 |
| `D` | 1 |
| `A` | 2 |

Si `FTR` contiene un valor distinto de `H`, `D` o `A`, el proceso se detiene.

## 2.2. Selección de variables de entrada

Las variables de entrada son las columnas del dataset procesado que **no existen** en el dataset original (`DATASET_PATH`). Esta regla tiene dos ventajas:

- Excluye de forma automática cualquier columna del propio partido (goles, tiros, tarjetas, cuotas, `FTR`), sin importar cómo se llame.
- No depende de listas manuales de columnas: si se activan o desactivan grupos en `FEATURES_CONFIG`, el modelo usa lo que se generó.

Además, solo se conservan columnas numéricas o booleanas. Se verifica que `FTHG`, `FTAG`, `FTR` y `target` no formen parte de la entrada, y que exista al menos una variable.

Las variables de entrada pertenecen a los seis grupos del documento `02_…`:

| Grupo | Ejemplos de variables |
|---|---|
| Rendimiento reciente | `home_points_avg_last_5`, `away_goals_for_avg_last_5` |
| Rendimiento por temporada | Puntos, goles y promedios acumulados de la temporada. |
| EMA | Tendencias ponderadas del rendimiento reciente. |
| Fortaleza ofensiva y defensiva | `home_attack_strength`, `away_attack_strength` |
| Head-to-Head | `h2h_win_rate`, `h2h_points_avg`, `h2h_goal_difference_avg` |
| Elo | `elo_rating_difference`, `elo_home_expected_score` |

Las variables se convierten a `float64` antes de entrenar. Los valores faltantes (por ejemplo, en las primeras jornadas de una temporada) no se imputan: XGBoost los maneja de forma nativa.

## 2.3. Número de variables y versión de los datos

El número de variables depende de la configuración de `FEATURES_CONFIG` y de los parámetros de cada grupo; no es un valor fijo. Cada run de MLflow registra:

- `n_features`: número de variables de entrada.
- `data_version`: primeros 12 caracteres del hash SHA-256 del dataset de features.
- `data_sha256`, `data_rows`, `data_rows_pool` y `data_rows_test`.

Cuando se regeneran las variables, el hash cambia y, con él, el `data_version`. Esto permite saber con qué versión de los datos se entrenó cada modelo y comparar experimentos de Feature Engineering (sección 11.2).

## 2.4. Validaciones previas al modelado

Antes de entrenar, el dataset debe cumplir:

| Validación | Criterio |
|---|---|
| Partidos por temporada cerrada | 380 partidos. |
| Duplicados | Ningún partido repetido por fecha, equipo local y equipo visitante. |
| Fechas | Cada temporada debe estar entre agosto de su año de inicio y julio del siguiente. |

```python
import pandas as pd
from src import config

df = pd.read_parquet(config.DATASET_PATH)

assert not df.duplicated(["date", "home_team", "away_team"]).any()

conteo = df.groupby("season").size()
print(conteo)
assert (conteo[conteo.index < 2026] == 380).all()

print(df.groupby("season")["date"].agg(["min", "max"]))
```

Un error en estas validaciones contamina el modelado. En una versión anterior del dataset, una temporada completa apareció duplicada con dos etiquetas distintas: el modelo memorizó los partidos repetidos y una de las validaciones mostró una accuracy cercana al 83 %, un valor imposible en fútbol. Además, el historial duplicado alteró Elo, H2H y las ventanas móviles de las temporadas posteriores. Una accuracy muy alta es una señal para revisar los datos, no un resultado del modelo.

---

# 3. Esquema de validación

## 3.1. Conjuntos

Las temporadas se identifican por su año de inicio (`2025` representa la temporada 2025-26).

| Conjunto | Temporadas | Uso |
|---|---|---|
| Excluida | 2016 | Arranque en frío de Elo, EMA y H2H: las variables aún no son informativas. |
| Desarrollo (*pool*) | 2017-2024 | Validación, búsqueda de hiperparámetros y entrenamiento final. |
| Test | 2025 | Reporte final, evaluado una sola vez por candidato. |
| Futuro | 2026 | Temporada en curso; no se usa para modelar. |

Los límites se controlan con `PRIMERA_TEMPORADA_MODELO`, `TEMPORADA_TEST` y `MIN_TEMPORADAS_TRAIN`.

## 3.2. Validación walk-forward

Se utiliza una ventana expansiva por temporadas. Con `MIN_TEMPORADAS_TRAIN = 4`, los folds son:

| Fold | Entrenamiento | Validación |
|---:|---|---|
| 1 | 2017-2020 | 2021 |
| 2 | 2017-2021 | 2022 |
| 3 | 2017-2022 | 2023 |
| 4 | 2017-2023 | 2024 |

En cada fold, el entrenamiento contiene únicamente temporadas anteriores a la de validación. Las métricas de validación que se reportan son el **promedio de los folds**, y las métricas de cada fold se registran por separado usando la temporada validada como paso (*step*).

## 3.3. Por qué no se reinicia el procesamiento por conjunto

Las variables de cada partido solo usan información de partidos anteriores (documento `02_…`, sección 9). Por eso se calculan una vez sobre todo el histórico y después se divide por temporadas.

Reiniciar el procesamiento dentro de cada conjunto sería incorrecto:

- En test, Elo comenzaría en 1500, el H2H estaría vacío y las medias móviles no tendrían historial.
- Esa situación no existe al predecir una jornada real, donde siempre se dispone de todo el historial previo.

La fuente de *data leakage* no es el orden de la división, sino el cálculo de las variables; por eso se comprobó con una prueba de truncamiento: las variables de los partidos anteriores a una fecha de corte son idénticas aunque el pipeline no vea ningún dato posterior.

---

# 4. Modelo candidato: XGBoost

## 4.1. Descripción

El candidato es un `XGBClassifier` con objetivo `multi:softprob`, que produce una probabilidad por clase:

$$
p_{t,k} = \frac{e^{s_{t,k}}}{\sum_{j=1}^{3} e^{s_{t,j}}}
$$

Donde $s_{t,k}$ es la puntuación acumulada de los árboles para la clase $k$.

## 4.2. Parámetros

| Parámetro | Valor | Descripción |
|---|---|---|
| `learning_rate` | 0.03 (`XGB_LEARNING_RATE`) | Tasa de aprendizaje fija. |
| `n_estimators` (tope) | 1000 (`XGB_N_ESTIMATORS_MAX`) | Máximo de árboles; el número final se elige en validación. |
| `tree_method` | `hist` | Método de construcción de árboles. |
| `random_state` | `RANDOM_STATE` | Semilla de reproducibilidad. |
| `max_depth`, `min_child_weight`, `subsample`, `colsample_bytree`, `reg_lambda` | Búsqueda | Hiperparámetros que se buscan (sección 6). |

## 4.3. Selección del número de árboles

En cada fold se entrena un modelo con el tope de árboles y se registra la curva de log loss de validación $L_f(m)$ para $m = 1, \dots, 1000$. Se promedian las curvas de todos los folds y se elige el número de árboles que minimiza ese promedio:

$$
\bar{L}(m) = \frac{1}{F}\sum_{f=1}^{F} L_f(m)
\qquad
m^{*} = \arg\min_{m} \bar{L}(m)
$$

Las métricas por fold se calculan con $m^{*}$ árboles sin reentrenar. Promediar las curvas evita ajustar el número de árboles a un único fold.

## 4.4. Candidato final

Con los hiperparámetros elegidos, el candidato final:

1. Ejecuta el walk-forward para obtener las métricas de validación y $m^{*}$.
2. Se reentrena con todo el pool (2017-2024) usando $m^{*}$ árboles.
3. Se evalúa una sola vez en el test (2025).

---

# 5. Baselines

Los baselines se evalúan con los mismos folds y el mismo test que el candidato. Fijan la referencia que el candidato debe superar.

| Baseline | Descripción |
|---|---|
| `prior` | Predice siempre las frecuencias de clase observadas en el entrenamiento. |
| `elo_logit` | Regresión logística multinomial que usa únicamente `elo_rating_difference`. |

Para `prior`, la probabilidad de la clase $k$ es:

$$
p_k = \frac{n_k}{n}
$$

Donde $n_k$ es el número de partidos de entrenamiento de la clase $k$.

Para `elo_logit`, con $D_t$ igual a la diferencia de rating Elo (`elo_rating_difference`):

$$
p_{t,k} = \frac{e^{\beta_{0,k}+\beta_{1,k}D_t}}{\sum_{j=1}^{3} e^{\beta_{0,j}+\beta_{1,j}D_t}}
$$

`elo_logit` es la referencia principal (`BASELINE_REFERENCE`): si las demás variables no mejoran a un modelo con una sola variable de fortaleza, no aportan información adicional.

---

# 6. Búsqueda de hiperparámetros

`train search` exige elegir el método con `--method`. Ambos métodos usan la misma métrica de selección, calculada con el walk-forward de validación; el test no interviene.

## 6.1. Grilla (`grid`)

Evalúa todas las combinaciones de `XGB_PARAM_GRID`:

| Parámetro | Valores |
|---|---|
| `max_depth` | 2, 3, 4 |
| `min_child_weight` | 5, 20 |
| `subsample` | 0.8 |
| `colsample_bytree` | 0.7 |
| `reg_lambda` | 1.0, 10.0 |

Son 12 combinaciones. La grilla es reproducible y fácil de auditar, pero solo explora los valores indicados.

## 6.2. Optuna (`optuna`)

Realiza una búsqueda bayesiana con el sampler TPE y semilla fija (`OPTUNA_SEED`), por lo que es reproducible. El espacio se define en `XGB_OPTUNA_SPACE` y amplía a la grilla:

| Parámetro | Tipo | Rango | Escala |
|---|---|---|---|
| `max_depth` | Entero | 1 a 6 | Lineal |
| `min_child_weight` | Entero | 1 a 50 | Logarítmica |
| `subsample` | Real | 0.5 a 1.0 | Lineal |
| `colsample_bytree` | Real | 0.3 a 1.0 | Lineal |
| `reg_lambda` | Real | 0.1 a 50 | Logarítmica |

El número de trials es `OPTUNA_N_TRIALS` (40 por defecto) y puede cambiarse con `--n-trials`. Al finalizar se guardan el historial de trials (`optuna_trials.csv`) y, si hay suficientes trials, la importancia de cada hiperparámetro.

## 6.3. Consideraciones

- Cada temporada de validación tiene aproximadamente 380 partidos, por lo que diferencias muy pequeñas en la métrica son ruido. Una configuración que gana por una milésima no debe considerarse mejor de forma real.
- Una búsqueda más extensa (Optuna con muchos trials) también tiene más oportunidad de ajustarse al ruido de la validación. Si el mejor trial apenas supera a los demás, conviene preferir la configuración más simple.
- Si el mejor trial queda en el borde del espacio (por ejemplo, `max_depth` en su valor mínimo), el espacio puede ampliarse en esa dirección.

---

# 7. Métricas

Todas las métricas se calculan con las probabilidades $p_{t,k}$ normalizadas para que cada fila sume 1.

## 7.1. Métricas de probabilidad

**Log loss** penaliza con severidad las predicciones seguras que resultan equivocadas. Es la métrica de selección por defecto.

$$
LogLoss = -\frac{1}{N}\sum_{t=1}^{N}\sum_{k=1}^{3} o_{t,k}\,\log p_{t,k}
$$

**RPS (*Ranked Probability Score*)** considera que los resultados están ordenados (Local < Empate < Visitante), por lo que un error entre clases no adyacentes pesa más:

$$
RPS = \frac{1}{N}\sum_{t=1}^{N}\frac{1}{2}\sum_{k=1}^{2}
\left(\sum_{j=1}^{k}p_{t,j}-\sum_{j=1}^{k}o_{t,j}\right)^{2}
$$

Valores menores indican mejores probabilidades en ambas métricas.

## 7.2. Métricas de ordenamiento

**ROC-AUC (macro, uno contra el resto).** Para cada clase se calcula el área bajo la curva ROC usando $p_{t,k}$ como puntuación, y se promedian las tres:

$$
ROCAUC_{macro} = \frac{1}{3}\sum_{k=1}^{3} AUC_k
$$

**PR-AUC (macro).** Promedio, entre clases, de la precisión promedio (*average precision*) de cada clase contra el resto. Su valor de referencia depende de la proporción de cada clase, no de 0.5.

Ambas métricas evalúan si el modelo ordena bien los partidos, pero no si las probabilidades están bien calibradas.

## 7.3. Métricas de clasificación

Usan la clase predicha $\hat{y}_t = \arg\max_k p_{t,k}$:

$$
Accuracy = \frac{1}{N}\sum_{t=1}^{N} I(\hat{y}_t = y_t)
$$

Para cada clase $k$:

$$
Precision_k = \frac{TP_k}{TP_k+FP_k}
\qquad
Recall_k = \frac{TP_k}{TP_k+FN_k}
\qquad
F1_k = \frac{2\,Precision_k\,Recall_k}{Precision_k+Recall_k}
$$

Las métricas globales de `precision`, `recall` y `f1` son el promedio macro de las tres clases. Cuando una clase no tiene predicciones, su precisión se toma como 0.

## 7.4. Nomenclatura en MLflow

| Prefijo | Significado |
|---|---|
| `validation_` | Promedio de las métricas de los folds de validación. |
| `test_` | Métrica en el test (solo reporte). |
| `fold_validation_` | Métrica de un fold; el paso (*step*) es la temporada validada. |
| `test_<métrica>_<clase>` | Métrica del test desglosada por clase (`local`, `empate`, `visitante`). |

Métricas disponibles: `log_loss`, `rps`, `accuracy`, `roc_auc`, `pr_auc`, `f1`, `precision` y `recall`. El Brier Score recomendado en el documento `02_…` (sección 9.4) no está implementado en esta versión.

## 7.5. Valores de referencia

Los siguientes rangos son orientativos para una sola liga, sin cuotas de casas de apuestas, y dependen de la muestra evaluada:

| Métrica | Baseline de frecuencias | Modelo razonable | Muy bueno |
|---|---|---|---|
| Accuracy | 44-46 % | 50-53 % | 53-56 % |
| Log loss | ~1.07 | 1.00-1.03 | 0.96-1.00 |
| RPS | 0.22-0.23 | 0.20-0.21 | 0.19-0.20 |
| ROC-AUC (macro) | 0.50 | 0.60-0.65 | 0.65-0.68 |
| PR-AUC (macro) | ~0.33 | 0.38-0.42 | 0.42-0.46 |

Interpretación:

- La clase **Empate** es la más difícil: su ROC-AUC difícilmente supera 0.55-0.60 y su recall suele ser bajo, lo cual reduce los promedios macro de `f1`, `precision` y `recall`.
- Una accuracy sostenida sobre 58-60 % o un log loss por debajo de 0.95 en un solo conjunto de partidos es una señal de revisión de *data leakage* o de errores en los datos.
- Con ~380 partidos por temporada, el error estándar de la accuracy es de aproximadamente ±2.5 puntos.

---

# 8. Seguimiento con MLflow

## 8.1. Almacenamiento

| Elemento | Ubicación |
|---|---|
| Base de datos de MLflow | `mlflow.db` (`MLFLOW_TRACKING_URI`, SQLite relativo a la raíz). |
| Artefactos de MLflow | `mlartifacts/` (`MLFLOW_ARTIFACTS_DIR`). |
| Resultados locales por run | `reports/modelado/<run_id>/` (`MODELING_OUTPUT_DIR`). |

Todos los comandos deben ejecutarse desde la raíz del repositorio, porque la URI de SQLite es relativa.

## 8.2. Estructura de runs

Existe un único experimento (`EXPERIMENT_NAME`) con tres tipos de runs:

| Tipo | Nombre | Etiqueta `stage_of_work` | Contenido |
|---|---|---|---|
| Baselines | `baselines-2017-2025` y un hijo `<baseline>-baseline` | `baseline` | Métricas de `prior` y `elo_logit`. |
| Búsqueda | `xgboost-search-<método>-2017-2025` y un hijo `…-trial-NN` por trial | `search` | Métricas de validación de cada combinación. |
| Candidato | `xgboost-candidate-2017-2025` | `candidate` | Validación, test, artefactos y modelo firmado. |

## 8.3. Etiquetas y parámetros

| Etiqueta | Descripción |
|---|---|
| `data_version` | Versión de los datos (hash del dataset de features). |
| `git_commit` | Commit de git en el momento de la ejecución. |
| `git_worktree_dirty` | `true` si había cambios sin commit. |
| `source_tree_sha256` | Hash del código ejecutado. |
| `environment_lock_sha256` | Hash del archivo de dependencias. |
| `model_family` | Familia del modelo (`xgboost`, `prior`, `elo_logit`). |
| `search_method`, `trial_index` | Método de búsqueda y número de trial. |
| `candidate_model_uri` | Ubicación del modelo guardado. |

Además se registran los parámetros de los datos (`data_rows`, `n_features`, `n_folds`, `temporadas`), las versiones de las librerías, los hiperparámetros y el número de árboles elegido (`n_estimators`).

## 8.4. Artefactos

| Run | Artefactos |
|---|---|
| Runs padre y candidato | `reproducibilidad/codigo_ejecutado.zip` (código exacto de la ejecución) y `manifiesto_datos.json`. |
| Baselines | `metricas_baseline.json`, `resumen_experimento.json`. |
| Búsqueda | `resumen_busqueda.json`; con Optuna, `optuna_trials.csv` y `optuna_importancia_parametros.json`. |
| Trial | `curva_validacion.csv`, `validacion_por_fold.json`. |
| Candidato | Los de trial más `importancia_variables.csv`, `test_por_clase.json`, `features.json` y `folds.json`. |

## 8.5. Modelo guardado

El candidato se guarda como modelo `pyfunc` con firma:

| Elemento | Descripción |
|---|---|
| Entrada | Las variables de `features.json`, como `float64`. |
| Salida | Tres columnas: `prob_local`, `prob_empate`, `prob_visitante`. |

Se usa un envoltorio propio porque el modelo `pyfunc` estándar de XGBoost devuelve solo la clase predicha, y aquí interesan las tres probabilidades.

---

# 9. Registro y promoción del modelo

## 9.1. Principios

- La selección usa únicamente la métrica de validación definida en `SELECTION_METRIC` (por defecto `validation_log_loss`, dirección `min`). Nunca se selecciona por test.
- Un modelo no se registra sin una vista previa: `registry promote` solo muestra la información y no modifica el registro hasta usar `--approve`.
- Toda promoción requiere una justificación escrita (`--reason`, al menos 12 caracteres).

## 9.2. Condiciones para promover

Para asignar el alias `champion`, el candidato debe cumplir:

1. Ser un run final del tipo `candidate`, terminado y con modelo firmado.
2. Tener las etiquetas requeridas (`git_commit`, `data_version`, `model_family`).
3. Superar al baseline de referencia con la misma `data_version`:

$$
\Delta_{baseline} = L_{baseline} - L_{candidato} \geq \delta
$$

4. Superar al `champion` vigente, si existe:

$$
\Delta_{champion} = L_{champion} - L_{candidato} \geq \delta
$$

Donde $\delta$ es `MIN_IMPROVEMENT_METRICA` (0.003 por defecto, pensado para log loss; otra métrica requiere otra escala). Para métricas donde mayor es mejor (`SELECTION_DIRECTION = "max"`) la diferencia se invierte.

## 9.3. Alias y opciones

| Opción | Efecto |
|---|---|
| (sin `--approve`) | Vista previa; no modifica el registro. |
| `--approve` | Registra una nueva versión, verifica que se pueda cargar y tenga firma, y asigna el alias. |
| `--alias challenger` | Registra la versión sin mover al `champion`. |
| `--force` | Omite las comparaciones con el baseline y con el `champion`. |

El estado de git del run se registra como dato de auditoría, pero no bloquea la promoción.

## 9.4. Información que queda en el registro

Cada versión registrada guarda como etiquetas: run de origen, commit, `git_worktree_dirty`, `data_version`, hash del código y del entorno, familia del modelo, métrica y valor de selección, y el baseline de comparación. La descripción de la versión incluye la justificación.

---

# 10. Estructura del código

| Módulo | Función | Depende de |
|---|---|---|
| `validation.py` | Datos, target, variables de entrada, folds y manifiesto. | `config` |
| `metrics.py` | Cálculo de métricas globales y por clase. | `config` |
| `baselines.py` | Baselines `prior` y `elo_logit`. | `candidates`, `metrics`, `validation` |
| `candidates.py` | Walk-forward, trials y candidato XGBoost. | `metrics`, `validation` |
| `search.py` | Estrategias de búsqueda (`grid`, `optuna`). | `config` |
| `tracking.py` | Registro en MLflow. | `config`, `validation` |
| `experiments.py` | Orquesta baselines, búsqueda y candidato. | Todos los anteriores |
| `registry.py` | Inspección y promoción. | `config` |
| `pyfunc_model.py` | Envoltorio del modelo guardado. | (autocontenido) |
| `train.py` | Comandos de entrenamiento. | `experiments`, `tracking`, `validation` |

El código de entrenamiento (`candidates.py`, `baselines.py`) no conoce MLflow: devuelve un resultado común con métricas, parámetros y artefactos, y `tracking.py` se encarga de registrarlo. Esta separación permite agregar otros candidatos (por ejemplo, otro tipo de modelo) sin modificar el registro.

---

# 11. Flujo de trabajo

## 11.1. Entrenar y promover un modelo

```bash
python -m src.modeling.train baselines
python -m src.modeling.train search --method optuna
python -m src.modeling.train candidate --params '<json con best_parameters>'
python -m src.modeling.registry candidates
python -m src.modeling.registry promote --run-id <ID> --reason "<justificación>"
python -m src.modeling.registry promote --run-id <ID> --reason "<justificación>" --approve
```

Cada vez que se regeneran las variables o se corrige el dataset cambia el `data_version`; en ese caso hay que volver a ejecutar los baselines antes de promover un modelo.

## 11.2. Evaluar grupos de variables

El documento `02_…` (sección 9.4) recomienda comparar modelos con distintas combinaciones de grupos. Con esta estructura se hace así:

1. Activar o desactivar grupos en `FEATURES_CONFIG` (`config.py`).
2. Regenerar el dataset: `python src/features.py generar`.
3. Ejecutar `train baselines` y `train candidate` (o `search`).
4. Comparar en MLflow los runs por `data_version` y por `validation_log_loss`.

Para evitar sesgo, se recomienda mantener los hiperparámetros fijos al comparar combinaciones de grupos, y repetir la búsqueda solo para la combinación final.

## 11.3. Pruebas automáticas

```bash
pytest tests/
```

Las pruebas verifican que los folds sean cronológicos y no se solapen, que las métricas den los valores esperados en casos conocidos (predicción perfecta), que la grilla recorra todas las combinaciones y termine, que `--n-trials` no se acepte con la grilla, y que Optuna respete los rangos del espacio de búsqueda.

---

# 12. Solución de problemas

| Problema | Causa | Solución |
|---|---|---|
| `The experiment N must be in the 'active' state. Current state is deleted` | El experimento se borró desde la interfaz de MLflow (borrado lógico) y su nombre no puede reutilizarse. | Eliminarlo definitivamente: definir `MLFLOW_TRACKING_URI` y ejecutar `mlflow gc --backend-store-uri sqlite:///mlflow.db`; o restaurarlo con `mlflow experiments restore --experiment-id <ID>`; o cambiar `EXPERIMENT_NAME`. |
| `Tracking URL is not set` al ejecutar `mlflow gc` | Esa versión de MLflow exige definir la URI. | En PowerShell: `$env:MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"` antes de ejecutar el comando. |
| La interfaz de MLflow aparece vacía | Se lanzó desde otra carpeta y la URI relativa apunta a otra base. | Ejecutar `mlflow ui --backend-store-uri sqlite:///mlflow.db` desde la raíz del repositorio. |
| `No hay baseline elo_logit con la misma data_version` | Cambiaron los datos y los baselines no se actualizaron. | Ejecutar `train baselines`. |
| `El candidato no supera al baseline` | La mejora es menor que `MIN_IMPROVEMENT_METRICA`. | Revisar si la mejora es real; `--force` solo si se acepta registrar el modelo sin ese margen. |
| Accuracy muy alta en un fold | Posible duplicado o fuga de información en los datos. | Aplicar las validaciones de la sección 2.4. |
| `Falta optuna` | La dependencia no está instalada. | `pip install optuna`. |

---

# 13. Alcance y limitaciones

- Cada temporada tiene ~380 partidos; las métricas de un fold tienen un error considerable y las diferencias pequeñas entre modelos o hiperparámetros no son concluyentes.
- El empate es una clase difícil de predecir; por eso las métricas macro basadas en la clase predicha (`f1`, `precision`, `recall`) son bajas incluso en un buen modelo. Se recomienda analizar el desglose por clase.
- Las probabilidades no se calibran de forma explícita; ROC-AUC y PR-AUC no detectan una mala calibración, pero log loss y RPS sí.
- El test es una sola temporada y se usa en cada ejecución del candidato; repetir el candidato muchas veces y elegir por test invalidaría su papel. Por eso la selección y la promoción usan solo validación.
- El modelo final se entrena con 2017-2024 y se evalúa en 2025; antes de usarlo para predecir una temporada en curso conviene reentrenarlo incluyendo las temporadas más recientes.
- La calidad del modelo depende de la calidad de los datos y de las variables descritas en el documento `02_…`, incluidas sus limitaciones (primeras jornadas con poca información, valores faltantes y fechas de partidos aplazados).
- El proyecto no incluye cuotas de casas de apuestas, por lo que los rangos de referencia no son comparables con modelos que las utilicen.