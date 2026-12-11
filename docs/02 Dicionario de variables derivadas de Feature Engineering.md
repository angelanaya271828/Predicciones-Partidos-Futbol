# Ingeniería de características

## 1. Introducción

La ingeniería de características tiene como objetivo transformar los datos históricos de los partidos en variables que representen el rendimiento, la evolución y la fortaleza competitiva de los equipos.

En este proyecto, las variables derivadas se construyen desde la perspectiva de cada equipo, distinguiendo entre el equipo local (`home`) y el equipo visitante (`away`).

Las características se organizan en seis grupos:

1. **Rendimiento reciente:** estadísticas de los últimos partidos disputados por cada equipo.
2. **Rendimiento acumulado por temporada:** estadísticas acumuladas durante la temporada actual.
3. **Tendencias mediante medias móviles exponenciales (EMA):** evolución ponderada del rendimiento reciente.
4. **Fortaleza ofensiva y defensiva:** desempeño de cada equipo en relación con los promedios de la liga.
5. **Enfrentamientos directos (Head-to-Head):** comportamiento histórico de los equipos cuando se enfrentan entre sí.
6. **Rating Elo:** estimación dinámica de la fortaleza relativa de cada equipo.

### 1.1. Consideraciones generales

Las características se calculan utilizando exclusivamente información que estaría disponible antes del partido que se desea predecir.

Para evitar *data leakage*, se consideran las siguientes reglas:

- El partido objetivo nunca se incorpora a su propio historial.
- Los resultados utilizados deben corresponder a encuentros que ya se hayan disputado.
- Para predicciones de una jornada completa, se excluyen todos los partidos pertenecientes a la jornada objetivo, independientemente de su fecha individual.
- Las estadísticas acumuladas se calculan por competición, temporada y equipo, salvo aquellas familias que explícitamente utilizan información histórica de temporadas anteriores.
- Cuando una característica depende de la localía, se distingue entre el rendimiento general y el rendimiento específico como local o visitante.
- La ausencia de información histórica suficiente debe representarse mediante valores faltantes cuando corresponda, en lugar de asumir automáticamente que el rendimiento es cero.

### 1.2. Notación

| Símbolo | Descripción |
|---|---|
| $H$ | Equipo local (*home*). |
| $A$ | Equipo visitante (*away*). |
| $t$ | Partido que se desea predecir. |
| $i$ | Partido histórico. |
| $N$ | Número de partidos considerados. |
| $GF$ | Goles a favor. |
| $GC$ | Goles en contra. |
| $PTS$ | Puntos obtenidos. |
| $GD$ | Diferencia de goles. |
| $I(\cdot)$ | Función indicadora: 1 si se cumple la condición y 0 en caso contrario. |

---

# 2. Grupo 1: Rendimiento reciente

## 2.1. Descripción

Este grupo contiene características que resumen el comportamiento de cada equipo durante sus últimos partidos disputados.

Se utilizan ventanas móviles (*rolling windows*) para calcular promedios de distintas métricas sobre los últimos $N$ encuentros.

Las ventanas configuradas inicialmente son:

- Últimos 3 partidos.
- Últimos 5 partidos.

Además, se generan características considerando el rendimiento general del equipo y, opcionalmente, su desempeño específico según la localía.

## 2.2. Métricas utilizadas

| Métrica base | Descripción |
|---|---|
| `points` | Puntos obtenidos: 3 por victoria, 1 por empate y 0 por derrota. |
| `win` | Indicador de victoria: 1 si ganó y 0 en otro caso. |
| `draw` | Indicador de empate: 1 si empató y 0 en otro caso. |
| `loss` | Indicador de derrota: 1 si perdió y 0 en otro caso. |
| `goals_for` | Goles anotados por el equipo. |
| `goals_against` | Goles recibidos por el equipo. |
| `goal_difference` | Diferencia entre goles a favor y goles en contra. |
| `clean_sheet` | Indicador de portería imbatida: 1 si no recibió goles y 0 en otro caso. |
| `shots_for` | Número de remates realizados. |
| `shots_on_target_for` | Número de remates a puerta realizados. |
| `corners_for` | Número de tiros de esquina obtenidos. |
| `yellow_cards_for` | Número de tarjetas amarillas recibidas. |
| `red_cards_for` | Número de tarjetas rojas recibidas. |
| `fouls_for` | Número de faltas cometidas. |
| `xg_for` | Goles esperados (*Expected Goals*) generados, cuando están disponibles. |

## 2.3. Fórmulas principales

El promedio móvil de una métrica $X$ sobre los últimos $N$ partidos se calcula como:

$$
RollingMean_{N,t} =
\frac{1}{N}
\sum_{j=1}^{N} X_{t-j}
$$

Esta expresión supone que existen $N$ observaciones válidas. Cuando hay menos partidos disponibles, se utiliza el número real de observaciones válidas, de acuerdo con el parámetro `min_periods`.

De forma más general:

$$
RollingMean_{N,t} =
\frac{
\sum_{j=1}^{N} I(X_{t-j}\text{ disponible})X_{t-j}
}{
\sum_{j=1}^{N} I(X_{t-j}\text{ disponible})
}
$$

La cantidad de partidos disponibles en la ventana es:

$$
Matches_{N,t} =
\sum_{j=1}^{N} I(PTS_{t-j}\text{ disponible})
$$

## 2.4. Variables generadas

La nomenclatura general es:

`{equipo}_{metrica}_avg_last_{N}`

Donde:

- `{equipo}` puede ser `home` o `away`.
- `{metrica}` corresponde a una de las métricas disponibles.
- `{N}` representa el tamaño de la ventana.

Ejemplos:

| Variable | Descripción |
|---|---|
| `home_points_avg_last_3` | Promedio de puntos del local en sus últimos 3 partidos. |
| `home_points_avg_last_5` | Promedio de puntos del local en sus últimos 5 partidos. |
| `away_points_avg_last_3` | Promedio de puntos del visitante en sus últimos 3 partidos. |
| `away_points_avg_last_5` | Promedio de puntos del visitante en sus últimos 5 partidos. |
| `home_win_avg_last_N` | Proporción de victorias del local en los últimos N partidos. |
| `away_win_avg_last_N` | Proporción de victorias del visitante en los últimos N partidos. |
| `home_draw_avg_last_N` | Proporción de empates del local. |
| `away_draw_avg_last_N` | Proporción de empates del visitante. |
| `home_loss_avg_last_N` | Proporción de derrotas del local. |
| `away_loss_avg_last_N` | Proporción de derrotas del visitante. |
| `home_goals_for_avg_last_N` | Promedio de goles anotados por el local. |
| `away_goals_for_avg_last_N` | Promedio de goles anotados por el visitante. |
| `home_goals_against_avg_last_N` | Promedio de goles recibidos por el local. |
| `away_goals_against_avg_last_N` | Promedio de goles recibidos por el visitante. |
| `home_goal_difference_avg_last_N` | Promedio de diferencia de goles del local. |
| `away_goal_difference_avg_last_N` | Promedio de diferencia de goles del visitante. |
| `home_clean_sheet_avg_last_N` | Proporción de partidos sin recibir goles del local. |
| `away_clean_sheet_avg_last_N` | Proporción de partidos sin recibir goles del visitante. |
| `home_matches_last_N` | Número de partidos disponibles en la ventana del local. |
| `away_matches_last_N` | Número de partidos disponibles en la ventana del visitante. |

Las mismas reglas de nomenclatura se aplican a las métricas de remates, remates a puerta, tiros de esquina, tarjetas, faltas y goles esperados.

### Variables de rendimiento según localía

Cuando `incluir_localia=True`, se generan características adicionales utilizando exclusivamente los partidos anteriores disputados en la misma condición de localía.

La nomenclatura es:

`{equipo}_{metrica}_avg_last_{N}_{localia}`

Ejemplos:

| Variable | Descripción |
|---|---|
| `home_points_avg_last_3_home` | Promedio de puntos del local en sus últimos 3 partidos como local. |
| `home_goals_for_avg_last_5_home` | Promedio de goles anotados por el local en sus últimos 5 partidos en casa. |
| `away_points_avg_last_3_away` | Promedio de puntos del visitante en sus últimos 3 partidos fuera de casa. |
| `away_goals_against_avg_last_5_away` | Promedio de goles recibidos por el visitante en sus últimos 5 partidos como visitante. |

El mismo patrón se aplica al resto de las métricas disponibles.

## 2.5. Interpretación

Este grupo permite identificar diferencias en el estado de forma de los equipos. Un equipo puede tener un buen rendimiento acumulado durante la temporada, pero haber obtenido pocos puntos en sus últimos encuentros.

La comparación entre rendimiento general y rendimiento específico por localía también permite detectar equipos cuyo desempeño cambia considerablemente cuando juegan en casa o fuera de ella.

---

# 3. Grupo 2: Rendimiento acumulado por temporada

## 3.1. Descripción

Este grupo contiene estadísticas que resumen el desempeño de cada equipo desde el inicio de la temporada hasta antes del partido objetivo.

Las estadísticas se calculan agrupando por competición (`league`), temporada (`season`) y equipo (`team`).

También se contempla la posibilidad de calcular estadísticas acumuladas según la localía histórica del equipo.

## 3.2. Fórmulas principales

El número de partidos disputados antes del encuentro objetivo es:

$$
MatchesPlayed_t =
\sum_{i<t} I(PTS_i\text{ disponible})
$$

Los puntos acumulados son:

$$
PointsTotal_t =
\sum_{i<t} PTS_i
$$

Las victorias, empates y derrotas acumuladas son:

$$
WinsTotal_t =
\sum_{i<t} Win_i
$$

$$
DrawsTotal_t =
\sum_{i<t} Draw_i
$$

$$
LossesTotal_t =
\sum_{i<t} Loss_i
$$

Los goles a favor y en contra acumulados son:

$$
GoalsForTotal_t =
\sum_{i<t} GF_i
$$

$$
GoalsAgainstTotal_t =
\sum_{i<t} GC_i
$$

La diferencia de goles acumulada es:

$$
GoalDifferenceTotal_t =
GoalsForTotal_t - GoalsAgainstTotal_t
$$

El promedio de puntos por partido es:

$$
PointsPerMatch_t =
\frac{PointsTotal_t}{MatchesPlayed_t}
$$

La tasa de victorias es:

$$
WinRate_t =
\frac{WinsTotal_t}{MatchesPlayed_t}
$$

Los promedios de goles son:

$$
GoalsForAvg_t =
\frac{GoalsForTotal_t}{MatchesPlayed_t}
$$

$$
GoalsAgainstAvg_t =
\frac{GoalsAgainstTotal_t}{MatchesPlayed_t}
$$

El número de porterías imbatidas acumuladas es:

$$
CleanSheetsTotal_t =
\sum_{i<t} CleanSheet_i
$$

Cuando el equipo todavía no ha disputado partidos en la temporada, los promedios y tasas correspondientes permanecen como valores faltantes.

## 3.3. Variables generadas

Las siguientes variables se generan para ambos equipos:

| Variable | Descripción |
|---|---|
| `home_matches_played` | Número de partidos disputados por el local en la temporada. |
| `away_matches_played` | Número de partidos disputados por el visitante en la temporada. |
| `home_points_total` | Puntos acumulados por el local. |
| `away_points_total` | Puntos acumulados por el visitante. |
| `home_wins_total` | Victorias acumuladas del local. |
| `away_wins_total` | Victorias acumuladas del visitante. |
| `home_draws_total` | Empates acumulados del local. |
| `away_draws_total` | Empates acumulados del visitante. |
| `home_losses_total` | Derrotas acumuladas del local. |
| `away_losses_total` | Derrotas acumuladas del visitante. |
| `home_goals_for_total` | Goles anotados acumulados por el local. |
| `away_goals_for_total` | Goles anotados acumulados por el visitante. |
| `home_goals_against_total` | Goles recibidos acumulados por el local. |
| `away_goals_against_total` | Goles recibidos acumulados por el visitante. |
| `home_goal_difference_total` | Diferencia de goles acumulada del local. |
| `away_goal_difference_total` | Diferencia de goles acumulada del visitante. |
| `home_clean_sheets_total` | Partidos sin recibir goles acumulados por el local. |
| `away_clean_sheets_total` | Partidos sin recibir goles acumulados por el visitante. |
| `home_points_per_match` | Promedio de puntos por partido del local. |
| `away_points_per_match` | Promedio de puntos por partido del visitante. |
| `home_win_rate` | Proporción de victorias del local. |
| `away_win_rate` | Proporción de victorias del visitante. |
| `home_goals_for_avg` | Promedio de goles anotados por el local. |
| `away_goals_for_avg` | Promedio de goles anotados por el visitante. |
| `home_goals_against_avg` | Promedio de goles recibidos por el local. |
| `away_goals_against_avg` | Promedio de goles recibidos por el visitante. |

### Variables según localía

Cuando `incluir_localia=True`, se generan las mismas estadísticas utilizando únicamente los partidos disputados en la condición correspondiente.

La nomenclatura incorpora el sufijo `_home` o `_away`.

Ejemplos:

| Variable | Descripción |
|---|---|
| `home_matches_played_home` | Partidos disputados por el local en casa durante la temporada. |
| `home_points_total_home` | Puntos acumulados por el local en sus partidos en casa. |
| `home_goals_for_avg_home` | Promedio de goles anotados por el local en casa. |
| `away_matches_played_away` | Partidos disputados por el visitante fuera de casa durante la temporada. |
| `away_points_total_away` | Puntos acumulados por el visitante como visitante. |
| `away_goals_against_avg_away` | Promedio de goles recibidos por el visitante fuera de casa. |

El mismo patrón se aplica a las demás métricas acumuladas.

## 3.4. Interpretación

Este grupo permite representar el rendimiento global de los equipos durante la temporada. Las variables ayudan a identificar diferencias estructurales en puntos, capacidad ofensiva, solidez defensiva y regularidad.

---

# 4. Grupo 3: Tendencias mediante medias móviles exponenciales (EMA)

## 4.1. Descripción

Las medias móviles exponenciales (*Exponential Moving Average*, EMA) permiten representar la evolución del rendimiento de un equipo asignando mayor peso a los partidos más recientes.

A diferencia de una media móvil convencional, una EMA reduce progresivamente la influencia de los resultados más antiguos.

Las variables se calculan por equipo y, de acuerdo con la configuración, pueden reiniciarse al comenzar una nueva temporada.

## 4.2. Fórmulas principales

La fórmula recursiva de una media móvil exponencial es:

$$
EMA_t =
\alpha X_t +
(1-\alpha)EMA_{t-1}
$$

Donde:

- $X_t$ es el valor de la métrica en el periodo actual.
- $EMA_{t-1}$ es la EMA del periodo anterior.
- $\alpha$ es el factor de suavizado.

El factor de suavizado se calcula como:

$$
\alpha =
\frac{2}{span+1}
$$

Por ejemplo:

| Span | Factor de suavizado |
|---|---:|
| 3 | 0.50 |
| 5 | 0.3333 |

En la implementación, se utiliza `adjust=False` y se desplaza la serie una posición (`shift(1)`) antes de calcular la EMA.

Por tanto, para un partido objetivo $t$, la característica se calcula utilizando la EMA del historial anterior:

$$
EMA_{t}^{feature} =
EMA(X_{t-1}, X_{t-2}, \ldots)
$$

Esta notación indica que el valor del partido objetivo no participa en su propia característica.

## 4.3. Métricas utilizadas

| Métrica | Descripción |
|---|---|
| `points` | Puntos obtenidos por partido. |
| `goals_for` | Goles anotados. |
| `goals_against` | Goles recibidos. |
| `goal_difference` | Diferencia de goles. |
| `wins` | Indicador de victoria. |
| `clean_sheets` | Indicador de portería imbatida. |

## 4.4. Variables generadas

La nomenclatura general es:

`{equipo}_{metrica}_ema_{span}`

Para los parámetros iniciales (`spans=(3, 5)`), se generan las siguientes variables:

| Variable | Descripción |
|---|---|
| `home_points_ema_3` | Tendencia exponencial de los puntos del local, span 3. |
| `home_points_ema_5` | Tendencia exponencial de los puntos del local, span 5. |
| `away_points_ema_3` | Tendencia exponencial de los puntos del visitante, span 3. |
| `away_points_ema_5` | Tendencia exponencial de los puntos del visitante, span 5. |
| `home_goals_for_ema_3` | Tendencia exponencial de goles anotados por el local, span 3. |
| `home_goals_for_ema_5` | Tendencia exponencial de goles anotados por el local, span 5. |
| `away_goals_for_ema_3` | Tendencia exponencial de goles anotados por el visitante, span 3. |
| `away_goals_for_ema_5` | Tendencia exponencial de goles anotados por el visitante, span 5. |
| `home_goals_against_ema_3` | Tendencia exponencial de goles recibidos por el local, span 3. |
| `home_goals_against_ema_5` | Tendencia exponencial de goles recibidos por el local, span 5. |
| `away_goals_against_ema_3` | Tendencia exponencial de goles recibidos por el visitante, span 3. |
| `away_goals_against_ema_5` | Tendencia exponencial de goles recibidos por el visitante, span 5. |
| `home_goal_difference_ema_3` | Tendencia exponencial de diferencia de goles del local, span 3. |
| `home_goal_difference_ema_5` | Tendencia exponencial de diferencia de goles del local, span 5. |
| `away_goal_difference_ema_3` | Tendencia exponencial de diferencia de goles del visitante, span 3. |
| `away_goal_difference_ema_5` | Tendencia exponencial de diferencia de goles del visitante, span 5. |
| `home_wins_ema_3` | Tendencia exponencial del indicador de victorias del local, span 3. |
| `home_wins_ema_5` | Tendencia exponencial del indicador de victorias del local, span 5. |
| `away_wins_ema_3` | Tendencia exponencial del indicador de victorias del visitante, span 3. |
| `away_wins_ema_5` | Tendencia exponencial del indicador de victorias del visitante, span 5. |
| `home_clean_sheets_ema_3` | Tendencia exponencial de porterías imbatidas del local, span 3. |
| `home_clean_sheets_ema_5` | Tendencia exponencial de porterías imbatidas del local, span 5. |
| `away_clean_sheets_ema_3` | Tendencia exponencial de porterías imbatidas del visitante, span 3. |
| `away_clean_sheets_ema_5` | Tendencia exponencial de porterías imbatidas del visitante, span 5. |

### Variables según localía

Cuando `incluir_localia=True`, se calculan también las EMA utilizando exclusivamente los partidos anteriores disputados como local o visitante.

La nomenclatura incorpora el sufijo:

- `_home`: historial de partidos disputados como local.
- `_away`: historial de partidos disputados como visitante.

Ejemplos:

| Variable | Descripción |
|---|---|
| `home_points_ema_3_home` | EMA de puntos del equipo local considerando sus partidos anteriores en casa. |
| `home_goals_for_ema_5_home` | EMA de goles anotados por el local en sus partidos anteriores en casa. |
| `away_points_ema_3_away` | EMA de puntos del visitante considerando sus partidos anteriores fuera de casa. |
| `away_goals_against_ema_5_away` | EMA de goles recibidos por el visitante en sus partidos anteriores fuera de casa. |

## 4.5. Reinicio por temporada

La configuración `reiniciar_por_temporada` determina si el historial de EMA se agrupa por temporada.

Cuando está activada, las tendencias se calculan utilizando únicamente los partidos de la temporada actual.

Cuando está desactivada, se conserva el historial del equipo entre temporadas, dentro de la misma competición.

## 4.6. Interpretación

Las EMA permiten detectar cambios recientes de rendimiento con mayor sensibilidad que los promedios acumulados.

Por ejemplo, un equipo que ha mejorado notablemente su rendimiento ofensivo en los últimos partidos puede mostrar una EMA de goles a favor superior a su promedio acumulado de temporada.

---

# 5. Grupo 4: Fortaleza ofensiva y defensiva

## 5.1. Descripción

Este grupo mide la fortaleza de cada equipo en ataque y defensa en relación con el comportamiento promedio de la liga.

Se construyen índices relativos que permiten identificar si un equipo tiene un rendimiento ofensivo superior o inferior al promedio de la competición, y si su defensa concede más o menos goles que el promedio.

Se contempla un suavizado para reducir la inestabilidad de los indicadores cuando un equipo cuenta con pocas observaciones.

## 5.2. Fórmulas principales

Primero se calcula el promedio de goles anotados por partido del equipo:

$$
GF_{team} =
\frac{\sum_{i=1}^{N} GF_i}{N}
$$

El promedio de goles recibidos por partido es:

$$
GC_{team} =
\frac{\sum_{i=1}^{N} GC_i}{N}
$$

El promedio de goles de referencia de la liga se calcula como:

$$
GF_{league} =
\frac{
\sum_{i=1}^{M} GF_i
}{
M
}
$$

Donde $M$ representa el número de observaciones de equipo consideradas en el historial de la liga. Cada partido aporta dos observaciones: una por equipo.

Para reducir el efecto de muestras pequeñas se utiliza un suavizado con un parámetro de referencia $m$:

$$
GF_{smooth} =
\frac{
\sum_{i=1}^{N} GF_i +
m \cdot GF_{league}
}{
N+m
}
$$

$$
GC_{smooth} =
\frac{
\sum_{i=1}^{N} GC_i +
m \cdot GF_{league}
}{
N+m
}
$$

La fortaleza ofensiva se define como:

$$
AttackStrength =
\frac{GF_{smooth}}{GF_{league}}
$$

La fortaleza defensiva se define como:

$$
DefenseStrength =
\frac{GF_{league}}{GC_{smooth}}
$$

En la configuración inicial se considera:

$$
m = 5
$$

## 5.3. Interpretación de los indicadores

| Valor | Interpretación |
|---|---|
| `attack_strength > 1` | Capacidad ofensiva superior al promedio de la liga. |
| `attack_strength = 1` | Rendimiento ofensivo equivalente al promedio. |
| `attack_strength < 1` | Capacidad ofensiva inferior al promedio. |
| `defense_strength > 1` | Rendimiento defensivo superior al promedio: concede menos goles. |
| `defense_strength = 1` | Rendimiento defensivo equivalente al promedio. |
| `defense_strength < 1` | Rendimiento defensivo inferior al promedio: concede más goles. |

## 5.4. Variables generadas

| Variable | Descripción |
|---|---|
| `home_attack_strength` | Fortaleza ofensiva del local respecto al promedio de goles de la liga. |
| `away_attack_strength` | Fortaleza ofensiva del visitante respecto al promedio de goles de la liga. |
| `home_defense_strength` | Fortaleza defensiva del local respecto al promedio de goles de la liga. |
| `away_defense_strength` | Fortaleza defensiva del visitante respecto al promedio de goles de la liga. |
| `home_matches_strength` | Número de partidos históricos considerados para calcular la fortaleza del local. |
| `away_matches_strength` | Número de partidos históricos considerados para calcular la fortaleza del visitante. |

Cuando se calculan indicadores específicos por localía, se utilizan sufijos:

- `_home`: estadísticas históricas del equipo como local.
- `_away`: estadísticas históricas del equipo como visitante.

Ejemplos:

| Variable | Descripción |
|---|---|
| `home_attack_strength_home` | Fortaleza ofensiva del local a partir de sus partidos anteriores en casa. |
| `home_defense_strength_home` | Fortaleza defensiva del local a partir de sus partidos anteriores en casa. |
| `away_attack_strength_away` | Fortaleza ofensiva del visitante a partir de sus partidos anteriores fuera de casa. |
| `away_defense_strength_away` | Fortaleza defensiva del visitante a partir de sus partidos anteriores fuera de casa. |

## 5.5. Interpretación

Estas características permiten comparar a los equipos bajo una escala común, independientemente de sus resultados absolutos.

El suavizado evita que los primeros resultados de una temporada generen índices excesivamente extremos.

---

# 6. Grupo 5: Enfrentamientos directos (Head-to-Head)

## 6.1. Descripción

Las características *Head-to-Head* (H2H) representan el comportamiento histórico de dos equipos cuando se enfrentan entre sí.

Se consideran los enfrentamientos anteriores entre ambos equipos, independientemente de cuál haya sido el local en esos encuentros. Los resultados se reorientan desde la perspectiva del equipo local del partido objetivo.

La configuración inicial contempla los últimos cinco enfrentamientos directos disponibles.

## 6.2. Fórmulas principales

Sea $N$ el número de enfrentamientos directos históricos considerados.

La tasa de victorias del equipo local del partido objetivo es:

$$
H2H_{WinRate} =
\frac{
\text{Victorias del equipo local}
}{
N
}
$$

La tasa de empates es:

$$
H2H_{DrawRate} =
\frac{
\text{Empates}
}{
N
}
$$

La tasa de derrotas del equipo local es:

$$
H2H_{LossRate} =
\frac{
\text{Derrotas del equipo local}
}{
N
}
$$

Las tres tasas cumplen:

$$
H2H_{WinRate} +
H2H_{DrawRate} +
H2H_{LossRate} = 1
$$

El promedio de puntos obtenidos por el equipo local es:

$$
H2H_{PointsAvg} =
\frac{
\sum_{i=1}^{N} PTS_i
}{
N
}
$$

Los promedios de goles son:

$$
H2H_{GoalsForAvg} =
\frac{
\sum_{i=1}^{N} GF_i
}{
N
}
$$

$$
H2H_{GoalsAgainstAvg} =
\frac{
\sum_{i=1}^{N} GC_i
}{
N
}
$$

La diferencia de goles promedio es:

$$
H2H_{GoalDifferenceAvg} =
\frac{
\sum_{i=1}^{N}(GF_i-GC_i)
}{
N
}
$$

En todas estas expresiones, los goles y puntos se orientan desde la perspectiva del equipo local del partido objetivo, no necesariamente desde la perspectiva del equipo que fue local en cada enfrentamiento histórico.

## 6.3. Variables generadas

| Variable | Descripción |
|---|---|
| `h2h_matches` | Número de enfrentamientos directos históricos considerados. |
| `h2h_home_win_rate` | Proporción de enfrentamientos ganados por el local del partido objetivo. |
| `h2h_draw_rate` | Proporción de enfrentamientos que terminaron en empate. |
| `h2h_away_win_rate` | Proporción de enfrentamientos ganados por el visitante del partido objetivo. |
| `h2h_home_points_avg` | Promedio de puntos del local del partido objetivo en los H2H. |
| `h2h_home_goals_avg` | Promedio de goles anotados por el local del partido objetivo. |
| `h2h_away_goals_avg` | Promedio de goles anotados por el visitante del partido objetivo. |
| `h2h_goal_difference_avg` | Diferencia promedio de goles desde la perspectiva del local del partido objetivo. |

**Nota:** los nombres anteriores representan la estructura conceptual de las variables y deben cotejarse con los nombres definitivos de las columnas de la función H2H.

## 6.4. Consideraciones temporales

Para evitar *data leakage*:

- Solo se utilizan enfrentamientos disputados antes del corte temporal.
- Se excluye el propio partido que se desea predecir.
- Se consideran únicamente encuentros de la misma competición.
- Se pueden recuperar enfrentamientos de temporadas anteriores.
- Se respeta la orientación de los goles y resultados respecto al equipo local del partido objetivo.

Cuando no existen enfrentamientos directos anteriores, `h2h_matches` debe ser igual a cero y las métricas que dependen de esos resultados deben permanecer como valores faltantes.

## 6.5. Interpretación

Las variables H2H permiten representar patrones históricos específicos entre dos equipos.

Sin embargo, el historial directo debe interpretarse como información complementaria. Los cambios de plantilla, entrenadores y contexto competitivo pueden reducir la relevancia de enfrentamientos antiguos.

---

# 7. Grupo 6: Rating Elo

## 7.1. Descripción

El sistema Elo es un método dinámico de clasificación que estima la fortaleza relativa de dos competidores a partir de sus resultados anteriores.

Cada equipo mantiene una puntuación Elo que se actualiza después de cada partido. Cuando un equipo obtiene un resultado mejor de lo esperado, su rating aumenta; cuando obtiene uno peor, disminuye.

La principal ventaja del sistema es que considera la fortaleza relativa del rival al que se enfrenta cada equipo.

## 7.2. Expectativa de resultado

La expectativa de puntuación del equipo local se calcula mediante:

$$
E_H =
\frac{
1
}{
1+10^{-\frac{(R_H+HA-R_A)}{400}}
}
$$

Donde:

- $R_H$: rating Elo del equipo local.
- $R_A$: rating Elo del visitante.
- $HA$: ventaja de localía expresada en puntos Elo.
- $E_H$: puntuación esperada del equipo local.

La expectativa del visitante es:

$$
E_A = 1-E_H
$$

Esta expectativa representa una puntuación esperada en una escala de 0 a 1. No debe interpretarse directamente como una probabilidad de victoria, ya que esta formulación no modela el empate como una categoría independiente.

## 7.3. Resultado observado

El resultado real se representa mediante $S$:

| Resultado | Puntuación del local ($S_H$) | Puntuación del visitante ($S_A$) |
|---|---:|---:|
| Victoria local | 1 | 0 |
| Empate | 0.5 | 0.5 |
| Victoria visitante | 0 | 1 |

En todos los casos:

$$
S_A = 1-S_H
$$

## 7.4. Actualización del rating

Después de cada partido, los ratings se actualizan mediante:

$$
R_H' =
R_H + K(S_H-E_H)
$$

$$
R_A' =
R_A + K(S_A-E_A)
$$

Donde:

- $R'$: nuevo rating.
- $R$: rating anterior.
- $K$: factor de actualización.
- $S$: resultado observado.
- $E$: resultado esperado.

Como $E_A=1-E_H$ y $S_A=1-S_H$, las actualizaciones son de suma cero:

$$
\Delta R_H = K(S_H-E_H)
$$

$$
\Delta R_A = -\Delta R_H
$$

Por tanto:

$$
R_H'+R_A'=R_H+R_A
$$

La suma de los ratings de los dos equipos se conserva durante la actualización del partido.

## 7.5. Regresión entre temporadas

Para evitar que el rating de una temporada anterior se conserve íntegramente, se aplica una regresión hacia el rating inicial.

La fórmula es:

$$
R_{inicio} =
R_0 + \lambda(R_{final}-R_0)
$$

Donde:

- $R_0$: rating inicial.
- $R_{final}$: rating al terminar la temporada anterior.
- $\lambda$: proporción del rating anterior que se conserva.

Con esta transformación, los equipos mantienen parte de su fortaleza histórica, pero se acercan al valor neutral al comenzar una nueva temporada.

## 7.6. Parámetros iniciales

| Parámetro | Valor | Descripción |
|---|---:|---|
| `initial_rating` | 1500 | Rating inicial asignado a los equipos. |
| `k_factor` | 20 | Sensibilidad del rating ante los resultados observados. |
| `home_advantage` | 65 | Ventaja Elo asignada al local al calcular la expectativa. |
| `season_regression` | 0.75 | Proporción del rating anterior que se conserva al iniciar una nueva temporada. |

Estos parámetros son valores iniciales de modelado y no deben considerarse óptimos sin una evaluación experimental.

## 7.7. Variables generadas

| Variable | Descripción |
|---|---|
| `home_elo_rating` | Rating Elo del local antes del partido objetivo. |
| `away_elo_rating` | Rating Elo del visitante antes del partido objetivo. |
| `elo_rating_difference` | Diferencia entre el rating del local y el visitante. |
| `elo_home_expected_score` | Puntuación esperada del local según los ratings y la ventaja de localía. |
| `elo_away_expected_score` | Puntuación esperada del visitante. |

La diferencia de rating se calcula como:

$$
EloDifference = R_H-R_A
$$

Una diferencia positiva indica que el rating del local es superior al del visitante; una diferencia negativa indica lo contrario.

## 7.8. Ejemplo de actualización

Supóngase un partido con los siguientes valores:

- Rating del local: $R_H=1800$.
- Rating del visitante: $R_A=1600$.
- Ventaja de localía: $HA=65$.
- Factor de actualización: $K=20$.

La expectativa del local es:

$$
E_H =
\frac{
1
}{
1+10^{-\frac{(1800+65-1600)}{400}}
}
$$

$$
E_H \approx 0.822
$$

Por lo tanto:

$$
E_A = 1-0.822 = 0.178
$$

Si el local gana, su actualización es:

$$
\Delta R_H = 20(1-0.822)
$$

$$
\Delta R_H \approx 3.56
$$

El nuevo rating del local será:

$$
R_H'=1800+3.56=1803.56
$$

El visitante pierde la misma cantidad:

$$
R_A'=1600-3.56=1596.44
$$

El ejemplo ilustra que una victoria del equipo favorito produce un incremento moderado, porque el resultado ya era esperado por el sistema.

## 7.9. Consideraciones temporales

El cálculo Elo requiere reconstruir cronológicamente los resultados anteriores de cada equipo.

Para cada partido objetivo:

1. Se recupera el historial elegible.
2. Se ordenan los encuentros por temporada y fecha.
3. Se recuperan los ratings vigentes antes del partido objetivo.
4. Se calcula la expectativa de resultado.
5. Se actualizan los ratings después de cada partido histórico.
6. Al cambiar de temporada, se aplica la regresión hacia el rating inicial.

Cuando varios partidos deben tratarse como simultáneos, sus expectativas se calculan utilizando los ratings existentes al inicio del grupo temporal. Las actualizaciones se aplican después de calcular los resultados de ese grupo, evitando que el orden arbitrario de las filas determine los ratings utilizados.

El partido objetivo y los encuentros que todavía no se habían disputado en el corte temporal no deben modificar los ratings utilizados para generar sus propias características.

## 7.10. Interpretación

El rating Elo proporciona una medida de fortaleza relativa que evoluciona con los resultados de cada equipo.

A diferencia de los acumulados de temporada, Elo puede incorporar información de temporadas anteriores, aunque aplicando una regresión para reducir la influencia del pasado.

Una victoria frente a un equipo con rating elevado puede producir un incremento mayor que una victoria frente a un rival con rating considerablemente inferior, porque el resultado supera en mayor medida la expectativa inicial.

---

# 8. Resumen de las seis familias

| Grupo | Familia | Información principal | Horizonte temporal |
|---|---|---|---|
| 1 | Rendimiento reciente | Promedios de estadísticas en ventanas móviles. | Últimos 3 y 5 partidos, inicialmente. |
| 2 | Rendimiento acumulado | Puntos, resultados, goles y promedios de temporada. | Temporada actual. |
| 3 | Tendencias EMA | Evolución ponderada del rendimiento reciente. | Historial de temporada o entre temporadas, según configuración. |
| 4 | Fortaleza ofensiva y defensiva | Rendimiento relativo respecto a los promedios de la liga. | Historial elegible anterior al corte. |
| 5 | Head-to-Head | Resultados históricos entre los dos equipos. | Últimos 5 enfrentamientos disponibles, inicialmente. |
| 6 | Elo | Fortaleza relativa dinámica de cada equipo. | Historial de temporadas anteriores, con regresión. |

---

# 9. Consideraciones metodológicas y prevención de data leakage

La validez de las características depende de que cada una represente exclusivamente la información disponible al momento de realizar una predicción.

### 9.1. Separación temporal

Las características deben construirse a partir de resultados históricos y no de los resultados del partido objetivo.

El uso de `shift(1)` en ventanas móviles, acumulados y EMA permite excluir el registro actual de los cálculos.

### 9.2. Predicciones por jornada

Cuando el objetivo sea predecir una jornada completa, no basta con excluir los partidos cuya fecha sea posterior al partido objetivo.

Se debe excluir toda la jornada objetivo, incluso si alguno de sus encuentros se disputa antes que otros por cuestiones de calendario.

Esto evita que el resultado de un partido de la misma jornada se utilice para predecir otro encuentro de esa misma jornada.

### 9.3. Diferenciación entre familias

Las seis familias representan perspectivas complementarias:

- El rendimiento reciente describe el estado de forma.
- Los acumulados representan el desempeño global de la temporada.
- Las EMA identifican tendencias y cambios de rendimiento.
- La fortaleza ofensiva y defensiva compara el desempeño con el promedio de la liga.
- H2H incorpora el historial particular entre dos rivales.
- Elo representa la fortaleza relativa de los equipos a lo largo del tiempo.

Aunque algunas variables pueden estar correlacionadas, cada familia aporta una representación diferente del comportamiento competitivo.

### 9.4. Evaluación de las características

Se recomienda comparar modelos utilizando distintas combinaciones:

1. Modelo base con las variables originales.
2. Modelo base más rendimiento reciente.
3. Modelo base más acumulados de temporada.
4. Modelo base más EMA.
5. Modelo base más fortaleza ofensiva y defensiva.
6. Modelo base más H2H.
7. Modelo base más Elo.
8. Modelo con todas las familias.

La evaluación debe utilizar una separación temporal de entrenamiento y prueba, evitando divisiones aleatorias que permitan que partidos futuros influyan indirectamente en el entrenamiento.

Entre las métricas de evaluación recomendadas se encuentran:

- Accuracy.
- Precision.
- Recall.
- F1-score.
- Log Loss.
- Brier Score.

La comparación permitirá identificar qué grupos aportan información predictiva adicional y cuáles pueden introducir redundancia.

---

# 10. Configuración inicial de las características

Los parámetros de las familias se centralizan en `config.py`, con el objetivo de facilitar la experimentación y evitar valores dispersos en el código.

| Familia | Parámetro | Valor inicial |
|---|---|---|
| Rendimiento reciente | Ventanas móviles | `(3, 5)` |
| Rendimiento reciente | Incluir localía | `True` |
| Rendimiento reciente | Mínimo de observaciones | `1` |
| Rendimiento por temporada | Incluir localía | `True` |
| EMA | Spans | `(3, 5)` |
| EMA | Incluir localía | `True` |
| EMA | Reiniciar por temporada | `True` |
| Fortaleza ofensiva/defensiva | `prior_matches` | `5` |
| H2H | Número de enfrentamientos | `5` |
| Elo | `initial_rating` | `1500` |
| Elo | `k_factor` | `20` |
| Elo | `home_advantage` | `65` |
| Elo | `season_regression` | `0.75` |

Los parámetros pueden modificarse para realizar experimentos controlados y analizar su impacto en el desempeño predictivo.

---

# 11. Alcance y limitaciones

Las características descritas utilizan principalmente resultados históricos y estadísticas de los partidos disponibles en el dataset.

Por lo tanto, su calidad depende de la disponibilidad, consistencia y precisión de los datos originales.

También deben considerarse las siguientes limitaciones:

- Las primeras jornadas de cada temporada pueden presentar una cantidad limitada de información histórica.
- Las estadísticas de algunos partidos pueden contener valores faltantes, especialmente en variables complementarias como remates o goles esperados.
- Los promedios y tasas pueden ser inestables cuando existen pocas observaciones.
- Los enfrentamientos directos antiguos pueden perder relevancia debido a cambios en las plantillas, entrenadores y contexto competitivo.
- Elo depende de los parámetros de inicialización, actualización y regresión seleccionados.
- Las variables de distintas familias pueden presentar correlaciones entre sí, por lo que su contribución debe evaluarse mediante experimentos.
- La fecha registrada en el dataset debe representar adecuadamente el momento en que se disputó el encuentro. En partidos aplazados, una fecha de calendario originalmente programada no debe confundirse con la fecha efectiva de disputa.

En consecuencia, la ingeniería de características debe considerarse un proceso iterativo: las variables se construyen, validan y evalúan antes de decidir cuáles se incorporan al modelo definitivo.