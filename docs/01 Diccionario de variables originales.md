# Diccionario de variables del dataset de partidos de fútbol

## 1. Identificación del partido

| Variable | Descripción |
|---|---|
| `league` | Liga o competición a la que pertenece el partido. |
| `season` | Temporada futbolística a la que corresponde el partido. |
| `game` | Identificador del partido dentro de la fuente de datos. |
| `date` | Fecha en la que se disputa el partido. |
| `home_team` | Nombre del equipo que juega como local. |
| `away_team` | Nombre del equipo que juega como visitante. |

## 2. Resultados del partido

Las siguientes variables representan los resultados al finalizar el partido (FT, *Full Time*) y al medio tiempo (HT, *Half Time*).

| Variable | Descripción |
|---|---|
| `FTHG` | Goles anotados por el equipo local al finalizar el partido. |
| `FTAG` | Goles anotados por el equipo visitante al finalizar el partido. |
| `FTR` | Resultado final del partido: H (victoria local), D (empate) o A (victoria visitante). |
| `HTHG` | Goles anotados por el equipo local al medio tiempo. |
| `HTAG` | Goles anotados por el equipo visitante al medio tiempo. |
| `HTR` | Resultado del partido al medio tiempo: H (ventaja local), D (empate) o A (ventaja visitante). |

## 3. Estadísticas del partido

Estas variables representan estadísticas registradas durante el encuentro. Los prefijos H y A identifican al equipo local (*Home*) y visitante (*Away*), respectivamente.

| Variable | Descripción |
|---|---|
| `HS` | Disparos totales del equipo local (*Home Shots*). |
| `AS` | Disparos totales del equipo visitante (*Away Shots*). |
| `HST` | Disparos a puerta del equipo local (*Home Shots on Target*). |
| `AST` | Disparos a puerta del equipo visitante (*Away Shots on Target*). |
| `HF` | Faltas cometidas por el equipo local (*Home Fouls*). |
| `AF` | Faltas cometidas por el equipo visitante (*Away Fouls*). |
| `HC` | Tiros de esquina del equipo local (*Home Corners*). |
| `AC` | Tiros de esquina del equipo visitante (*Away Corners*). |
| `HY` | Tarjetas amarillas recibidas por el equipo local (*Home Yellow Cards*). |
| `AY` | Tarjetas amarillas recibidas por el equipo visitante (*Away Yellow Cards*). |
| `HR` | Tarjetas rojas recibidas por el equipo local (*Home Red Cards*). |
| `AR` | Tarjetas rojas recibidas por el equipo visitante (*Away Red Cards*). |
| `HxG` | Goles esperados del equipo local (*Home Expected Goals*). |
| `AxG` | Goles esperados del equipo visitante (*Away Expected Goals*). |

## 4. Convenciones de las cuotas de apuestas

Las variables de esta sección representan cuotas (*odds*) ofrecidas por diferentes casas de apuestas para los resultados del partido.

Las abreviaturas utilizadas son:

| Abreviatura | Significado |
|---|---|
| `H` | Victoria del equipo local (*Home*). |
| `D` | Empate (*Draw*). |
| `A` | Victoria del equipo visitante (*Away*). |
| `B365` | Bet365. |
| `BW` | Bet&Win. |
| `IW` | Interwetten. |
| `LB` | Ladbrokes. |
| `PS` | Pinnacle Sports. |
| `WH` | William Hill. |
| `VC` | VC Bet. |
| `Bb` | Betbrain. |
| `Max` | Cuota máxima registrada entre los proveedores considerados. |
| `Avg` | Cuota promedio registrada entre los proveedores considerados. |
| `C` | Cuota de cierre (*Closing Odds*), correspondiente al momento previo al inicio del partido. |
| `BFE` | Cuotas de intercambio de Betfair (*Betfair Exchange*). |
| `BF` | Cuotas de Betfair. |

### 4.1. Cuotas de resultado final

Representan las cuotas para los tres posibles resultados del partido: victoria local, empate y victoria visitante.

| Variable | Descripción |
|---|---|
| `B365H` | Cuota de Bet365 para la victoria local. |
| `B365D` | Cuota de Bet365 para el empate. |
| `B365A` | Cuota de Bet365 para la victoria visitante. |
| `BWH` | Cuota de Bet&Win para la victoria local. |
| `BWD` | Cuota de Bet&Win para el empate. |
| `BWA` | Cuota de Bet&Win para la victoria visitante. |
| `IWH` | Cuota de Interwetten para la victoria local. |
| `IWD` | Cuota de Interwetten para el empate. |
| `IWA` | Cuota de Interwetten para la victoria visitante. |
| `LBH` | Cuota de Ladbrokes para la victoria local. |
| `LBD` | Cuota de Ladbrokes para el empate. |
| `LBA` | Cuota de Ladbrokes para la victoria visitante. |
| `PSH` | Cuota de Pinnacle Sports para la victoria local. |
| `PSD` | Cuota de Pinnacle Sports para el empate. |
| `PSA` | Cuota de Pinnacle Sports para la victoria visitante. |
| `WHH` | Cuota de William Hill para la victoria local. |
| `WHD` | Cuota de William Hill para el empate. |
| `WHA` | Cuota de William Hill para la victoria visitante. |
| `VCH` | Cuota de VC Bet para la victoria local. |
| `VCD` | Cuota de VC Bet para el empate. |
| `VCA` | Cuota de VC Bet para la victoria visitante. |
| `Bb1X2` | Número de casas de apuestas consideradas por Betbrain para el mercado 1X2. |
| `BbMxH` | Cuota máxima de Betbrain para la victoria local. |
| `BbAvH` | Cuota promedio de Betbrain para la victoria local. |
| `BbMxD` | Cuota máxima de Betbrain para el empate. |
| `BbAvD` | Cuota promedio de Betbrain para el empate. |
| `BbMxA` | Cuota máxima de Betbrain para la victoria visitante. |
| `BbAvA` | Cuota promedio de Betbrain para la victoria visitante. |
| `MaxH` | Cuota máxima para la victoria local. |
| `MaxD` | Cuota máxima para el empate. |
| `MaxA` | Cuota máxima para la victoria visitante. |
| `AvgH` | Cuota promedio para la victoria local. |
| `AvgD` | Cuota promedio para el empate. |
| `AvgA` | Cuota promedio para la victoria visitante. |

### 4.2. Mercado de goles: más/menos de 2.5

Estas variables corresponden al mercado *Over/Under 2.5 Goals*, que estima si el total de goles del partido será superior o inferior a 2.5.

| Variable | Descripción |
|---|---|
| `BbOU` | Número de casas de apuestas consideradas por Betbrain para el mercado Over/Under. |
| `BbMx>2.5` | Cuota máxima de Betbrain para más de 2.5 goles. |
| `BbAv>2.5` | Cuota promedio de Betbrain para más de 2.5 goles. |
| `BbMx<2.5` | Cuota máxima de Betbrain para menos de 2.5 goles. |
| `BbAv<2.5` | Cuota promedio de Betbrain para menos de 2.5 goles. |
| `B365>2.5` | Cuota de Bet365 para más de 2.5 goles. |
| `B365<2.5` | Cuota de Bet365 para menos de 2.5 goles. |
| `P>2.5` | Cuota de Pinnacle para más de 2.5 goles. |
| `P<2.5` | Cuota de Pinnacle para menos de 2.5 goles. |
| `Max>2.5` | Cuota máxima para más de 2.5 goles. |
| `Max<2.5` | Cuota máxima para menos de 2.5 goles. |
| `Avg>2.5` | Cuota promedio para más de 2.5 goles. |
| `Avg<2.5` | Cuota promedio para menos de 2.5 goles. |

## 5. Mercado de hándicap asiático

El hándicap asiático (*Asian Handicap*) modifica virtualmente el marcador de uno de los equipos para establecer una línea de apuesta. Las cuotas representan el pago asociado a cada lado del hándicap.

| Variable | Descripción |
|---|---|
| `AHh` | Línea de hándicap asiático para el equipo local. |
| `BbAH` | Número de casas de apuestas consideradas por Betbrain para el mercado de hándicap asiático. |
| `BbAHh` | Línea de hándicap asiático considerada por Betbrain. |
| `BbMxAHH` | Cuota máxima de Betbrain para el hándicap asiático del equipo local. |
| `BbAvAHH` | Cuota promedio de Betbrain para el hándicap asiático del equipo local. |
| `BbMxAHA` | Cuota máxima de Betbrain para el hándicap asiático del equipo visitante. |
| `BbAvAHA` | Cuota promedio de Betbrain para el hándicap asiático del equipo visitante. |
| `B365AHH` | Cuota de Bet365 para el hándicap asiático del equipo local. |
| `B365AHA` | Cuota de Bet365 para el hándicap asiático del equipo visitante. |
| `PAHH` | Cuota de Pinnacle para el hándicap asiático del equipo local. |
| `PAHA` | Cuota de Pinnacle para el hándicap asiático del equipo visitante. |
| `MaxAHH` | Cuota máxima para el hándicap asiático del equipo local. |
| `MaxAHA` | Cuota máxima para el hándicap asiático del equipo visitante. |
| `AvgAHH` | Cuota promedio para el hándicap asiático del equipo local. |
| `AvgAHA` | Cuota promedio para el hándicap asiático del equipo visitante. |

## 6. Cuotas de cierre: resultado final

Estas variables corresponden a las cuotas registradas al cierre del mercado, es decir, próximas al inicio del encuentro.

| Variable | Descripción |
|---|---|
| `B365CH` | Cuota de cierre de Bet365 para la victoria local. |
| `B365CD` | Cuota de cierre de Bet365 para el empate. |
| `B365CA` | Cuota de cierre de Bet365 para la victoria visitante. |
| `BWCH` | Cuota de cierre de Bet&Win para la victoria local. |
| `BWCD` | Cuota de cierre de Bet&Win para el empate. |
| `BWCA` | Cuota de cierre de Bet&Win para la victoria visitante. |
| `IWCH` | Cuota de cierre de Interwetten para la victoria local. |
| `IWCD` | Cuota de cierre de Interwetten para el empate. |
| `IWCA` | Cuota de cierre de Interwetten para la victoria visitante. |
| `WHCH` | Cuota de cierre de William Hill para la victoria local. |
| `WHCD` | Cuota de cierre de William Hill para el empate. |
| `WHCA` | Cuota de cierre de William Hill para la victoria visitante. |
| `VCCH` | Cuota de cierre de VC Bet para la victoria local. |
| `VCCD` | Cuota de cierre de VC Bet para el empate. |
| `VCCA` | Cuota de cierre de VC Bet para la victoria visitante. |
| `MaxCH` | Cuota máxima de cierre para la victoria local. |
| `MaxCD` | Cuota máxima de cierre para el empate. |
| `MaxCA` | Cuota máxima de cierre para la victoria visitante. |
| `AvgCH` | Cuota promedio de cierre para la victoria local. |
| `AvgCD` | Cuota promedio de cierre para el empate. |
| `AvgCA` | Cuota promedio de cierre para la victoria visitante. |

## 7. Cuotas de cierre: mercado de goles

| Variable | Descripción |
|---|---|
| `B365C>2.5` | Cuota de cierre de Bet365 para más de 2.5 goles. |
| `B365C<2.5` | Cuota de cierre de Bet365 para menos de 2.5 goles. |
| `PC>2.5` | Cuota de cierre de Pinnacle para más de 2.5 goles. |
| `PC<2.5` | Cuota de cierre de Pinnacle para menos de 2.5 goles. |
| `MaxC>2.5` | Cuota máxima de cierre para más de 2.5 goles. |
| `MaxC<2.5` | Cuota máxima de cierre para menos de 2.5 goles. |
| `AvgC>2.5` | Cuota promedio de cierre para más de 2.5 goles. |
| `AvgC<2.5` | Cuota promedio de cierre para menos de 2.5 goles. |

## 8. Cuotas de cierre: hándicap asiático

| Variable | Descripción |
|---|---|
| `AHCh` | Línea de hándicap asiático de cierre para el equipo local. |
| `B365CAHH` | Cuota de cierre de Bet365 para el hándicap asiático del equipo local. |
| `B365CAHA` | Cuota de cierre de Bet365 para el hándicap asiático del equipo visitante. |
| `PCAHH` | Cuota de cierre de Pinnacle para el hándicap asiático del equipo local. |
| `PCAHA` | Cuota de cierre de Pinnacle para el hándicap asiático del equipo visitante. |
| `MaxCAHH` | Cuota máxima de cierre para el hándicap asiático del equipo local. |
| `MaxCAHA` | Cuota máxima de cierre para el hándicap asiático del equipo visitante. |
| `AvgCAHH` | Cuota promedio de cierre para el hándicap asiático del equipo local. |
| `AvgCAHA` | Cuota promedio de cierre para el hándicap asiático del equipo visitante. |

## 9. Cuotas de Betfair y otros proveedores

Las siguientes variables corresponden a proveedores y mercados adicionales. Algunas abreviaturas identifican casas de apuestas o plataformas de intercambio; las definiciones exactas deben contrastarse con la documentación de la fuente de cada temporada.

### 9.1. Mercado de resultado final

| Variable | Descripción |
|---|---|
| `BFH` | Cuota de Betfair para la victoria local. |
| `BFD` | Cuota de Betfair para el empate. |
| `BFA` | Cuota de Betfair para la victoria visitante. |
| `1XBH` | Cuota de 1xBet para la victoria local. |
| `1XBD` | Cuota de 1xBet para el empate. |
| `1XBA` | Cuota de 1xBet para la victoria visitante. |
| `BFEH` | Cuota de Betfair Exchange para la victoria local. |
| `BFED` | Cuota de Betfair Exchange para el empate. |
| `BFEA` | Cuota de Betfair Exchange para la victoria visitante. |
| `BFCH` | Cuota de cierre de Betfair para la victoria local. |
| `BFCD` | Cuota de cierre de Betfair para el empate. |
| `BFCA` | Cuota de cierre de Betfair para la victoria visitante. |
| `1XBCH` | Cuota de cierre de 1xBet para la victoria local. |
| `1XBCD` | Cuota de cierre de 1xBet para el empate. |
| `1XBCA` | Cuota de cierre de 1xBet para la victoria visitante. |
| `BFECH` | Cuota de cierre de Betfair Exchange para la victoria local. |
| `BFECD` | Cuota de cierre de Betfair Exchange para el empate. |
| `BFECA` | Cuota de cierre de Betfair Exchange para la victoria visitante. |

### 9.2. Mercado de goles y hándicap asiático

| Variable | Descripción |
|---|---|
| `BFE>2.5` | Cuota de Betfair Exchange para más de 2.5 goles. |
| `BFE<2.5` | Cuota de Betfair Exchange para menos de 2.5 goles. |
| `BFEAHH` | Cuota de Betfair Exchange para el hándicap asiático del equipo local. |
| `BFEAHA` | Cuota de Betfair Exchange para el hándicap asiático del equipo visitante. |
| `BFEC>2.5` | Cuota de cierre de Betfair Exchange para más de 2.5 goles. |
| `BFEC<2.5` | Cuota de cierre de Betfair Exchange para menos de 2.5 goles. |
| `BFECAHH` | Cuota de cierre de Betfair Exchange para el hándicap asiático del equipo local. |
| `BFECAHA` | Cuota de cierre de Betfair Exchange para el hándicap asiático del equipo visitante. |

### 9.3. Otros proveedores de cuotas

| Variable | Descripción |
|---|---|
| `BFDH` | Cuota de un proveedor identificado como BFD para la victoria local. |
| `BFDD` | Cuota de un proveedor identificado como BFD para el empate. |
| `BFDA` | Cuota de un proveedor identificado como BFD para la victoria visitante. |
| `BMGMH` | Cuota de BetMGM para la victoria local. |
| `BMGMD` | Cuota de BetMGM para el empate. |
| `BMGMA` | Cuota de BetMGM para la victoria visitante. |
| `BVH` | Cuota de BetVictor para la victoria local. |
| `BVD` | Cuota de BetVictor para el empate. |
| `BVA` | Cuota de BetVictor para la victoria visitante. |
| `CLH` | Cuota de un proveedor identificado como CL para la victoria local. |
| `CLD` | Cuota de un proveedor identificado como CL para el empate. |
| `CLA` | Cuota de un proveedor identificado como CL para la victoria visitante. |
| `BFDCH` | Cuota de cierre del proveedor BFD para la victoria local. |
| `BFDCD` | Cuota de cierre del proveedor BFD para el empate. |
| `BFDCA` | Cuota de cierre del proveedor BFD para la victoria visitante. |
| `BMGMCH` | Cuota de cierre de BetMGM para la victoria local. |
| `BMGMCD` | Cuota de cierre de BetMGM para el empate. |
| `BMGMCA` | Cuota de cierre de BetMGM para la victoria visitante. |
| `BVCH` | Cuota de cierre de BetVictor para la victoria local. |
| `BVCD` | Cuota de cierre de BetVictor para el empate. |
| `BVCA` | Cuota de cierre de BetVictor para la victoria visitante. |
| `CLCH` | Cuota de cierre del proveedor CL para la victoria local. |
| `CLCD` | Cuota de cierre del proveedor CL para el empate. |
| `CLCA` | Cuota de cierre del proveedor CL para la victoria visitante. |
| `LBCH` | Cuota de cierre de Ladbrokes para la victoria local. |
| `LBCD` | Cuota de cierre de Ladbrokes para el empate. |
| `LBCA` | Cuota de cierre de Ladbrokes para la victoria visitante. |

### 9.4. Otros mercados y proveedores

| Variable | Descripción |
|---|---|
| `PPH` | Cuota de un proveedor identificado como PP para la victoria local. |
| `PPD` | Cuota de un proveedor identificado como PP para el empate. |
| `PPA` | Cuota de un proveedor identificado como PP para la victoria visitante. |
| `SKBH` | Cuota de Sky Bet para la victoria local. |
| `SKBD` | Cuota de Sky Bet para el empate. |
| `SKBA` | Cuota de Sky Bet para la victoria visitante. |
| `PPCH` | Cuota de cierre del proveedor PP para la victoria local. |
| `PPCD` | Cuota de cierre del proveedor PP para el empate. |
| `PPCA` | Cuota de cierre del proveedor PP para la victoria visitante. |
| `SKBCH` | Cuota de cierre de Sky Bet para la victoria local. |
| `SKBCD` | Cuota de cierre de Sky Bet para el empate. |
| `SKBCA` | Cuota de cierre de Sky Bet para la victoria visitante. |

## 10. Variables especiales

| Variable | Descripción |
|---|---|
| `ï»¿Div` | Variable de división o categoría de competición. El prefijo `ï»¿` puede deberse a un problema de codificación del archivo CSV (BOM UTF-8 interpretado incorrectamente). Se recomienda normalizar el nombre de la columna a `Div`. |

## 11. Consideraciones para el análisis y modelado

- **Variables objetivo:** `FTR`, `FTHG` y `FTAG` pueden utilizarse para construir diferentes objetivos predictivos, dependiendo de si se busca predecir el resultado o la cantidad de goles.
- **Variables posteriores al partido:** las estadísticas como `HS`, `AS`, `HST`, `AST`, `HC`, `AC`, `HY` y `HR` se generan durante el encuentro. No deben utilizarse como predictores de un partido antes de que se dispute.
- **Variables de resultado:** `FTHG`, `FTAG`, `FTR`, `HTHG`, `HTAG` y `HTR` contienen información del resultado del encuentro. Su uso como predictores debe evitarse cuando el objetivo sea anticipar ese mismo partido.
- **Cuotas de cierre:** las variables que contienen `C` suelen representar información del mercado próxima al inicio del partido. Pueden ser útiles como variables predictoras, siempre que el momento de disponibilidad sea compatible con el escenario de predicción.
- **Datos faltantes:** no todas las temporadas, ligas o proveedores contienen necesariamente todas las variables. Es importante revisar la disponibilidad y consistencia de las columnas antes de entrenar modelos.
- **Cuotas de apuestas:** representan estimaciones del mercado y no probabilidades directas. Para convertir una cuota decimal en una probabilidad implícita inicial se utiliza \(1 / \text{cuota}\), aunque es necesario considerar el margen de la casa de apuestas.
- **Codificación:** conviene revisar los nombres de las columnas para eliminar caracteres extraños derivados de la codificación de los archivos CSV.

**Nota sobre nomenclatura:** las descripciones de proveedores y abreviaturas especiales deben verificarse contra los encabezados y la documentación de cada archivo de origen. La presencia de una columna no garantiza que esté disponible para todas las temporadas o ligas.