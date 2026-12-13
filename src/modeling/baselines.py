"""Baselines de referencia: frecuencias de clase y regresión logística con Elo.

Se evalúan con el mismo walk-forward y el mismo test que el candidato, para
poder compararlos directamente. El baseline Elo es la vara que el candidato
debe superar para poder promoverse (ver registry.py).
"""

import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from src import config
from src.modeling.candidates import ResultadoModelo
from src.modeling.metrics import (
    calcular_metricas,
    calcular_metricas_por_clase,
    con_prefijo,
    promediar_metricas,
)
from src.modeling.validation import ContextoModelado, dividir_fold


class BaselinePrior:
    """Siempre predice las frecuencias de clase del train."""

    nombre = "prior"

    def fit(self, df, y):
        self.frecuencias_ = np.bincount(y, minlength=3) / len(y)
        return self

    def predict_proba(self, df):
        return np.tile(self.frecuencias_, (len(df), 1))


class BaselineEloLogit:
    """Regresión logística multinomial solo con la diferencia de Elo."""

    nombre = config.BASELINE_REFERENCE
    columna = "elo_rating_difference"

    def _x(self, df):
        if self.columna not in df.columns:
            raise ValueError(f"Falta la columna {self.columna} para el baseline Elo.")
        return df[[self.columna]].astype("float64").fillna(0.0)

    def fit(self, df, y):
        self.modelo_ = LogisticRegression(max_iter=1000).fit(self._x(df), y)
        return self

    def predict_proba(self, df):
        return self.modelo_.predict_proba(self._x(df))


BASELINES = {
    BaselinePrior.nombre: BaselinePrior,
    BaselineEloLogit.nombre: BaselineEloLogit,
}


def evaluar_baseline(fabrica, ctx: ContextoModelado, output_dir: Path) -> ResultadoModelo:
    """Walk-forward + test (solo reporte) de un baseline."""

    output_dir.mkdir(parents=True, exist_ok=True)

    por_fold = []
    for fold in ctx.folds:
        train, val = dividir_fold(ctx.pool, fold)
        modelo = fabrica().fit(train, train["target"].values)
        metricas = calcular_metricas(val["target"].values, modelo.predict_proba(val))
        metricas["temporada_val"] = int(fold["val"])
        por_fold.append(metricas)

    modelo = fabrica().fit(ctx.pool, ctx.pool["target"].values)
    proba_test = modelo.predict_proba(ctx.test)
    y_test = ctx.test["target"].values

    test_global = calcular_metricas(y_test, proba_test)
    test_por_clase = calcular_metricas_por_clase(y_test, proba_test)

    resumen_path = output_dir / "metricas_baseline.json"
    resumen_path.write_text(json.dumps({
        "validacion_por_fold": por_fold,
        "test": test_global,
        "test_por_clase": test_por_clase,
    }, indent=2, ensure_ascii=False) + "\n")

    nombre = fabrica.nombre

    return ResultadoModelo(
        model_name=nombre,
        metrics={
            **con_prefijo(promediar_metricas(por_fold), "validation_"),
            **con_prefijo(test_global, "test_"),
        },
        parameters={"baseline": nombre},
        artifacts=[resumen_path],
        fold_metrics=por_fold,
    )