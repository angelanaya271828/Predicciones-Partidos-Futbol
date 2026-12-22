"""Modelo pyfunc (models-from-code) para modelos de scikit-learn con probabilidades 1X2.

Gemelo de pyfunc_model.py (XGBoost): misma salida (prob_local, prob_empate,
prob_visitante), así que la app y `registry.py status` no distinguen la familia.
Carga el Pipeline de sklearn guardado con joblib. Autocontenido: no importa
nada del proyecto.
"""

import joblib
import mlflow
import pandas as pd
from mlflow.pyfunc import PythonModel

COLUMNAS_PROBA = ["prob_local", "prob_empate", "prob_visitante"]


class ClasificadorProbabilidadesSklearn1X2(PythonModel):
    def load_context(self, context):
        self.modelo = joblib.load(context.artifacts["sklearn_model"])
        self.columnas = list(self.modelo.feature_names_in_)

    def predict(self, context, model_input, params=None):
        X = model_input[self.columnas].astype("float64")
        proba = self.modelo.predict_proba(X)
        return pd.DataFrame(proba, columns=COLUMNAS_PROBA, index=model_input.index)


mlflow.models.set_model(ClasificadorProbabilidadesSklearn1X2())