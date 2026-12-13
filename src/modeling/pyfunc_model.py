"""Modelo pyfunc (models-from-code) que expone probabilidades 1X2.

El pyfunc de XGBoost devolvería solo la clase predicha. Para un modelo
probabilístico queremos las tres probabilidades, así que este wrapper carga
el modelo nativo (JSON) y devuelve un DataFrame con una columna por clase.

MLflow ejecuta este archivo al cargar el modelo; por eso es autocontenido
(no importa nada del proyecto).
"""

import mlflow
import pandas as pd
import xgboost as xgb
from mlflow.pyfunc import PythonModel

COLUMNAS_PROBA = ["prob_local", "prob_empate", "prob_visitante"]


class ClasificadorProbabilidades1X2(PythonModel):
    def load_context(self, context):
        self.modelo = xgb.XGBClassifier()
        self.modelo.load_model(context.artifacts["xgb_model"])
        self.columnas = list(self.modelo.get_booster().feature_names)

    def predict(self, context, model_input, params=None):
        X = model_input[self.columnas].astype("float64")
        proba = self.modelo.predict_proba(X)
        return pd.DataFrame(proba, columns=COLUMNAS_PROBA, index=model_input.index)


mlflow.models.set_model(ClasificadorProbabilidades1X2())