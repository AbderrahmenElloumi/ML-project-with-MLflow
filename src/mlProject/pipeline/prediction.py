from pathlib import Path

import joblib
import pandas as pd

FEATURES = [
    "fixed acidity",
    "volatile acidity",
    "citric acid",
    "residual sugar",
    "chlorides",
    "free sulfur dioxide",
    "total sulfur dioxide",
    "density",
    "pH",
    "sulphates",
    "alcohol",
]


class PredictionPipeline:
    def __init__(self):
        self.model = joblib.load(Path("artifacts/model_trainer/model.joblib"))
        self.scaler = joblib.load(Path("artifacts/data_transformation/preprocessor.joblib"))

    def predict(self, data):
        df = pd.DataFrame(data, columns=FEATURES)
        scaled = pd.DataFrame(self.scaler.transform(df), columns=FEATURES)
        return self.model.predict(scaled)
