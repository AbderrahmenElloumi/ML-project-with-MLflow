import os

import numpy as np
from flask import Flask, render_template, request
from flask_cors import CORS

from mlProject.pipeline.prediction import PredictionPipeline

app = Flask(__name__)
CORS(app)

FIELDS = [
    "fixed_acidity",
    "volatile_acidity",
    "citric_acid",
    "residual_sugar",
    "chlorides",
    "free_sulfur_dioxide",
    "total_sulfur_dioxide",
    "density",
    "pH",
    "sulphates",
    "alcohol",
]


@app.route("/", methods=["GET"])
def homePage():
    return render_template("index.html")


@app.route("/train", methods=["GET"])
def training():
    os.system("python main.py")
    return "Training Successful!"


@app.route("/predict", methods=["POST", "GET"])
def index():
    if request.method == "POST":
        try:
            data = [float(request.form[f]) for f in FIELDS]
            data = np.array(data).reshape(1, 11)
            prediction = PredictionPipeline().predict(data)
            return render_template("results.html", prediction=round(float(prediction[0]), 2))
        except Exception as e:
            print("The Exception message is: ", e)
            return "something is wrong"
    return render_template("index.html")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080)
