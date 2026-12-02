# ML-project-with-MLflow

[![CI](https://github.com/AbderrahmenElloumi/ML-project-with-MLflow/actions/workflows/main.yml/badge.svg)](https://github.com/AbderrahmenElloumi/ML-project-with-MLflow/actions/workflows/main.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

End-to-end MLOps project that predicts red wine quality (regression) from 11 physicochemical features of the UCI Wine Quality dataset (1599 samples). It is organised as a modular five-stage pipeline, with experiment tracking and a model registry handled by MLflow, a Flask web app for serving predictions, a Docker image, and a GitHub Actions CI workflow.

This is a university project, built for the MLOps course (TP 7).

## Pipeline overview

```mermaid
flowchart LR
    A[1. Data ingestion] --> B[2. Data validation]
    B --> C[3. Data transformation]
    C --> D[4. Model trainer]
    D --> E[5. Model evaluation]
    E --> F[(MLflow tracking<br/>and model registry)]
    D --> G[model.joblib]
    G --> H[Flask app<br/>/predict]
```

1. **Data ingestion**: downloads and unzips the dataset.
2. **Data validation**: checks the CSV columns and types against `schema.yaml`.
3. **Data transformation**: splits the data 75/25 into train and test sets and standardises the features (`StandardScaler` fitted on train only, saved as `preprocessor.joblib` for prediction).
4. **Model trainer**: fits an ElasticNet model with the hyperparameters in `params.yaml`.
5. **Model evaluation**: computes RMSE, MAE and R2, saves `metrics.json`, and logs parameters, metrics and the model to MLflow (registered as `ElasticNetWineModel` when the tracking backend supports a registry, e.g. SQLite).

## Project structure

```text
.
├── config/config.yaml        # Paths and URLs for each pipeline stage
├── params.yaml               # Model hyperparameters
├── schema.yaml               # Expected columns, types and target
├── main.py                   # Runs the full pipeline
├── app.py                    # Flask web app (train and predict)
├── test.py                   # Pytest test suite
├── template.py               # Project scaffolding script
├── setup.py                  # Package definition (mlProject)
├── Dockerfile                # Container image for the web app
├── templates/                # HTML templates for the web app
├── research/                 # Exploratory notebooks, one per stage
├── data/                     # Source dataset archive
├── artifacts/                # Generated outputs (data, model, metrics), git-ignored
├── .github/workflows/        # CI workflow
└── src/mlProject/
    ├── components/           # Stage logic (ingestion, validation, ...)
    ├── config/               # ConfigurationManager
    ├── constants/            # Paths to the YAML files
    ├── entity/               # Typed config dataclasses
    ├── pipeline/             # Stage runners and prediction pipeline
    └── utils/                # Shared helpers (YAML, JSON, joblib, ...)
```

## Tech stack

Python, pandas, NumPy, scikit-learn, MLflow, Flask, Docker, GitHub Actions, pytest.

## Getting started

```bash
git clone https://github.com/AbderrahmenElloumi/ML-project-with-MLflow.git
cd ML-project-with-MLflow
pip install -r requirements.txt
```

`requirements.txt` also installs the local `mlProject` package in editable mode (`-e .`). The project was developed on Python 3.14; CI and the Docker image use Python 3.12.

## Usage

### Run the pipeline

```bash
python main.py
```

A single stage can be run on its own, for example:

```bash
python -m mlProject.pipeline.stage_01_data_ingestion
```

Stages are `stage_01_data_ingestion` through `stage_05_model_evaluation` and must be run in order the first time, since each reads the previous stage's artifacts.

### Run the tests

```bash
pip install pytest
python -m pytest test.py -q
```

### MLflow UI

By default runs are tracked in a local SQLite database (`mlflow.db`):

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Then open http://127.0.0.1:5000.

To log to a remote server instead (for example DagsHub), set these environment variables before running the pipeline:

```bash
export MLFLOW_TRACKING_URI=<tracking-server-uri>
export MLFLOW_TRACKING_USERNAME=<username>
export MLFLOW_TRACKING_PASSWORD=<token>
```

### Web app

```bash
python app.py
```

Open http://localhost:8080.

| Route      | Method    | Description                                          |
| ---------- | --------- | ---------------------------------------------------- |
| `/`        | GET       | Input form                                           |
| `/train`   | GET       | Runs `main.py` to retrain the model                  |
| `/predict` | GET, POST | Predicts quality from the 11 features (form POST)    |

### Docker

```bash
docker build -t ml-project .
docker run -p 8080:8080 ml-project
```

## Configuration

| File                 | Content                                                              |
| -------------------- | -------------------------------------------------------------------- |
| `config/config.yaml` | Data source URL, input and output paths, and model file name per stage |
| `params.yaml`        | ElasticNet hyperparameters (`alpha`, `l1_ratio`)                     |
| `schema.yaml`        | Column names and dtypes used for validation, and the target column (`quality`) |

## Development workflow

When adding or changing a stage, update in this order:

1. YAML files (`config/config.yaml`, `schema.yaml`, `params.yaml`)
2. Entities (`src/mlProject/entity/config_entity.py`)
3. Configuration manager (`src/mlProject/config/configuration.py`)
4. Components (`src/mlProject/components/`)
5. Pipelines (`src/mlProject/pipeline/`)
6. `main.py`
7. `app.py` (Flask UI)

## Experiment results

Distinct ElasticNet runs logged to the `wine-quality-elasticnet` experiment, evaluated on the held-out test set:

| alpha    | l1_ratio | RMSE       | MAE        | R2         |
| -------- | -------- | ---------- | ---------- | ---------- |
| **0.01** | **0.9**  | **0.6258** | **0.5039** | **0.3669** |
| 0.05     | 0.2      | 0.6269     | 0.5060     | 0.3648     |
| 0.2      | 0.1      | 0.6343     | 0.5163     | 0.3495     |
| 0.1      | 0.5      | 0.6416     | 0.5250     | 0.3345     |
| 0.5      | 0.5      | 0.7325     | 0.6156     | 0.1325     |

The best configuration (`alpha=0.01`, `l1_ratio=0.9`) is the one set in `params.yaml`.

## Continuous integration

The GitHub Actions workflow (`.github/workflows/main.yml`) runs on pushes to `main` (ignoring changes to `README.md`) and on manual dispatch. It:

1. Installs dependencies on Python 3.12.
2. Runs the training pipeline (`python main.py`).
3. Runs the tests (`python -m pytest test.py -q`).
4. Builds the Docker image.

Pushing the image to AWS ECR and deploying to EC2 are not included.

## License

Released under the [MIT License](LICENSE).
