from pathlib import Path

import pandas as pd
import pytest
from ensure import EnsureError

from mlProject.utils.common import read_yaml, create_directories, save_json, load_json, save_bin, load_bin, get_size
from mlProject.config.configuration import ConfigurationManager
from mlProject.components.data_ingestion import DataIngestion
from mlProject.components.data_validation import DataValidation
from mlProject.components.data_transformation import DataTransformation
from mlProject.components.model_trainer import ModelTrainer
from mlProject.components.model_evaluation import ModelEvaluation


def test_common_utils(tmp_path):
    assert read_yaml(Path("params.yaml")).ElasticNet.alpha > 0
    create_directories([str(tmp_path / "a")], verbose=False)
    assert (tmp_path / "a").is_dir()
    save_json(tmp_path / "m.json", {"x": 1})
    assert load_json(tmp_path / "m.json").x == 1
    save_bin({"k": 2}, tmp_path / "b.bin")
    assert load_bin(tmp_path / "b.bin") == {"k": 2}
    assert get_size(tmp_path / "b.bin").startswith("~")
    with pytest.raises(EnsureError):
        save_json("not_a_path", {})


def test_data_ingestion():
    cfg = ConfigurationManager().get_data_ingestion_config()
    di = DataIngestion(cfg)
    di.download_file()
    di.extract_zip_file()
    assert (cfg.unzip_dir / "winequality-red.csv").exists()


def test_data_validation():
    cfg = ConfigurationManager().get_data_validation_config()
    assert DataValidation(cfg).validate_all_columns() is True
    assert open(cfg.STATUS_FILE).read().strip() == "Validation status: True"


def test_data_transformation():
    cfg = ConfigurationManager().get_data_transformation_config()
    DataTransformation(cfg).train_test_spliting()
    train = pd.read_csv(cfg.root_dir / "train.csv")
    test = pd.read_csv(cfg.root_dir / "test.csv")
    assert len(train) + len(test) == 1599 and train.shape[1] == 12
    assert (cfg.root_dir / "preprocessor.joblib").exists()


def test_model_trainer():
    cfg = ConfigurationManager().get_model_trainer_config()
    ModelTrainer(cfg).train()
    assert (cfg.root_dir / cfg.model_name).exists()


def test_model_evaluation(tmp_path):
    cfg = ConfigurationManager().get_model_evaluation_config()
    me = ModelEvaluation(cfg)
    rmse, mae, r2 = me.eval_metrics([1.0, 2.0, 3.0], [1.0, 2.0, 4.0])
    assert round(rmse, 3) == 0.577 and round(mae, 3) == 0.333 and r2 == pytest.approx(0.5)
