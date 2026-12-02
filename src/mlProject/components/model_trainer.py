import joblib
import pandas as pd
from sklearn.linear_model import ElasticNet

from mlProject import logger
from mlProject.entity.config_entity import ModelTrainerConfig


class ModelTrainer:
    def __init__(self, config: ModelTrainerConfig):
        self.config = config

    def train(self):
        train = pd.read_csv(self.config.train_data_path)
        test = pd.read_csv(self.config.test_data_path)

        train_x = train.drop(columns=[self.config.target_column])
        train_y = train[self.config.target_column]
        # test is loaded to confirm it is available alongside train
        logger.info(f"Train shape: {train.shape}, test shape: {test.shape}")

        model = ElasticNet(
            alpha=self.config.alpha,
            l1_ratio=self.config.l1_ratio,
            random_state=42,
        )
        model.fit(train_x, train_y)

        joblib.dump(model, self.config.root_dir / self.config.model_name)
        logger.info(f"Model saved at: {self.config.root_dir / self.config.model_name}")
