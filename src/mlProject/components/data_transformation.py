import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from mlProject import logger
from mlProject.entity.config_entity import DataTransformationConfig
from mlProject.utils.common import save_bin


class DataTransformation:
    def __init__(self, config: DataTransformationConfig):
        self.config = config

    def train_test_spliting(self):
        data = pd.read_csv(self.config.data_path)

        train, test = train_test_split(data, test_size=0.25, random_state=42)

        # Scale features only (fit on train), keep the target "quality" unscaled.
        features = [c for c in data.columns if c != "quality"]
        scaler = StandardScaler()
        train[features] = scaler.fit_transform(train[features])
        test[features] = scaler.transform(test[features])

        train.to_csv(self.config.root_dir / "train.csv", index=False)
        test.to_csv(self.config.root_dir / "test.csv", index=False)
        save_bin(scaler, self.config.root_dir / "preprocessor.joblib")

        logger.info("Split data into training and test sets")
        logger.info(f"Train shape: {train.shape}")
        logger.info(f"Test shape: {test.shape}")
