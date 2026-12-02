import pandas as pd

from mlProject import logger
from mlProject.entity.config_entity import DataValidationConfig


class DataValidation:
    def __init__(self, config: DataValidationConfig):
        self.config = config

    def validate_all_columns(self) -> bool:
        data = pd.read_csv(self.config.unzip_data_dir)
        schema = self.config.all_schema

        validation_status = all(
            col in schema and str(dtype) == schema[col]
            for col, dtype in data.dtypes.items()
        )

        with open(self.config.STATUS_FILE, "w") as f:
            f.write(f"Validation status: {validation_status}")
        logger.info(f"Validation status: {validation_status}")

        return validation_status
