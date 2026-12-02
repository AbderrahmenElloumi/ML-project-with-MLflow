from pathlib import Path

from mlProject import logger
from mlProject.config.configuration import ConfigurationManager
from mlProject.components.data_transformation import DataTransformation

STAGE_NAME = "Data Transformation stage"


class DataTransformationTrainingPipeline:
    def __init__(self):
        pass

    def main(self):
        config = ConfigurationManager()
        with open(Path(config.get_data_validation_config().STATUS_FILE)) as f:
            status = f.read().split(" ")[-1].strip()

        if status == "True":
            data_transformation = DataTransformation(config=config.get_data_transformation_config())
            data_transformation.train_test_spliting()
        else:
            raise Exception("You data schema is not valid")


if __name__ == '__main__':
    try:
        logger.info(f">>>>>> stage {STAGE_NAME} started <<<<<<")
        obj = DataTransformationTrainingPipeline()
        obj.main()
        logger.info(f">>>>>> stage {STAGE_NAME} completed <<<<<<\n\nx==========x")
    except Exception as e:
        logger.exception(e)
        raise e
