from datetime import datetime
import sys

from Network_Security.components.data_ingestion import DataIngestion
from Network_Security.components.data_transformation import DataTransformation
from Network_Security.components.data_validation import DataValidation
from Network_Security.components.model_trainer import ModelTrainer
from Network_Security.Entity.artifact_entity import (
    DataIngestionArtifact,
    DataTransformationArtifact,
    DataValidationArtifact,
    ModelTrainerArtifact,
)
from Network_Security.Entity.config_entity import (
    DataIngestonConfig,
    DataTransformationConfig,
    DataValidationConfig,
    ModelTrainerConfig,
    trainigPipelineConfig,
)
from Network_Security.Exception.exception import NetworkSecurityException
from Network_Security.logging.logger import logging


class TrainingPipeline:
    def __init__(self):
        self.training_pipeline_config = trainigPipelineConfig(timestamp=datetime.now())

    def start_data_ingestion(self) -> DataIngestionArtifact:
        try:
            self.data_ingestion_config = DataIngestonConfig(
                training_pipeline_confiig=self.training_pipeline_config
            )
            logging.info("Start data ingestion")
            data_ingestion = DataIngestion(
                data_ingestion_config=self.data_ingestion_config
            )
            data_ingestion_artifact = data_ingestion.initiate_data_ingestion()
            logging.info(
                f"Data ingestion completed and artifact: {data_ingestion_artifact}"
            )
            return data_ingestion_artifact
        except Exception as e:
            raise NetworkSecurityException(e, sys) from e

    def start_data_validation(
        self, data_ingestion_artifact: DataIngestionArtifact
    ) -> DataValidationArtifact:
        try:
            data_validation_config = DataValidationConfig(
                training_pipeline_config=self.training_pipeline_config
            )
            data_validation = DataValidation(
                data_ingestion_artifact=data_ingestion_artifact,
                data_validation_config=data_validation_config,
            )
            logging.info("Initiate the data validation")
            data_validation_artifact = data_validation.initiate_data_validation()
            logging.info(
                f"Data validation completed and artifact: {data_validation_artifact}"
            )
            return data_validation_artifact
        except Exception as e:
            raise NetworkSecurityException(e, sys) from e

    def start_data_transformation(
        self, data_validation_artifact: DataValidationArtifact
    ) -> DataTransformationArtifact:
        try:
            data_transformation_config = DataTransformationConfig(
                training_pipeline_config=self.training_pipeline_config
            )
            data_transformation = DataTransformation(
                data_validation_artifact=data_validation_artifact,
                data_transformation_config=data_transformation_config,
            )
            logging.info("Initiate the data transformation")
            data_transformation_artifact = (
                data_transformation.initiate_data_transformation()
            )
            logging.info(
                f"Data transformation completed and artifact: {data_transformation_artifact}"
            )
            return data_transformation_artifact
        except Exception as e:
            raise NetworkSecurityException(e, sys) from e

    def start_model_trainer(
        self, data_transformation_artifact: DataTransformationArtifact
    ) -> ModelTrainerArtifact:
        try:
            self.model_trainer_config = ModelTrainerConfig(
                training_pipeline_config=self.training_pipeline_config
            )
            model_trainer = ModelTrainer(
                data_transformation_artifact=data_transformation_artifact,
                model_trainer_config=self.model_trainer_config,
            )
            logging.info("Initiate the model trainer")
            model_trainer_artifact = model_trainer.initiate_model_trainer()
            logging.info(
                f"Model trainer completed and artifact: {model_trainer_artifact}"
            )
            return model_trainer_artifact
        except Exception as e:
            raise NetworkSecurityException(e, sys) from e

    def run_pipeline(self) -> ModelTrainerArtifact:
        try:
            data_ingestion_artifact = self.start_data_ingestion()
            data_validation_artifact = self.start_data_validation(
                data_ingestion_artifact=data_ingestion_artifact
            )
            data_transformation_artifact = self.start_data_transformation(
                data_validation_artifact=data_validation_artifact
            )
            model_trainer_artifact = self.start_model_trainer(
                data_transformation_artifact=data_transformation_artifact
            )
            return model_trainer_artifact
        except Exception as e:
            raise NetworkSecurityException(e, sys) from e


if __name__ == "__main__":
    training_pipeline = TrainingPipeline()
    training_pipeline.run_pipeline()
