from Network_Security.constants import Training_pipeline
from Network_Security.components.data_validation import DataValidation
from Network_Security.components.data_transformation import DataTransformation
from Network_Security.components.data_ingestion import DataIngestion
from Network_Security.Exception.exception import NetworkSecurityException
from Network_Security.logging.logger import logging
from Network_Security.Entity.config_entity import DataIngestonConfig, trainigPipelineConfig,DataValidationConfig,DataTransformationConfig
import sys

if __name__ == '__main__':
    try:
        trainingpipelineconfig = trainigPipelineConfig()
        data_ingestion_config = DataIngestonConfig(trainingpipelineconfig)
        data_ingestion = DataIngestion(data_ingestion_config)
        logging.info("Initiating Data Ingestion...")
        dataingestionartifact = data_ingestion.initiate_data_ingestion()
        print(dataingestionartifact)
        data_validation_config = DataValidationConfig(trainingpipelineconfig)
        data_validation = DataValidation(dataingestionartifact, data_validation_config)
        logging.info('Initiate the data Validation')
        data_validation_artifact = data_validation.initiate_data_validation()
        print(data_validation_artifact)
        data_transformation_config=DataTransformationConfig(trainingpipelineconfig)
        logging.info('Data Transformation started ')
        data_transformation=DataTransformation(data_validation_artifact,data_transformation_config)
        data_transformation_artifact = data_transformation.initiate_data_transformation()
        print(data_transformation_artifact)
        logging.info('Data Transformation completed')
    except Exception as e:
        raise NetworkSecurityException(e, sys)
