from Network_Security.constants.Training_pipeline import DATA_INGESTION_INGESTED_DIR
from datetime import datetime
import os
from  Network_Security.constants import Training_pipeline

print(Training_pipeline.PIPELINE_NAME)
print(Training_pipeline.ARTIFACT_DIR)

class trainigPipelineConfig:
    def __init__(self,timestamp=datetime.now()):
        timestamp=timestamp.strftime("%m_%d_%Y_%H_%M_%S")
        self.pipeline_name=Training_pipeline.PIPELINE_NAME
        self.artifact_name=Training_pipeline.ARTIFACT_DIR
        self.artifact_dir=os.path.join(self.artifact_name,timestamp)
        self.model_dir=os.path.join("final_model")
        self.timestamp: str = timestamp

class DataIngestonConfig:
    def __init__(self,training_pipeline_confiig:trainigPipelineConfig):
        self.data_ingestion_dir:str=os.path.join(
            training_pipeline_confiig.artifact_dir,Training_pipeline.DATA_INGESTION_DIR_NAME
        )
        self.feature_store_file_path:str = os.path.join(self.data_ingestion_dir,Training_pipeline.DATA_INGESTION_FEATURE_STORE_DIR,Training_pipeline.FILE_NAME)

        self.training_file_path:str = os.path.join(self.data_ingestion_dir,Training_pipeline.DATA_INGESTION_INGESTED_DIR,Training_pipeline.TRAIN_FILE_NAME)

        self.testing_file_path:str = os.path.join(self.data_ingestion_dir,Training_pipeline.DATA_INGESTION_INGESTED_DIR,Training_pipeline.TEST_FILE_NAME)
        
        
        self.train_test_split_rato:float = Training_pipeline.DATA_INGESTION_TRAIN_TEST_SPLIT_RATIO
        self.collection_name:str = Training_pipeline.DATA_INGESTION_COLLECTION_NAME
        self.database_name:str =Training_pipeline.DATA_INGESTION_DATABASE_NAME

    
class DataValidationConfig:
    def __init__(self, training_pipeline_config: trainigPipelineConfig):
        self.data_validation_dir: str = os.path.join(
            training_pipeline_config.artifact_dir, Training_pipeline.DATA_VALIDATION_DIR_NAME
        )
        self.valid_data_dir: str = os.path.join(
            self.data_validation_dir, Training_pipeline.DATA_VALIDATION_VALID_DIR
        )
        self.invalid_data_dir: str = os.path.join(
            self.data_validation_dir, Training_pipeline.DATA_VALIDATION_INVALID_DIR
        )
        self.valid_train_file_path: str = os.path.join(
            self.valid_data_dir, Training_pipeline.TRAIN_FILE_NAME
        )
        self.valid_test_file_path: str = os.path.join(
            self.valid_data_dir, Training_pipeline.TEST_FILE_NAME
        )
        self.invalid_train_file_path: str = os.path.join(
            self.invalid_data_dir, Training_pipeline.TRAIN_FILE_NAME
        )
        self.invalid_test_file_path: str = os.path.join(
            self.invalid_data_dir, Training_pipeline.TEST_FILE_NAME
        )
        self.drift_report_file_path: str = os.path.join(
            self.data_validation_dir,
            Training_pipeline.DATA_VALIDATION_DRIFT_REPORT_DIR,
            Training_pipeline.DATA_VALIDATION_DRIFT_REPORT_FILE_NAME,
        )
        self.schema_file_path: str = Training_pipeline.SCHEMA_FILE_PATH


class DataTransformationConfig:
    def __init__(self, training_pipeline_config: trainigPipelineConfig):
        self.data_transformation_dir: str = os.path.join(
            training_pipeline_config.artifact_dir,
            Training_pipeline.DATA_TRANSFORMATION_DIR_NAME,
        )
        self.transformed_train_file_path: str = os.path.join(
            self.data_transformation_dir,
            Training_pipeline.DATA_TRANSFORMATION_TRANSFORMED_DATA_DIR,
            Training_pipeline.TRAIN_FILE_NAME.replace("csv", "npy"),
        )
        self.transformed_test_file_path: str = os.path.join(
            self.data_transformation_dir,
            Training_pipeline.DATA_TRANSFORMATION_TRANSFORMED_DATA_DIR,
            Training_pipeline.TEST_FILE_NAME.replace("csv", "npy"),
        )
        self.transformed_object_file_path: str = os.path.join(
            self.data_transformation_dir,
            Training_pipeline.DATA_TRANSFORMATION_TRANSFORMED_OBJECT_DIR,
            Training_pipeline.PREPROCESSING_OBJECT_FILE_NAME,
        )


class ModelTrainerConfig:
    def __init__(self, training_pipeline_config: trainigPipelineConfig):
        self.model_trainer_dir: str = os.path.join(
            training_pipeline_config.artifact_dir,
            Training_pipeline.MODEL_TRAINER_DIR_NAME,
        )
        self.trained_model_file_path: str = os.path.join(
            self.model_trainer_dir,
            Training_pipeline.MODEL_TRAINER_TRAINED_MODEL_DIR,
            Training_pipeline.MODEL_TRAINER_TRAINED_MODEL_NAME,
        )
        self.expected_accuracy: float = Training_pipeline.MODEL_TRAINER_EXPECTED_SCORE
        self.overfitting_underfitting_threshold: float = (
            Training_pipeline.MODEL_TRAINER_OVER_FITTING_UNDER_FITTING_THRESHOLD
        )


