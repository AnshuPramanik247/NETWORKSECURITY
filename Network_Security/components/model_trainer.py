import os
import sys

import mlflow
import mlflow.sklearn
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from Network_Security.constants.Training_pipeline import (
    MODEL_FILE_NAME,
    PIPELINE_NAME,
    SAVED_MODEL_DIR,
)
from Network_Security.Entity.artifact_entity import (
    DataTransformationArtifact,
    ModelTrainerArtifact,
)
from Network_Security.Entity.config_entity import ModelTrainerConfig
from Network_Security.Exception.exception import NetworkSecurityException
from Network_Security.logging.logger import logging
from Network_Security.utils.main_utils.utils import (
    evaluate_models,
    load_numpy_array_data,
    load_object,
    save_object,
)
from Network_Security.utils.ml_utils.metric.classification_metric import (
    get_classification_score,
)
from Network_Security.utils.ml_utils.model.estimator import NetworkModel


class ModelTrainer:
    def __init__(
        self,
        data_transformation_artifact: DataTransformationArtifact,
        model_trainer_config: ModelTrainerConfig,
    ):
        try:
            self.data_transformation_artifact = data_transformation_artifact
            self.model_trainer_config = model_trainer_config
        except Exception as e:
            raise NetworkSecurityException(e, sys) from e

    def track_mlflow(self, best_model, classificationmetric):
        """Log F1, precision, recall metrics and the trained model to MLflow."""
        try:
            tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
            if tracking_uri:
                mlflow.set_tracking_uri(tracking_uri)

            mlflow.set_experiment(PIPELINE_NAME)

            with mlflow.start_run():
                f1_score = classificationmetric.f1_score
                precision_score = classificationmetric.precision_score
                recall_score = classificationmetric.recall_score

                mlflow.log_metric("f1_score", f1_score)
                mlflow.log_metric("precision", precision_score)
                mlflow.log_metric("recall_score", recall_score)
                mlflow.sklearn.log_model(
                    best_model,
                    name="model",
                    serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
                )
        except Exception as e:
            raise NetworkSecurityException(e, sys) from e

    def train_model(self, X_train, y_train, x_test, y_test) -> ModelTrainerArtifact:
        try:
            models = {
                "Random Forest": RandomForestClassifier(verbose=1, random_state=42),
                "Decision Tree": DecisionTreeClassifier(random_state=42),
                "Gradient Boosting": GradientBoostingClassifier(verbose=1, random_state=42),
                "Logistic Regression": LogisticRegression(verbose=1, max_iter=1000),
                "AdaBoost": AdaBoostClassifier(random_state=42),
            }
            params = {
                "Decision Tree": {
                    "criterion": ["gini", "entropy"],
                },
                "Random Forest": {
                    "n_estimators": [8,16,32,64,128],
                },
                "Gradient Boosting": {
                    "learning_rate": [0.1,.01,.05,.001],
                    "subsample":[0.6,0.7,0.75,0.8,0.85,0.9],
                    "n_estimators": [32, 64],
                },
                "Logistic Regression": {
                    "C": [0.1, 1.0, 10.0],
                },
                "AdaBoost": {
                    "learning_rate": [0.1, 0.5, 1.0,.001],
                    "n_estimators": [8,16,32,64,128,256],
                },
            }

            model_report: dict = evaluate_models(
                X_train=X_train,
                y_train=y_train,
                X_test=x_test,
                y_test=y_test,
                models=models,
                param=params,
            )

            best_model_score = max(model_report.values())
            best_model_name = max(model_report, key=model_report.__getitem__)
            best_model = models[best_model_name]
            logging.info(f"Best model found: {best_model_name} with test score: {best_model_score}")

            if best_model_score < self.model_trainer_config.expected_accuracy:
                raise NetworkSecurityException(
                    ValueError(
                        f"No best model found with score more than expected accuracy "
                        f"({best_model_score:.4f} < {self.model_trainer_config.expected_accuracy})"
                    ),
                    sys,
                )

            y_train_pred = best_model.predict(X_train)
            classification_train_metric = get_classification_score(
                y_true=y_train, y_pred=y_train_pred
            )

            y_test_pred = best_model.predict(x_test)
            classification_test_metric = get_classification_score(
                y_true=y_test, y_pred=y_test_pred
            )

            score_diff = abs(
                classification_train_metric.f1_score - classification_test_metric.f1_score
            )
            if score_diff > self.model_trainer_config.overfitting_underfitting_threshold:
                logging.warning(
                    f"Train/test F1 score difference ({score_diff:.4f}) exceeds threshold "
                    f"({self.model_trainer_config.overfitting_underfitting_threshold})."
                )

            preprocessor = load_object(
                file_path=self.data_transformation_artifact.transformed_object_file_path
            )
            model_dir_path = os.path.dirname(
                self.model_trainer_config.trained_model_file_path
            )
            os.makedirs(model_dir_path, exist_ok=True)

            network_model = NetworkModel(preprocessor=preprocessor, model=best_model)
            save_object(
                self.model_trainer_config.trained_model_file_path, obj=network_model
            )
            save_object(
                os.path.join(SAVED_MODEL_DIR, MODEL_FILE_NAME),
                obj=network_model,
            )
            save_object("final_model/model.pkl", obj=best_model)

            # Track the MLflow experiments for train and test metrics
            self.track_mlflow(best_model, classification_train_metric)
            self.track_mlflow(best_model, classification_test_metric)

            model_trainer_artifact = ModelTrainerArtifact(
                trained_model_file_path=self.model_trainer_config.trained_model_file_path,
                train_metric_artifact=classification_train_metric,
                test_metric_artifact=classification_test_metric,
            )
            logging.info(f"Model trainer artifact: {model_trainer_artifact}")
            return model_trainer_artifact
        except Exception as e:
            raise NetworkSecurityException(e, sys) from e

    def initiate_model_trainer(self) -> ModelTrainerArtifact:
        try:
            train_file_path = self.data_transformation_artifact.transformed_train_file_path
            test_file_path = self.data_transformation_artifact.transformed_test_file_path

            train_arr = load_numpy_array_data(train_file_path)
            test_arr = load_numpy_array_data(test_file_path)

            x_train, y_train, x_test, y_test = (
                train_arr[:, :-1],
                train_arr[:, -1],
                test_arr[:, :-1],
                test_arr[:, -1],
            )

            return self.train_model(x_train, y_train, x_test, y_test)
        except Exception as e:
            raise NetworkSecurityException(e, sys) from e
