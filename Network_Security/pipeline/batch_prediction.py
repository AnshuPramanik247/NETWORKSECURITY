import os
import sys

import pandas as pd

from Network_Security.constants.Training_pipeline import (
    ARTIFACT_DIR,
    DATA_INGESTION_DIR_NAME,
    DATA_INGESTION_INGESTED_DIR,
    DATA_VALIDATION_DIR_NAME,
    DATA_VALIDATION_VALID_DIR,
    MODEL_FILE_NAME,
    SCHEMA_FILE_PATH,
    TARGET_COLUMN,
    TEST_FILE_NAME,
)
from Network_Security.Exception.exception import NetworkSecurityException
from Network_Security.logging.logger import logging
from Network_Security.utils.main_utils.utils import load_object, read_yaml_file
from Network_Security.utils.ml_utils.model.estimator import NetworkModel

LABEL_MAP = {0: "Phishing", 1: "Legitimate"}

DEFAULT_FEATURES = [
    "having_IP_Address",
    "URL_Length",
    "Shortining_Service",
    "having_At_Symbol",
    "double_slash_redirecting",
    "Prefix_Suffix",
    "having_Sub_Domain",
    "SSLfinal_State",
    "Domain_registeration_length",
    "Favicon",
    "port",
    "HTTPS_token",
    "Request_URL",
    "URL_of_Anchor",
    "Links_in_tags",
    "SFH",
    "Submitting_to_email",
    "Abnormal_URL",
    "Redirect",
    "on_mouseover",
    "RightClick",
    "popUpWidnow",
    "Iframe",
    "age_of_domain",
    "DNSRecord",
    "web_traffic",
    "Page_Rank",
    "Google_Index",
    "Links_pointing_to_page",
    "Statistical_report",
]


def get_expected_features() -> list[str]:
    """Load expected feature column names from schema.yaml with safe fallback."""
    if os.path.exists(SCHEMA_FILE_PATH):
        schema = read_yaml_file(SCHEMA_FILE_PATH)
        cols = [list(item.keys())[0] for item in schema.get("columns", [])]
        features = [col for col in cols if col != TARGET_COLUMN]
        if features:
            return features
    return DEFAULT_FEATURES


def find_latest_test_file(artifact_root: str = ARTIFACT_DIR) -> str | None:
    """Return the path to the newest Test.csv generated in Artifacts."""
    if not os.path.isdir(artifact_root):
        return None

    run_dirs = [
        os.path.join(artifact_root, name)
        for name in os.listdir(artifact_root)
        if os.path.isdir(os.path.join(artifact_root, name))
    ]
    run_dirs.sort(key=os.path.getmtime, reverse=True)

    for run_dir in run_dirs:
        candidates = [
            os.path.join(
                run_dir,
                DATA_VALIDATION_DIR_NAME,
                DATA_VALIDATION_VALID_DIR,
                TEST_FILE_NAME,
            ),
            os.path.join(
                run_dir,
                DATA_INGESTION_DIR_NAME,
                DATA_INGESTION_INGESTED_DIR,
                TEST_FILE_NAME,
            ),
        ]
        for candidate in candidates:
            if os.path.isfile(candidate):
                return candidate
    return None


class BatchPredictionPipeline:
    """Runs batch inference on test or uploaded CSV data using final_model artifacts."""

    def __init__(
        self,
        preprocessor_path: str = os.path.join("final_model", "preprocessor.pkl"),
        model_path: str = os.path.join("final_model", MODEL_FILE_NAME),
        output_dir: str = "prediction_output",
    ):
        self.preprocessor_path = preprocessor_path
        self.model_path = model_path
        self.output_dir = output_dir
        self.expected_features = get_expected_features()

    def load_network_model(self) -> NetworkModel:
        try:
            if not os.path.exists(self.preprocessor_path) or not os.path.exists(self.model_path):
                raise FileNotFoundError(
                    f"Trained model artifacts missing ({self.preprocessor_path}, {self.model_path})."
                )
            preprocessor = load_object(self.preprocessor_path)
            model = load_object(self.model_path)
            return NetworkModel(preprocessor=preprocessor, model=model)
        except Exception as e:
            raise NetworkSecurityException(e, sys) from e

    def validate_features(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            raise ValueError("Input dataset is empty.")
        features_df = df.drop(columns=[TARGET_COLUMN]) if TARGET_COLUMN in df.columns else df.copy()
        missing_cols = [col for col in self.expected_features if col not in features_df.columns]
        if missing_cols:
            raise ValueError(f"Missing required feature columns: {missing_cols}")
        return features_df[self.expected_features]

    def predict_with_probabilities(
        self, network_model: NetworkModel, features_df: pd.DataFrame
    ) -> tuple[list[int], list[float | None], list[float | None]]:
        x_transformed = network_model.preprocessor.transform(features_df)
        raw_preds = network_model.model.predict(x_transformed)
        predictions = [int(p) for p in raw_preds]

        phishing_probs: list[float | None] = [None] * len(predictions)
        legit_probs: list[float | None] = [None] * len(predictions)

        if hasattr(network_model.model, "predict_proba"):
            probs = network_model.model.predict_proba(x_transformed)
            classes = list(network_model.model.classes_)
            phish_idx = classes.index(0) if 0 in classes else None
            legit_idx = classes.index(1) if 1 in classes else None
            for i, row_probs in enumerate(probs):
                if phish_idx is not None:
                    phishing_probs[i] = round(float(row_probs[phish_idx]), 4)
                if legit_idx is not None:
                    legit_probs[i] = round(float(row_probs[legit_idx]), 4)

        return predictions, phishing_probs, legit_probs

    def predict_dataframe(
        self,
        df: pd.DataFrame,
        network_model: NetworkModel | None = None,
        output_file_path: str | None = None,
    ) -> dict:
        try:
            active_model = network_model or self.load_network_model()
            features_df = self.validate_features(df)
            preds, phish_probs, legit_probs = self.predict_with_probabilities(
                active_model, features_df
            )

            result_df = df.copy()
            result_df.insert(0, "predicted_column", preds)
            result_df.insert(1, "prediction_label", [LABEL_MAP.get(p, str(p)) for p in preds])
            if any(p is not None for p in legit_probs):
                confidences = [
                    f"{(legit_probs[i] if preds[i] == 1 else phish_probs[i]):.2%}"
                    for i in range(len(preds))
                ]
                result_df.insert(2, "confidence", confidences)

            accuracy: float | None = None
            if TARGET_COLUMN in df.columns:
                actual = df[TARGET_COLUMN].replace(-1, 0).astype(int).tolist()
                matches = sum(1 for a, p in zip(actual, preds) if a == p)
                accuracy = round(matches / len(preds), 4)

            target_output = output_file_path or os.path.join(self.output_dir, "output.csv")
            os.makedirs(os.path.dirname(target_output), exist_ok=True)
            result_df.to_csv(target_output, index=False)

            legit_count = sum(1 for p in preds if p == 1)
            phish_count = len(preds) - legit_count

            return {
                "dataframe": result_df,
                "output_file_path": target_output,
                "total_rows": len(preds),
                "legitimate_count": legit_count,
                "phishing_count": phish_count,
                "accuracy": accuracy,
            }
        except Exception as e:
            raise NetworkSecurityException(e, sys) from e

    def run_batch_prediction(
        self,
        input_file_path: str | None = None,
        network_model: NetworkModel | None = None,
        output_file_path: str | None = None,
    ) -> dict:
        try:
            resolved_input = input_file_path or find_latest_test_file()
            if not resolved_input or not os.path.isfile(resolved_input):
                raise FileNotFoundError(
                    "No Test.csv dataset found in Artifacts/. Run training first or pass an input CSV."
                )

            logging.info(f"Running batch prediction on: {resolved_input}")
            df = pd.read_csv(resolved_input)
            result = self.predict_dataframe(
                df=df,
                network_model=network_model,
                output_file_path=output_file_path,
            )
            result["input_file_path"] = resolved_input
            logging.info(
                f"Batch prediction completed: {result['total_rows']} rows saved to {result['output_file_path']}"
            )
            return result
        except Exception as e:
            raise NetworkSecurityException(e, sys) from e


if __name__ == "__main__":
    pipeline = BatchPredictionPipeline()
    summary = pipeline.run_batch_prediction()
    print(
        f"Predicted {summary['total_rows']} rows from {summary['input_file_path']} "
        f"(Legitimate={summary['legitimate_count']}, Phishing={summary['phishing_count']}, "
        f"Accuracy={summary['accuracy']}) -> Saved to {summary['output_file_path']}"
    )
