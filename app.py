from contextlib import asynccontextmanager
import os
import sys
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.templating import Jinja2Templates
import mlflow
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from uvicorn import run as app_run

from Network_Security.constants.Training_pipeline import PIPELINE_NAME
from Network_Security.Exception.exception import NetworkSecurityException
from Network_Security.logging.logger import logging
from Network_Security.pipeline.batch_prediction import (
    BatchPredictionPipeline,
    LABEL_MAP,
    find_latest_test_file,
    get_expected_features,
)
from Network_Security.pipeline.training_pipeline import TrainingPipeline
from Network_Security.utils.ml_utils.model.estimator import NetworkModel

load_dotenv()

EXPECTED_FEATURES = get_expected_features()
batch_pipeline = BatchPredictionPipeline()


def _load_network_model() -> NetworkModel | None:
    if os.path.exists(batch_pipeline.preprocessor_path) and os.path.exists(batch_pipeline.model_path):
        return batch_pipeline.load_network_model()
    return None


def _get_network_model(request: Request) -> NetworkModel:
    network_model = getattr(request.app.state, "network_model", None)
    if network_model is None:
        network_model = _load_network_model()
        request.app.state.network_model = network_model
    if network_model is None:
        raise HTTPException(
            status_code=404,
            detail="Trained model files not found in final_model/. Run POST /train first.",
        )
    return network_model


def _get_latest_mlflow_metrics() -> dict | None:
    try:
        runs = mlflow.search_runs(experiment_names=[PIPELINE_NAME])
        if runs.empty:
            return None
        finished = runs[runs["status"] == "FINISHED"]
        if finished.empty:
            return None
        latest = finished.iloc[0]
        return {
            "run_id": latest.get("run_id"),
            "f1_score": latest.get("metrics.f1_score"),
            "precision": latest.get("metrics.precision"),
            "recall_score": latest.get("metrics.recall_score"),
        }
    except Exception:
        return None


def _render_batch_table(request: Request, result: dict, source_name: str) -> HTMLResponse:
    preview_limit = 200
    full_df: pd.DataFrame = result["dataframe"]
    preview_df = full_df.head(preview_limit)
    table_html = preview_df.to_html(classes="data-table", index=False)

    return templates.TemplateResponse(
        request=request,
        name="table.html",
        context={
            "table": table_html,
            "total_rows": result["total_rows"],
            "shown_rows": len(preview_df),
            "legitimate_count": result["legitimate_count"],
            "phishing_count": result["phishing_count"],
            "accuracy": result.get("accuracy"),
            "filename": source_name,
        },
    )


class PhishingFeatures(BaseModel):
    having_IP_Address: int = Field(..., ge=-1, le=1)
    URL_Length: int = Field(..., ge=-1, le=1)
    Shortining_Service: int = Field(..., ge=-1, le=1)
    having_At_Symbol: int = Field(..., ge=-1, le=1)
    double_slash_redirecting: int = Field(..., ge=-1, le=1)
    Prefix_Suffix: int = Field(..., ge=-1, le=1)
    having_Sub_Domain: int = Field(..., ge=-1, le=1)
    SSLfinal_State: int = Field(..., ge=-1, le=1)
    Domain_registeration_length: int = Field(..., ge=-1, le=1)
    Favicon: int = Field(..., ge=-1, le=1)
    port: int = Field(..., ge=-1, le=1)
    HTTPS_token: int = Field(..., ge=-1, le=1)
    Request_URL: int = Field(..., ge=-1, le=1)
    URL_of_Anchor: int = Field(..., ge=-1, le=1)
    Links_in_tags: int = Field(..., ge=-1, le=1)
    SFH: int = Field(..., ge=-1, le=1)
    Submitting_to_email: int = Field(..., ge=-1, le=1)
    Abnormal_URL: int = Field(..., ge=-1, le=1)
    Redirect: int = Field(..., ge=-1, le=1)
    on_mouseover: int = Field(..., ge=-1, le=1)
    RightClick: int = Field(..., ge=-1, le=1)
    popUpWidnow: int = Field(..., ge=-1, le=1)
    Iframe: int = Field(..., ge=-1, le=1)
    age_of_domain: int = Field(..., ge=-1, le=1)
    DNSRecord: int = Field(..., ge=-1, le=1)
    web_traffic: int = Field(..., ge=-1, le=1)
    Page_Rank: int = Field(..., ge=-1, le=1)
    Google_Index: int = Field(..., ge=-1, le=1)
    Links_pointing_to_page: int = Field(..., ge=-1, le=1)
    Statistical_report: int = Field(..., ge=-1, le=1)

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "having_IP_Address": 1,
                "URL_Length": 0,
                "Shortining_Service": -1,
                "having_At_Symbol": 1,
                "double_slash_redirecting": 1,
                "Prefix_Suffix": -1,
                "having_Sub_Domain": 1,
                "SSLfinal_State": 1,
                "Domain_registeration_length": -1,
                "Favicon": 1,
                "port": 1,
                "HTTPS_token": 1,
                "Request_URL": 1,
                "URL_of_Anchor": 0,
                "Links_in_tags": 0,
                "SFH": -1,
                "Submitting_to_email": 1,
                "Abnormal_URL": 1,
                "Redirect": 0,
                "on_mouseover": -1,
                "RightClick": 1,
                "popUpWidnow": -1,
                "Iframe": 1,
                "age_of_domain": -1,
                "DNSRecord": -1,
                "web_traffic": 0,
                "Page_Rank": -1,
                "Google_Index": 1,
                "Links_pointing_to_page": 1,
                "Statistical_report": 1,
            }
        }
    )


class SinglePredictionResponse(BaseModel):
    prediction: Literal[0, 1]
    label: str
    phishing_probability: float | None = None
    legitimate_probability: float | None = None


class BatchPredictionItem(BaseModel):
    row_index: int
    prediction: Literal[0, 1]
    label: str
    phishing_probability: float | None = None
    legitimate_probability: float | None = None


class BatchPredictionResponse(BaseModel):
    total_rows: int
    legitimate_count: int
    phishing_count: int
    predictions: list[BatchPredictionItem]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_type: str | None = None
    preprocessor_type: str | None = None


class ModelInfoResponse(BaseModel):
    model_loaded: bool
    model_type: str | None = None
    preprocessor_type: str | None = None
    feature_count: int
    expected_features: list[str]
    label_mapping: dict[int, str]
    latest_test_file: str | None = None
    latest_mlflow_run: dict | None = None


class TrainResponse(BaseModel):
    status: str
    trained_model_file_path: str
    train_f1_score: float
    test_f1_score: float
    test_precision_score: float
    test_recall_score: float


@asynccontextmanager
async def lifespan(fastapi_app: FastAPI):
    fastapi_app.state.network_model = _load_network_model()
    logging.info(
        f"Application startup complete. Model loaded: {fastapi_app.state.network_model is not None}"
    )
    yield


app = FastAPI(
    title="Network Security Phishing Detection API",
    description=(
        "End-to-end ML inference and training service for phishing URL detection "
        "powered by FastAPI, scikit-learn, and MLflow."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

templates = Jinja2Templates(directory="./templates")


@app.get("/", response_class=HTMLResponse, tags=["Dashboard"])
async def index(request: Request):
    network_model = getattr(request.app.state, "network_model", None) or _load_network_model()
    request.app.state.network_model = network_model
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "model_loaded": network_model is not None,
            "model_type": type(network_model.model).__name__ if network_model else None,
            "feature_count": len(EXPECTED_FEATURES),
            "latest_test_file": find_latest_test_file(),
            "mlflow_metrics": _get_latest_mlflow_metrics(),
        },
    )


@app.get("/health", response_model=HealthResponse, tags=["Monitoring"])
async def health(request: Request):
    network_model = getattr(request.app.state, "network_model", None) or _load_network_model()
    request.app.state.network_model = network_model
    return HealthResponse(
        status="ok",
        model_loaded=network_model is not None,
        model_type=type(network_model.model).__name__ if network_model else None,
        preprocessor_type=type(network_model.preprocessor).__name__ if network_model else None,
    )


@app.get("/model-info", response_model=ModelInfoResponse, tags=["Monitoring"])
async def model_info(request: Request):
    network_model = getattr(request.app.state, "network_model", None) or _load_network_model()
    request.app.state.network_model = network_model
    return ModelInfoResponse(
        model_loaded=network_model is not None,
        model_type=type(network_model.model).__name__ if network_model else None,
        preprocessor_type=type(network_model.preprocessor).__name__ if network_model else None,
        feature_count=len(EXPECTED_FEATURES),
        expected_features=EXPECTED_FEATURES,
        label_mapping=LABEL_MAP,
        latest_test_file=find_latest_test_file(),
        latest_mlflow_run=_get_latest_mlflow_metrics(),
    )


def _execute_training(request: Request) -> TrainResponse:
    logging.info("Training triggered via FastAPI /train endpoint")
    train_pipeline = TrainingPipeline()
    artifact = train_pipeline.run_pipeline()
    request.app.state.network_model = _load_network_model()
    return TrainResponse(
        status="Training is successful",
        trained_model_file_path=artifact.trained_model_file_path,
        train_f1_score=artifact.train_metric_artifact.f1_score,
        test_f1_score=artifact.test_metric_artifact.f1_score,
        test_precision_score=artifact.test_metric_artifact.precision_score,
        test_recall_score=artifact.test_metric_artifact.recall_score,
    )


@app.post("/train", response_model=TrainResponse, tags=["Pipeline"])
@app.get("/train", response_model=TrainResponse, tags=["Pipeline"])
def train_route(request: Request):
    try:
        return _execute_training(request)
    except Exception as e:
        err = NetworkSecurityException(e, sys)
        logging.error(str(err))
        raise HTTPException(status_code=500, detail=str(err))


@app.post("/predict/single", response_model=SinglePredictionResponse, tags=["Inference"])
async def predict_single(request: Request, payload: PhishingFeatures):
    try:
        network_model = _get_network_model(request)
        features_df = pd.DataFrame([payload.model_dump()])[EXPECTED_FEATURES]
        preds, phish_probs, legit_probs = batch_pipeline.predict_with_probabilities(
            network_model, features_df
        )
        pred = preds[0]
        return SinglePredictionResponse(
            prediction=pred,  # type: ignore[arg-type]
            label=LABEL_MAP.get(pred, str(pred)),
            phishing_probability=phish_probs[0],
            legitimate_probability=legit_probs[0],
        )
    except HTTPException:
        raise
    except Exception as e:
        raise NetworkSecurityException(e, sys)


@app.post("/predict/json", response_model=BatchPredictionResponse, tags=["Inference"])
async def predict_json(request: Request, payloads: list[PhishingFeatures]):
    try:
        if not payloads:
            raise HTTPException(status_code=422, detail="Payload list cannot be empty.")
        network_model = _get_network_model(request)
        features_df = pd.DataFrame([item.model_dump() for item in payloads])[EXPECTED_FEATURES]
        preds, phish_probs, legit_probs = batch_pipeline.predict_with_probabilities(
            network_model, features_df
        )

        items = [
            BatchPredictionItem(
                row_index=idx,
                prediction=pred,  # type: ignore[arg-type]
                label=LABEL_MAP.get(pred, str(pred)),
                phishing_probability=phish_probs[idx],
                legitimate_probability=legit_probs[idx],
            )
            for idx, pred in enumerate(preds)
        ]
        legit_count = sum(1 for p in preds if p == 1)
        phish_count = len(preds) - legit_count
        return BatchPredictionResponse(
            total_rows=len(preds),
            legitimate_count=legit_count,
            phishing_count=phish_count,
            predictions=items,
        )
    except HTTPException:
        raise
    except Exception as e:
        raise NetworkSecurityException(e, sys)


@app.post("/predict/test-data", response_class=HTMLResponse, tags=["Inference"])
@app.get("/predict/test-data", response_class=HTMLResponse, tags=["Inference"])
async def predict_test_data(request: Request):
    try:
        test_file = find_latest_test_file()
        if not test_file:
            raise HTTPException(
                status_code=404,
                detail="No Test.csv file found in Artifacts/. Run /train first.",
            )
        network_model = _get_network_model(request)
        result = batch_pipeline.run_batch_prediction(
            input_file_path=test_file, network_model=network_model
        )
        return _render_batch_table(request, result, source_name=test_file)
    except HTTPException:
        raise
    except Exception as e:
        raise NetworkSecurityException(e, sys)


@app.post("/predict", response_class=HTMLResponse, tags=["Inference"])
async def predict_route(request: Request, file: UploadFile = File(...)):
    try:
        if not file.filename or not file.filename.lower().endswith(".csv"):
            raise HTTPException(status_code=422, detail="Please upload a valid .csv file.")

        df = pd.read_csv(file.file)
        try:
            batch_pipeline.validate_features(df)
        except ValueError as ve:
            raise HTTPException(status_code=422, detail=str(ve))

        network_model = _get_network_model(request)
        result = batch_pipeline.predict_dataframe(df=df, network_model=network_model)
        return _render_batch_table(request, result, source_name=file.filename)
    except HTTPException:
        raise
    except Exception as e:
        raise NetworkSecurityException(e, sys)


@app.get("/predict/download", tags=["Inference"])
async def download_predictions():
    output_path = os.path.join(batch_pipeline.output_dir, "output.csv")
    if not os.path.exists(output_path):
        raise HTTPException(
            status_code=404,
            detail="No prediction output file found yet. Run /predict or /predict/test-data first.",
        )
    return FileResponse(
        path=output_path,
        media_type="text/csv",
        filename="prediction_output.csv",
    )


if __name__ == "__main__":
    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "8080"))
    app_run(app, host='0.0.0.0', port=port)
