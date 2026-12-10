# Network Security — End-to-End Phishing Detection System

An end-to-end **Machine Learning & MLOps** application that detects whether a URL is **Phishing (`0`)** or **Legitimate (`1`)** using 30 URL, domain, and security features. Instead of a standalone notebook, the project is built as a modular production pipeline with automated validation, experiment tracking, REST serving, Dockerization, and AWS CI/CD deployment.

---

## Architecture Flow

```mermaid
flowchart LR
    A[phisingData.csv] -->|ETL| B[(MongoDB Atlas)]
    B -->|80/20 Split| C[Data Validation<br/>Schema + KS Drift Test]
    C --> D[Data Transformation<br/>KNNImputer Pipeline]
    D --> E[Model Trainer<br/>5 Models + GridSearchCV]
    E -->|Metrics & Artifacts| F[MLflow]
    E -->|Model + Preprocessor| G[(AWS S3)]
    E --> H[FastAPI + Jinja2 App]
    H -->|GitHub Actions CI/CD| I[(Amazon ECR)]
    I -->|Self-Hosted Runner| J[AWS EC2 :8080]
```

---

## Tech Stack

| Category | Tools & Purpose |
|---|---|
| **Language & ML** | Python 3.13, `scikit-learn==1.9.1`, `numpy==2.5.5`, `scipy==1.18.1`, `pandas` |
| **Database** | MongoDB Atlas (`pymongo`, `certifi`) for storing ingested phishing records |
| **Experiment Tracking** | MLflow for logging `f1_score`, `precision`, `recall_score`, and model artifacts |
| **API & UI** | FastAPI, Uvicorn, Pydantic, Jinja2 (interactive web dashboard + Swagger API) |
| **Cloud & DevOps** | Docker, GitHub Actions, AWS S3 (`boto3`), Amazon ECR, AWS EC2 |

---

## How the Pipeline Works (Step-by-Step)

1. **ETL & Data Ingestion (`push_data.py`, `data_ingestion.py`)**
   - Pushes raw CSV records (`Network_data/phisingData.csv`) into **MongoDB Atlas** (`ANSHUAI.Networkdata`).
   - Fetches records during pipeline runs, drops `_id`, and performs an **80/20 train-test split** (`Train.csv`, `Test.csv`).

2. **Data Validation (`data_validation.py`, `Data_schema/schema.yaml`)**
   - Verifies that incoming datasets match the expected **31-column schema** (30 features + `Result`).
   - Runs a two-sample **Kolmogorov–Smirnov test** (`ks_2samp`, p-value threshold `0.05`) between train and test splits and writes `report.yaml` to catch data drift before training.

3. **Data Transformation (`data_transformation.py`)**
   - Converts target labels `-1 → 0` (Phishing) and `1 → 1` (Legitimate).
   - Fits a `KNNImputer(n_neighbors=3)` `Pipeline` on training features and exports `train.npy`, `test.npy`, and `final_model/preprocessor.pkl` so training and inference use the exact same preprocessing.

4. **Model Training & MLflow (`model_trainer.py`)**
   - Tunes **5 classifiers** using `GridSearchCV(cv=3)`: **Random Forest**, **Decision Tree**, **Gradient Boosting**, **Logistic Regression**, and **AdaBoost**.
   - Selects the top-scoring model (`RandomForestClassifier` in production), verifies it clears `expected_accuracy >= 0.6` and overfitting gap `<= 0.05`, wraps `(preprocessor, model)` in `NetworkModel`, logs train/test metrics to **MLflow**, and exports `final_model/model.pkl`.

5. **Cloud Sync & Deployment (`s3_syncer.py`, `Dockerfile`, `.github/workflows/main.yml`)**
   - **AWS S3:** Syncs timestamped `Artifacts/` and `final_model/` versions when `ENABLE_S3_SYNC=true`.
   - **CI/CD:** On push to `main`, GitHub Actions checks syntax/imports, verifies the Docker build, pushes the image to **Amazon ECR**, and deploys the container on **AWS EC2** (port `8080`).

---

## Core API Endpoints (`app.py`)

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/` | Web dashboard for training, CSV batch prediction, and single JSON testing |
| `GET` | `/health` | Container & model readiness health check |
| `POST` | `/predict/single` | Real-time JSON prediction with phishing/legitimate probabilities |
| `POST` | `/predict` | Upload a `.csv` file for batch prediction and downloadable results |
| `POST` | `/train` | Triggers the full end-to-end training pipeline and reloads the model |
| `GET` | `/docs` | Interactive Swagger API documentation |

---

## Quick Run (Local & Docker)

```bash
# Local Python
pip install -r requirements.txt
python app.py          # App: http://127.0.0.1:8080 | Docs: http://127.0.0.1:8080/docs

# Docker
docker build -t networksecurity:latest .
docker run -d -p 8080:8080 --env-file .env networksecurity:latest
```

*Requires a `.env` file with `MONGO_DB_URL`, `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `TRAINING_BUCKET_NAME`, and `ENABLE_S3_SYNC`.*
