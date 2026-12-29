<h1 align="center">Customer Churn Prediction Service</h1>

<p align="center">From raw data in PostgreSQL to a monitored, publicly deployed prediction API</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python_3.12-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/Docker-2496ED?style=flat-square&logo=docker&logoColor=white" alt="Docker">
  <img src="https://img.shields.io/badge/MLflow-0194E2?style=flat-square&logo=mlflow&logoColor=white" alt="MLflow">
  <img src="https://img.shields.io/badge/License_MIT-16a34a?style=flat-square" alt="License MIT">
</p>

<p align="center"><a href="https://churn-service-465y.onrender.com/docs">Live API</a> · <a href="#architecture">Architecture</a> · <a href="#modeling-approach--results">Results</a> · <a href="#running-it-locally">Run it locally</a></p>

> Hosted on Render's free tier: the first request may take about 60 s while the service wakes up.

## What this project demonstrates

This is a single repository that takes a supervised model through every stage of a production lifecycle:

- **Data** loaded from a real **PostgreSQL** database (not a CSV)
- **Two models** trained and compared: a scikit-learn baseline and a PyTorch neural network
- **Every experiment tracked** and the best model **registered** with MLflow
- **Predictions served** through a **FastAPI** endpoint with automatic input validation
- **Packaged in Docker** and **deployed** to a public HTTPS URL with continuous deployment on every push
- **Monitored for data drift** with Evidently

## Architecture

```mermaid
flowchart LR
    subgraph Training["Training (offline)"]
        DB[(PostgreSQL<br/>customers)] --> PREP[Clean &<br/>preprocess]
        PREP --> SK[scikit-learn<br/>Logistic Reg.]
        PREP --> PT[PyTorch<br/>MLP]
        SK --> ML[MLflow<br/>track + register]
        PT --> ML
    end

    ML --> EXP[Export<br/>model.joblib]

    subgraph Serving["Serving (production)"]
        EXP --> API[FastAPI<br/>/predict]
        API --> IMG[Docker image]
        IMG --> RENDER[Render<br/>public HTTPS API]
    end

    subgraph Monitoring["Monitoring (offline)"]
        DB -. reference .-> DRIFT[Evidently<br/>drift report]
    end
```

## Tech stack

| Layer | Tools |
|---|---|
| Data | PostgreSQL, SQLAlchemy, pandas |
| Modeling | scikit-learn, PyTorch |
| Experiment tracking | MLflow (tracking + model registry) |
| Serving | FastAPI, Uvicorn, Pydantic |
| Packaging & deploy | Docker, Render |
| Monitoring | Evidently |

## Dataset

[Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) — 7,043 customers, 19 features (contract type, tenure, monthly charges, services), binary churn label. Chosen because banks, insurers, and telecoms are the largest ML employers in the target market, and churn/retention is a canonical problem for them.

## Modeling approach & results

The interesting finding is a deliberate one: **the simpler model won.**

| Model | ROC-AUC | Churn recall | Notes |
|---|---|---|---|
| Logistic Regression (baseline) | `0.840` | `0.791` | Registered & deployed |
| PyTorch MLP | `0.839` | `0.791` | Benchmarked, not shipped |


On small, structured tabular data, a well-regularized linear model matches or beats a neural network while being far cheaper to serve and maintain. Shipping the logistic regression — and being able to explain *why* — is a deliberate engineering decision, not a limitation. Class imbalance (~27% churn) is handled with balanced class weighting so the model catches leavers rather than optimizing raw accuracy.

## Monitoring: data drift

A script compares incoming batches against the training distribution using Evidently. Demonstrated with two contrasting batches:

| Batch | Drifted columns | Interpretation |
|---|---|---|
| Random 30% sample | **0 / 19** | Looks like training data — no false alarm |
| New customers (tenure < 12) | **13 / 19** | Real distribution shift correctly detected |

![Drift report](docs/drift_report.png)

In production, a drift count over a threshold would trigger an alert to investigate or retrain.

## Using the live API

Interactive docs (easiest): open **https://churn-service-465y.onrender.com/docs** and use *Try it out* on `POST /predict`.

Or call it directly:

```bash
curl -X POST https://churn-service-465y.onrender.com/predict \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
    "tenure": 1, "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
    "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 79.85, "TotalCharges": 79.85
  }'
```

Response:

```json
{ "churn_probability": 0.61, "churn_prediction": 1, "risk_level": "medium" }
```

![API docs](docs/swagger.png)


## Running it locally

**Prerequisites:** Python 3.12, PostgreSQL, Docker.

```bash
# 1. Clone and set up the environment
git clone https://github.com/zounoogo/churn-service.git
cd churn-service
python -m venv .venv
.venv\Scripts\activate            # Windows
pip install -r requirements.txt

# 2. Configure database credentials
copy .env.example .env             # then edit .env with your Postgres password

# 3. Load data into Postgres (place the Kaggle CSV in data/ first)
python src/load_to_db.py

# 4. Train, track, and register the model
python src/train_baseline.py
python src/train_pytorch.py        # optional: the benchmark model
mlflow ui --backend-store-uri sqlite:///mlflow.db   # view experiments at :5000

# 5. Export the winning model and serve it
python src/export_model.py
uvicorn src.app:app --reload       # API at http://localhost:8000/docs

# 6. Run drift monitoring
python src/monitor_drift.py        # writes HTML reports to reports/
```

Or build and run the container:

```bash
docker build -t churn-api .
docker run -p 8000:8000 churn-api
```

## Project structure

```
churn-service/
├── src/
│   ├── data.py             # DB connection + data cleaning
│   ├── load_to_db.py       # CSV -> PostgreSQL
│   ├── train_baseline.py   # scikit-learn model + MLflow
│   ├── train_pytorch.py    # PyTorch MLP + MLflow
│   ├── export_model.py     # registry -> deployable model.joblib
│   ├── app.py              # FastAPI serving app
│   ├── monitor_drift.py    # Evidently drift reports
│   └── test_api.py         # API behavior test
├── artifacts/model.joblib  # exported model (baked into image)
├── Dockerfile
├── requirements.txt        # full dev dependencies
├── requirements-serve.txt  # minimal serving dependencies
└── README.md
```

## Known limitations & next steps

Honest scope, and what a production version would add:

- **No automated retraining** — drift is detected but retraining is manual. Next: a scheduled pipeline that retrains and re-registers when drift crosses a threshold.
- **No API authentication** — the endpoint is open. Next: API keys or OAuth.
- **Cold starts** — the free hosting tier sleeps after 15 min idle. A paid instance removes this.
- **Single model, single dataset** — the pipeline is dataset-agnostic and could swap in a harder problem (e.g. Home Credit Default Risk) with minimal change.
- **Tests are minimal** — a behavioral smoke test exists; next would be a full CI suite running on every push.

## License

MIT — see [LICENSE](LICENSE).
