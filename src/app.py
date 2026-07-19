from contextlib import asynccontextmanager

import pandas as pd
import mlflow
import mlflow.sklearn
from fastapi import FastAPI
from pydantic import BaseModel, Field

mlflow.set_tracking_uri("sqlite:///mlflow.db")
MODEL_URI = "models:/churn-model/latest"   # always the newest registered version

ml_models = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Runs ONCE at startup — load the model into memory
    ml_models["churn"] = mlflow.sklearn.load_model(MODEL_URI)
    print(f"Loaded model from {MODEL_URI}")
    yield
    # Runs at shutdown
    ml_models.clear()


app = FastAPI(
    title="Churn Prediction API",
    description="Predicts customer churn probability from account details.",
    version="1.0.0",
    lifespan=lifespan,
)


class Customer(BaseModel):
    """One customer's details. Field types are validated automatically."""
    gender: str = Field(examples=["Female"])
    SeniorCitizen: int = Field(examples=[0])
    Partner: str = Field(examples=["Yes"])
    Dependents: str = Field(examples=["No"])
    tenure: int = Field(examples=[12])
    PhoneService: str = Field(examples=["Yes"])
    MultipleLines: str = Field(examples=["No"])
    InternetService: str = Field(examples=["Fiber optic"])
    OnlineSecurity: str = Field(examples=["No"])
    OnlineBackup: str = Field(examples=["Yes"])
    DeviceProtection: str = Field(examples=["No"])
    TechSupport: str = Field(examples=["No"])
    StreamingTV: str = Field(examples=["Yes"])
    StreamingMovies: str = Field(examples=["No"])
    Contract: str = Field(examples=["Month-to-month"])
    PaperlessBilling: str = Field(examples=["Yes"])
    PaymentMethod: str = Field(examples=["Electronic check"])
    MonthlyCharges: float = Field(examples=[79.85])
    TotalCharges: float = Field(examples=[958.20])


class Prediction(BaseModel):
    churn_probability: float
    churn_prediction: int
    risk_level: str


@app.get("/health")
def health():
    """Liveness check — used by Docker and cloud platforms on days 7-8."""
    return {"status": "ok", "model_loaded": "churn" in ml_models}


@app.post("/predict", response_model=Prediction)
def predict(customer: Customer):
    # The pipeline expects a DataFrame with the same columns used in training
    df = pd.DataFrame([customer.model_dump()])
    proba = float(ml_models["churn"].predict_proba(df)[0, 1])
    return Prediction(
        churn_probability=round(proba, 4),
        churn_prediction=int(proba >= 0.5),
        risk_level="high" if proba >= 0.7 else "medium" if proba >= 0.4 else "low",
    )