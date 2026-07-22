import os
import joblib
import mlflow
import mlflow.sklearn

mlflow.set_tracking_uri("sqlite:///mlflow.db")

model = mlflow.sklearn.load_model("models:/churn-model/latest")
os.makedirs("artifacts", exist_ok=True)
joblib.dump(model, "artifacts/model.joblib")
print("Exported latest registered model to artifacts/model.joblib")