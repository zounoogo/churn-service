import mlflow
import mlflow.sklearn

mlflow.set_tracking_uri("sqlite:///mlflow.db")

# Load version 1 of the registered model straight from the registry
model = mlflow.sklearn.load_model("models:/churn-model/1")
print("Loaded registered model:", type(model).__name__)
print("Pipeline steps:", [step for step, _ in model.steps])