import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, recall_score, precision_score, accuracy_score

from data import load_data

# NEW: point MLflow at an explicit store so the script and the UI always agree
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("churn-prediction")

# --- Data (same as day 3) ---
df = load_data()
y = df["Churn"]
X = df.drop(columns=["Churn"])

numeric_cols = X.select_dtypes(include="number").columns.tolist()
categorical_cols = X.select_dtypes(include="object").columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

preprocess = ColumnTransformer(transformers=[
    ("num", StandardScaler(), numeric_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols),
])

# --- Settings we want recorded ---
params = {"model_type": "logreg", "class_weight": "balanced", "max_iter": 1000}

# NEW: everything inside this block is logged as one "run"
with mlflow.start_run(run_name="baseline-logreg"):
    model = Pipeline(steps=[
        ("preprocess", preprocess),
        ("clf", LogisticRegression(max_iter=params["max_iter"],
                                   class_weight=params["class_weight"])),
    ])
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    metrics = {
        "roc_auc": roc_auc_score(y_test, y_proba),
        "accuracy": accuracy_score(y_test, y_pred),
        "churn_recall": recall_score(y_test, y_pred, pos_label=1),
        "churn_precision": precision_score(y_test, y_pred, pos_label=1),
    }
    for name, value in metrics.items():
        print(f"{name}: {value:.3f}")

    # NEW: log the settings, the scores, and the model itself
    mlflow.log_params(params)
    mlflow.log_metrics(metrics)
    mlflow.sklearn.log_model(
        model,
        name="model",
        registered_model_name="churn-model",   # NEW: promote to the registry
    )
    print("\nLogged run and registered model version.")