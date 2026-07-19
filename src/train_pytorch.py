import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

import mlflow

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import roc_auc_score, recall_score, precision_score, accuracy_score

from data import load_data

# Reproducibility: fix the random seeds so results are the same each run
torch.manual_seed(42)
np.random.seed(42)

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("churn-prediction")   # same experiment as the baseline

# ---- 1. Data (same source and split as the baseline) ----
df = load_data()
y = df["Churn"]
X = df.drop(columns=["Churn"])

numeric_cols = X.select_dtypes(include="number").columns.tolist()
categorical_cols = X.select_dtypes(include="object").columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# ---- 2. Preprocess into numeric arrays (PyTorch only accepts numbers) ----
preprocess = ColumnTransformer(transformers=[
    ("num", StandardScaler(), numeric_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols),
])
# fit_transform learns the scaling/encoding from TRAIN only, then applies it
X_train_p = preprocess.fit_transform(X_train).astype("float32")
X_test_p = preprocess.transform(X_test).astype("float32")   # transform only — no re-fitting
n_features = X_train_p.shape[1]
print("Feature count after preprocessing:", n_features)

# ---- 3. Wrap training data in a DataLoader (feeds the loop in mini-batches) ----
train_ds = TensorDataset(
    torch.tensor(X_train_p),
    torch.tensor(y_train.values, dtype=torch.float32).unsqueeze(1),  # shape (N, 1)
)
train_dl = DataLoader(train_ds, batch_size=64, shuffle=True)

# Handle class imbalance: tell the loss to weight the rare "churn" class more.
# This is PyTorch's equivalent of sklearn's class_weight="balanced".
pos_weight = torch.tensor(
    [(y_train == 0).sum() / (y_train == 1).sum()], dtype=torch.float32
)

# ---- 4. Define the network ----
class ChurnMLP(nn.Module):
    def __init__(self, n_inputs):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_inputs, 32),  # input layer -> 32 hidden units
            nn.ReLU(),                # non-linearity
            nn.Dropout(0.3),          # randomly zero 30% of units -> fights overfitting
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),         # -> a single number (the churn "logit")
        )

    def forward(self, x):
        return self.net(x)

model = ChurnMLP(n_features)
loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)   # good for binary + imbalance
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# ---- 5. THE TRAINING LOOP (the whole point of today) ----
EPOCHS = 30
with mlflow.start_run(run_name="pytorch-mlp"):
    for epoch in range(EPOCHS):
        model.train()               # training mode (Dropout active)
        epoch_loss = 0.0
        for xb, yb in train_dl:     # one mini-batch at a time
            optimizer.zero_grad()   # clear gradients from the previous step
            logits = model(xb)      # 1. forward pass -> predictions
            loss = loss_fn(logits, yb)  # 2. how wrong are we?
            loss.backward()         # 3. compute each weight's contribution to the error
            optimizer.step()        # 4. nudge the weights to reduce the error
            epoch_loss += loss.item()
        if (epoch + 1) % 5 == 0:
            print(f"epoch {epoch+1:02d}  avg loss {epoch_loss/len(train_dl):.4f}")

    # ---- 6. Evaluate on the held-out test set ----
    model.eval()                    # eval mode (Dropout off)
    with torch.no_grad():           # no gradient tracking needed for inference
        test_logits = model(torch.tensor(X_test_p))
        y_proba = torch.sigmoid(test_logits).numpy().ravel()  # logits -> probabilities
    y_pred = (y_proba >= 0.5).astype(int)

    metrics = {
        "roc_auc": roc_auc_score(y_test, y_proba),
        "accuracy": accuracy_score(y_test, y_pred),
        "churn_recall": recall_score(y_test, y_pred, pos_label=1),
        "churn_precision": precision_score(y_test, y_pred, pos_label=1),
    }
    for name, value in metrics.items():
        print(f"{name}: {value:.3f}")

    # ---- 7. Log to MLflow (params + metrics + the saved weights) ----
    mlflow.log_params({"model_type": "pytorch_mlp", "epochs": EPOCHS,
                       "batch_size": 64, "lr": 0.001, "hidden": "32-16"})
    mlflow.log_metrics(metrics)
    torch.save(model.state_dict(), "mlp.pt")   # standard PyTorch save format
    mlflow.log_artifact("mlp.pt")              # attach the weights to this run
    print("\nLogged PyTorch run to MLflow.")