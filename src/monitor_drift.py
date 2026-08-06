import os
from evidently import Report, Dataset, DataDefinition
from evidently.presets import DataDriftPreset

from data import load_data


def summarize(result, label):
    """Pull the drift verdict out of the report as plain numbers."""
    d = result.dict()
    for m in d["metrics"]:
        if "DriftedColumnsCount" in m["metric_name"]:
            count = int(m["value"]["count"])
            share = m["value"]["share"]
            print(f"[{label}] drifted columns: {count}  (share {share:.2f})")
            return count
    return None


def run_report(reference_df, current_df, num_cols, cat_cols, out_path, label):
    data_def = DataDefinition(numerical_columns=num_cols, categorical_columns=cat_cols)
    ref_ds = Dataset.from_pandas(reference_df, data_definition=data_def)
    cur_ds = Dataset.from_pandas(current_df, data_definition=data_def)

    report = Report(metrics=[DataDriftPreset()])
    result = report.run(reference_data=ref_ds, current_data=cur_ds)

    os.makedirs("reports", exist_ok=True)
    result.save_html(out_path)
    print(f"[{label}] saved report -> {out_path}")
    return summarize(result, label)


# --- Load real data; features only (drift is about inputs, not the label) ---
df = load_data().drop(columns=["Churn"])
num_cols = df.select_dtypes(include="number").columns.tolist()
cat_cols = df.select_dtypes(include="object").columns.tolist()

# Reference = the full training population the model learned from
reference = df

# Case A — a random recent batch (should look like the reference -> little drift)
current_stable = df.sample(frac=0.3, random_state=1)

# Case B — a recent batch dominated by NEW customers (tenure < 12).
# This is a real subpopulation, not invented data: newer signups genuinely
# differ in tenure, charges, and contract mix -> the model sees a shifted world.
current_new = df[df["tenure"] < 12]

print(f"reference rows: {len(reference)}, "
      f"stable batch: {len(current_stable)}, new-customer batch: {len(current_new)}\n")

run_report(reference, current_stable, num_cols, cat_cols,
           "reports/drift_stable_batch.html", "STABLE")
run_report(reference, current_new, num_cols, cat_cols,
           "reports/drift_new_customers.html", "NEW CUSTOMERS")