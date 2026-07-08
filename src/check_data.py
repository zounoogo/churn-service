import pandas as pd

df = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
print("Rows, columns:", df.shape)
print(df["Churn"].value_counts())