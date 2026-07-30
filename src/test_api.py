import requests

BASE = "https://churn-service-465y.onrender.com"

customer = {
    "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
    "tenure": 1, "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
    "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 79.85, "TotalCharges": 79.85,
}

print("health:", requests.get(f"{BASE}/health").json())

high_risk = requests.post(f"{BASE}/predict", json=customer).json()
print("new month-to-month customer:", high_risk)

loyal = {**customer, "Contract": "Two year", "tenure": 60, "TotalCharges": 4500.0}
low_risk = requests.post(f"{BASE}/predict", json=loyal).json()
print("long-tenure two-year customer:", low_risk)

assert high_risk["churn_probability"] > low_risk["churn_probability"], \
    "Expected the month-to-month new customer to be riskier"
print("\nOK — model ranks risk sensibly.")