import os
import pandas as pd
from sqlalchemy import create_engine
from dotenv import load_dotenv


def get_engine():
    """Build a connection to Postgres from the .env file."""
    load_dotenv()
    return create_engine(
        f"postgresql+psycopg2://{os.getenv('DB_USER')}:{os.getenv('DB_PASSWORD')}"
        f"@{os.getenv('DB_HOST')}:{os.getenv('DB_PORT')}/{os.getenv('DB_NAME')}"
    )


def load_data():
    """Read the customers table and clean the known data quirks."""
    engine = get_engine()
    df = pd.read_sql("SELECT * FROM customers", engine)

    # customerID is just an identifier — no predictive value, drop it
    df = df.drop(columns=["customerID"])

    # TotalCharges arrived as text because ~11 new customers (tenure 0)
    # have a blank value. Coerce to number; blanks become NaN, then fill with 0.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0)

    # Turn the target from "Yes"/"No" into 1/0
    df["Churn"] = (df["Churn"] == "Yes").astype(int)

    return df