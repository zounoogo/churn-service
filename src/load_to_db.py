import os
import pandas as pd
from sqlalchemy import create_engine
from dotenv import load_dotenv

load_dotenv()  # reads the .env file into environment variables

# Build a connection string from the pieces in .env
engine = create_engine(
    f"postgresql+psycopg2://{os.getenv('DB_USER')}:{os.getenv('DB_PASSWORD')}"
    f"@{os.getenv('DB_HOST')}:{os.getenv('DB_PORT')}/{os.getenv('DB_NAME')}"
)

df = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
print("Loaded CSV:", df.shape)

df.to_sql("customers", engine, if_exists="replace", index=False)
print("Wrote table 'customers' to the database.")