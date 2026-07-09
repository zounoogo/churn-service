import os
import pandas as pd
from sqlalchemy import create_engine
from dotenv import load_dotenv

load_dotenv()
engine = create_engine(
    f"postgresql+psycopg2://{os.getenv('DB_USER')}:{os.getenv('DB_PASSWORD')}"
    f"@{os.getenv('DB_HOST')}:{os.getenv('DB_PORT')}/{os.getenv('DB_NAME')}"
)

# Count all rows
count = pd.read_sql("SELECT COUNT(*) AS n FROM customers", engine)
print(count)

# Churn breakdown, computed by the database itself
churn = pd.read_sql(
    'SELECT "Churn", COUNT(*) AS n FROM customers GROUP BY "Churn"',
    engine,
)
print(churn)