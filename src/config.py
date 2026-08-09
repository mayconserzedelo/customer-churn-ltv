from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

TRANSACTIONS_FILE = "transactions.csv"
CUSTOMERS_FILE = "customers.csv"
MODEL_FILE = "churn_model.joblib"
METRICS_FILE = "metrics.json"

RANDOM_STATE = 42
TEST_SIZE = 0.2
TARGET = "churned"
