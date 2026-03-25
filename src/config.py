from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

CITY_NAME = "Springfield, Illinois, USA"

RANDOM_STATE = 42
TEST_SIZE = 0.2

RAW_EDGES_PATH = RAW_DIR / "springfield_roads.geojson"
PROCESSED_FEATURES_PATH = PROCESSED_DIR / "springfield_features.geojson"
MODEL_PATH = MODELS_DIR / "risk_model.joblib"
METRICS_PATH = OUTPUTS_DIR / "metrics.txt"
PREDICTIONS_PATH = OUTPUTS_DIR / "risk_predictions.geojson"
