import joblib
import geopandas as gpd

from src.config import PROCESSED_FEATURES_PATH, MODEL_PATH, PREDICTIONS_PATH, OUTPUTS_DIR
from src.utils import ensure_directories


def main():
    ensure_directories([OUTPUTS_DIR])

    artifact = joblib.load(MODEL_PATH)
    model = artifact["model"]
    features = artifact["features"]

    gdf = gpd.read_file(PROCESSED_FEATURES_PATH)
    gdf["predicted_risk_class"] = model.predict(gdf[features])

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(gdf[features])
        class_index = {cls: idx for idx, cls in enumerate(model.classes_)}
        gdf["pred_low_prob"] = proba[:, class_index["Low"]]
        gdf["pred_medium_prob"] = proba[:, class_index["Medium"]]
        gdf["pred_high_prob"] = proba[:, class_index["High"]]

    gdf.to_file(PREDICTIONS_PATH, driver="GeoJSON")
    print(f"Saved predictions to: {PREDICTIONS_PATH}")


if __name__ == "__main__":
    main()
