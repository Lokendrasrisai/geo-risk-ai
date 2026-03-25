import joblib
import pandas as pd
import geopandas as gpd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

from src.config import (
    PROCESSED_FEATURES_PATH,
    MODEL_PATH,
    METRICS_PATH,
    MODELS_DIR,
    OUTPUTS_DIR,
    TEST_SIZE,
    RANDOM_STATE,
)
from src.utils import ensure_directories


FEATURE_COLUMNS = [
    "segment_length_m",
    "lanes_num",
    "speed_num",
    "dist_to_center",
    "urban_density_proxy",
    "road_class_weight",
    "traffic_proxy",
    "rainfall_proxy",
    "road_age_years",
    "years_since_maintenance",
    "past_issue_count",
]

TARGET_COLUMN = "risk_class"


def main():
    ensure_directories([MODELS_DIR, OUTPUTS_DIR])

    gdf = gpd.read_file(PROCESSED_FEATURES_PATH)
    df = pd.DataFrame(gdf.drop(columns="geometry"))

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=250,
        max_depth=12,
        min_samples_split=8,
        min_samples_leaf=3,
        random_state=RANDOM_STATE
    )

    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    acc = accuracy_score(y_test, preds)
    report = classification_report(y_test, preds)

    joblib.dump(
        {
            "model": model,
            "features": FEATURE_COLUMNS
        },
        MODEL_PATH
    )

    with open(METRICS_PATH, "w") as f:
        f.write(f"Accuracy: {acc:.4f}\n\n")
        f.write(report)

    print(f"Saved model to: {MODEL_PATH}")
    print(f"Saved metrics to: {METRICS_PATH}")
    print(f"Accuracy: {acc:.4f}")
    print(report)

    importances = pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "importance": model.feature_importances_
    }).sort_values("importance", ascending=False)

    print("\nTop feature importances:")
    print(importances.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
