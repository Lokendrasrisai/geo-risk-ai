import numpy as np
import pandas as pd
import geopandas as gpd

from src.config import RAW_EDGES_PATH, PROCESSED_FEATURES_PATH, PROCESSED_DIR, RANDOM_STATE
from src.utils import ensure_directories

np.random.seed(RANDOM_STATE)


def normalize_highway(value):
    if isinstance(value, list):
        return value[0]
    return str(value) if value is not None else "unknown"


def normalize_numeric_from_osm(value, default):
    if value is None:
        return default
    if isinstance(value, list):
        value = value[0]
    if isinstance(value, str):
        digits = "".join(ch for ch in value if ch.isdigit())
        return float(digits) if digits else default
    try:
        return float(value)
    except Exception:
        return default


def add_engineered_features(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    gdf = gdf.copy()

    gdf["highway_type"] = gdf["highway"].apply(normalize_highway) if "highway" in gdf.columns else "unknown"
    gdf["lanes_num"] = gdf["lanes"].apply(lambda x: normalize_numeric_from_osm(x, 2)) if "lanes" in gdf.columns else 2
    gdf["speed_num"] = gdf["maxspeed"].apply(lambda x: normalize_numeric_from_osm(x, 35)) if "maxspeed" in gdf.columns else 35

    gdf["segment_length_m"] = gdf.geometry.length

    centroids = gdf.geometry.centroid
    city_center_x = centroids.x.mean()
    city_center_y = centroids.y.mean()

    gdf["dist_to_center"] = np.sqrt((centroids.x - city_center_x) ** 2 + (centroids.y - city_center_y) ** 2)

    q1 = gdf["dist_to_center"].quantile(0.33)
    q2 = gdf["dist_to_center"].quantile(0.66)

    def urban_density_proxy(d):
        if d <= q1:
            return 3
        elif d <= q2:
            return 2
        return 1

    gdf["urban_density_proxy"] = gdf["dist_to_center"].apply(urban_density_proxy)

    road_weight = {
        "motorway": 3.0,
        "trunk": 2.8,
        "primary": 2.5,
        "secondary": 2.2,
        "tertiary": 1.8,
        "residential": 1.3,
        "service": 1.0,
        "unclassified": 1.2,
        "unknown": 1.0,
    }

    gdf["road_class_weight"] = gdf["highway_type"].map(road_weight).fillna(1.0)

    gdf["traffic_proxy"] = (
        0.4 * gdf["road_class_weight"] +
        0.25 * gdf["lanes_num"] +
        0.2 * (gdf["speed_num"] / 35.0) +
        0.15 * gdf["urban_density_proxy"]
    )

    gdf["rainfall_proxy"] = np.random.normal(loc=55, scale=12, size=len(gdf)).clip(20, 95)
    gdf["road_age_years"] = np.random.randint(2, 28, size=len(gdf))
    gdf["years_since_maintenance"] = np.random.randint(0, 11, size=len(gdf))
    gdf["past_issue_count"] = np.random.poisson(lam=1.8, size=len(gdf)).clip(0, 8)

    length_scaled = gdf["segment_length_m"] / gdf["segment_length_m"].max()
    dist_scaled = 1 - (gdf["dist_to_center"] / gdf["dist_to_center"].max())

    gdf["risk_score"] = (
        0.20 * gdf["rainfall_proxy"] +
        0.18 * gdf["road_age_years"] +
        0.22 * gdf["years_since_maintenance"] +
        0.18 * gdf["past_issue_count"] * 10 +
        0.12 * gdf["traffic_proxy"] * 10 +
        0.05 * length_scaled * 100 +
        0.05 * dist_scaled * 100
    )

    gdf["risk_class"] = pd.qcut(
        gdf["risk_score"],
        q=3,
        labels=["Low", "Medium", "High"]
    )

    return gdf


def main():
    ensure_directories([PROCESSED_DIR])
    gdf = gpd.read_file(RAW_EDGES_PATH)
    gdf = add_engineered_features(gdf)
    gdf.to_file(PROCESSED_FEATURES_PATH, driver="GeoJSON")
    print(f"Saved processed features to: {PROCESSED_FEATURES_PATH}")
    print(gdf[[
        "segment_length_m", "lanes_num", "speed_num", "traffic_proxy",
        "rainfall_proxy", "road_age_years", "years_since_maintenance",
        "past_issue_count", "risk_score", "risk_class"
    ]].head())


if __name__ == "__main__":
    main()
