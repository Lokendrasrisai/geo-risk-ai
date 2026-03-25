import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

import geopandas as gpd
import pandas as pd
import streamlit as st
import folium
from streamlit.components.v1 import html

from src.config import PREDICTIONS_PATH


st.set_page_config(page_title="GeoRisk AI", layout="wide")

st.title("GeoRisk AI")
st.subheader("Infrastructure Risk Prediction and Spatial Decision Support System")

gdf = gpd.read_file(PREDICTIONS_PATH).to_crs(epsg=4326)

risk_filter = st.sidebar.multiselect(
    "Filter predicted risk classes",
    options=sorted(gdf["predicted_risk_class"].unique()),
    default=sorted(gdf["predicted_risk_class"].unique())
)

filtered = gdf[gdf["predicted_risk_class"].isin(risk_filter)].copy()

summary = filtered["predicted_risk_class"].value_counts().reset_index()
summary.columns = ["Risk Class", "Count"]

col1, col2 = st.columns([2, 1])

with col2:
    st.markdown("### Summary")
    st.dataframe(summary, use_container_width=True)

    top_cols = ["name", "highway_type", "segment_length_m", "predicted_risk_class", "risk_score"]
    existing_top_cols = [c for c in top_cols if c in filtered.columns]
    top_rows = filtered.sort_values(
        by="pred_high_prob" if "pred_high_prob" in filtered.columns else "risk_score",
        ascending=False
    )[existing_top_cols].head(15)

    st.markdown("### Top priority segments")
    st.dataframe(top_rows, use_container_width=True)

with col1:
    center = [filtered.geometry.centroid.y.mean(), filtered.geometry.centroid.x.mean()]
    m = folium.Map(location=center, zoom_start=12, tiles="cartodbpositron")

    color_map = {
        "Low": "green",
        "Medium": "orange",
        "High": "red"
    }

    for _, row in filtered.iterrows():
        geom = row.geometry
        color = color_map.get(row["predicted_risk_class"], "blue")

        tooltip_text = (
            f"Road: {row.get('name', 'Unknown')}<br>"
            f"Risk: {row['predicted_risk_class']}<br>"
            f"Risk Score: {round(row['risk_score'], 2)}<br>"
            f"Length (m): {round(row['segment_length_m'], 1)}<br>"
            f"Age (yrs): {row['road_age_years']}<br>"
            f"Years Since Maintenance: {row['years_since_maintenance']}<br>"
            f"Past Issues: {row['past_issue_count']}"
        )

        folium.GeoJson(
            data=geom.__geo_interface__,
            style_function=lambda _, color=color: {
                "color": color,
                "weight": 3,
                "opacity": 0.8,
            },
            tooltip=tooltip_text
        ).add_to(m)

    html(m._repr_html_(), height=700)
