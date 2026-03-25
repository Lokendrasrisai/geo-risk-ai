import osmnx as ox
import geopandas as gpd

from src.config import CITY_NAME, RAW_EDGES_PATH, RAW_DIR
from src.utils import ensure_directories


def fetch_road_network(city_name: str) -> gpd.GeoDataFrame:
    G = ox.graph_from_place(city_name, network_type="drive")
    edges = ox.graph_to_gdfs(G, nodes=False).reset_index()

    keep_cols = [col for col in [
        "u", "v", "key", "osmid", "name", "highway",
        "maxspeed", "lanes", "length", "geometry"
    ] if col in edges.columns]

    edges = edges[keep_cols].copy()
    edges = edges[edges.geometry.notnull()].copy()
    edges = edges.to_crs(epsg=3857)
    return edges


def main():
    ensure_directories([RAW_DIR])
    edges = fetch_road_network(CITY_NAME)
    edges.to_file(RAW_EDGES_PATH, driver="GeoJSON")
    print(f"Saved raw road network to: {RAW_EDGES_PATH}")
    print(f"Total road segments: {len(edges)}")


if __name__ == "__main__":
    main()
