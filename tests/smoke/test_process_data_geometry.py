from __future__ import annotations

import pytest

gpd = pytest.importorskip("geopandas")
pytest.importorskip("pyogrio")
from shapely.geometry import GeometryCollection, LineString, Polygon

from utils.process_data import _write_vector_outputs


def test_vector_export_removes_geometry_family_mismatches(tmp_path) -> None:
    polygon_a = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
    polygon_b = Polygon([(2, 0), (3, 0), (3, 1), (2, 1)])
    line = LineString([(0, 0), (1, 1)])
    mixed = GeometryCollection([polygon_b, line])
    source = gpd.GeoDataFrame(
        {"region_id": [1, 2, 3]},
        geometry=[polygon_a, line, mixed],
        crs="EPSG:4326",
    )

    written = _write_vector_outputs(
        source,
        tmp_path / "regions.geojson",
        tmp_path / "regions.shp",
        geometry_family="polygon",
    )
    shapefile = gpd.read_file(tmp_path / "regions.shp")

    assert len(written) == 2
    assert set(written.geometry.geom_type).issubset({"Polygon", "MultiPolygon"})
    assert set(shapefile.geometry.geom_type).issubset({"Polygon", "MultiPolygon"})


def test_line_export_extracts_lines_from_geometry_collections(tmp_path) -> None:
    polygon = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
    line_a = LineString([(0, 0), (1, 1)])
    line_b = LineString([(1, 0), (0, 1)])
    mixed = GeometryCollection([polygon, line_b])
    source = gpd.GeoDataFrame(
        {"region_id": [1, 2, 3]},
        geometry=[line_a, polygon, mixed],
        crs="EPSG:4326",
    )

    written = _write_vector_outputs(
        source,
        tmp_path / "boundaries.geojson",
        tmp_path / "boundaries.shp",
        geometry_family="line",
    )
    shapefile = gpd.read_file(tmp_path / "boundaries.shp")

    assert len(written) == 2
    assert set(written.geometry.geom_type).issubset({"LineString", "MultiLineString"})
    assert set(shapefile.geometry.geom_type).issubset({"LineString", "MultiLineString"})
