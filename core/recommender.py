"""Registri model RF dan pemilih model berbasis kemiripan lokasi.

Deskriptor area target dihitung dari raster acuan (DEM dan curah hujan) yang
disediakan pembuat aplikasi. Deskriptor area latih tiap model ditulis di registry.json.
"""
from __future__ import annotations

import json
import math
import warnings
from pathlib import Path

import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
import rasterio
import sklearn
from pyproj import CRS
from rasterio.features import geometry_mask
from rasterio.warp import Resampling, calculate_default_transform, reproject
from rasterio.windows import from_bounds

from . import config

DESCRIPTOR_KEYS = ["elevation_m", "slope_deg", "aspect_northness", "aspect_eastness", "rainfall_mm"]


# ------------------------------------------------------------------ registri

def load_registry(path: Path = config.REGISTRY_PATH) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        reg = json.load(f)
    return reg["models"]


def load_model(entry: dict, models_dir: Path = config.MODELS_DIR):
    """Muat model joblib dari folder models/ (hanya model yang sudah direview pembuat aplikasi).

    Mengembalikan (model, pesan_peringatan_atau_None).
    """
    path = models_dir / entry["file"]
    note = None
    trained = entry.get("sklearn_version")
    if trained and trained.split(".")[:2] != sklearn.__version__.split(".")[:2]:
        note = (
            f"Model dilatih dengan scikit-learn {trained}, aplikasi memakai {sklearn.__version__}. "
            "Samakan versinya di requirements.txt agar hasil tidak bergeser."
        )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = joblib.load(path)
    return model, note


# -------------------------------------------------------------- deskriptor

def target_descriptors(boundary: gpd.GeoDataFrame,
                       dem_path: Path = config.DEM_PATH,
                       rain_path: Path = config.RAIN_PATH) -> dict:
    """Deskriptor area target: centroid, elevasi, kemiringan, arah hadap, curah hujan."""
    union = boundary.to_crs(4326).union_all()
    utm = _utm_crs(union.centroid.x, union.centroid.y)
    centroid = gpd.GeoSeries([union], crs=4326).to_crs(utm).centroid.to_crs(4326).iloc[0]
    out = {"lat": float(centroid.y), "lon": float(centroid.x)}
    out.update(_terrain(boundary, dem_path, utm))
    out["rainfall_mm"] = _zonal_mean(boundary, rain_path)
    return out


def _utm_crs(lon: float, lat: float) -> CRS:
    zone = int((lon + 180) // 6) + 1
    return CRS.from_epsg((32700 if lat < 0 else 32600) + zone)


def _terrain(boundary: gpd.GeoDataFrame, dem_path: Path, utm: CRS) -> dict:
    nan = {"elevation_m": math.nan, "slope_deg": math.nan, "aspect_northness": math.nan, "aspect_eastness": math.nan}
    if not dem_path.exists():
        return nan
    with rasterio.open(dem_path) as ds:
        geoms = boundary.to_crs(ds.crs)
        minx, miny, maxx, maxy = geoms.total_bounds
        pad = 3 * max(ds.res)
        win = from_bounds(minx - pad, miny - pad, maxx + pad, maxy + pad, ds.transform)
        win = win.round_offsets().round_lengths().intersection(rasterio.windows.Window(0, 0, ds.width, ds.height)) \
            if _overlaps(ds, (minx, miny, maxx, maxy)) else None
        if win is None or win.width < 3 or win.height < 3:
            return nan
        arr = ds.read(1, window=win, masked=True).astype("float32").filled(np.nan)
        src_transform = ds.window_transform(win)
        src_crs = ds.crs

    # Hitung lereng di grid metrik (UTM) supaya dz/dx dalam meter/meter
    dst_transform, dw, dh = calculate_default_transform(
        src_crs, utm, arr.shape[1], arr.shape[0], *rasterio.transform.array_bounds(arr.shape[0], arr.shape[1], src_transform)
    )
    dem = np.full((dh, dw), np.nan, dtype="float32")
    reproject(arr, dem, src_transform=src_transform, src_crs=src_crs, src_nodata=np.nan,
              dst_transform=dst_transform, dst_crs=utm, dst_nodata=np.nan, resampling=Resampling.bilinear)

    rx, ry = abs(dst_transform.a), abs(dst_transform.e)
    dz_drow, dz_dcol = np.gradient(dem, ry, rx)
    dz_dx, dz_dy_north = dz_dcol, -dz_drow
    slope = np.degrees(np.arctan(np.hypot(dz_dx, dz_dy_north)))
    # arah hadap = arah turun lereng, derajat searah jarum jam dari utara
    aspect = np.degrees(np.arctan2(-dz_dx, -dz_dy_north)) % 360

    inside = ~geometry_mask(boundary.to_crs(utm).geometry, out_shape=dem.shape, transform=dst_transform, all_touched=True)
    sel = inside & np.isfinite(dem) & np.isfinite(slope)
    if not sel.any():
        return nan
    tilted = sel & (slope >= 1.0)  # arah hadap tidak bermakna di lahan datar
    rad = np.radians(aspect[tilted])
    n_all = sel.sum()
    return {
        "elevation_m": float(np.nanmean(dem[sel])),
        "slope_deg": float(np.nanmean(slope[sel])),
        # rata-rata vektor dibagi semua piksel: area datar menarik nilainya ke 0
        "aspect_northness": float(np.cos(rad).sum() / n_all),
        "aspect_eastness": float(np.sin(rad).sum() / n_all),
    }


def _zonal_mean(boundary: gpd.GeoDataFrame, path: Path) -> float:
    if not path.exists():
        return math.nan
    with rasterio.open(path) as ds:
        geoms = boundary.to_crs(ds.crs)
        if not _overlaps(ds, tuple(geoms.total_bounds)):
            return math.nan
        arr = ds.read(1, masked=True).astype("float32").filled(np.nan)
        inside = ~geometry_mask(geoms.geometry, out_shape=arr.shape, transform=ds.transform, all_touched=True)
        vals = arr[inside & np.isfinite(arr)]
    return float(vals.mean()) if vals.size else math.nan


def _overlaps(ds, bounds) -> bool:
    b = ds.bounds
    return not (bounds[2] <= b.left or bounds[0] >= b.right or bounds[3] <= b.bottom or bounds[1] >= b.top)


# ------------------------------------------------------------------ skoring

def haversine_km(lat1, lon1, lat2, lon2) -> float:
    r = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def score_models(target: dict, registry: list[dict], weights: dict | None = None) -> pd.DataFrame:
    """Skor kemiripan 0–100 per model. Komponen yang datanya tidak ada dilewati dan bobotnya dibagi ulang."""
    weights = weights or config.DEFAULT_WEIGHTS
    sc = config.SIMILARITY_SCALES
    rows = []
    for m in registry:
        d = m["descriptors"]
        diffs = {
            "distance_km": haversine_km(target["lat"], target["lon"], m["location"]["lat"], m["location"]["lon"]),
            "elevation_m": abs(target["elevation_m"] - d["elevation_m"]),
            "slope_deg": abs(target["slope_deg"] - d["slope_deg"]),
            "aspect": math.hypot(target["aspect_northness"] - d["aspect_northness"],
                                 target["aspect_eastness"] - d["aspect_eastness"]),
            "rainfall_mm": abs(target["rainfall_mm"] - d["rainfall_mm"]),
        }
        sims, num, den = {}, 0.0, 0.0
        for k, diff in diffs.items():
            w = float(weights.get(k, 0.0))
            if diff is None or not math.isfinite(diff):
                sims[k] = math.nan
                continue
            s = math.exp(-diff / sc[k])
            sims[k] = s
            num += w * s
            den += w
        rows.append({
            "id": m["id"],
            "nama": m["name"],
            "skor": 100.0 * num / den if den else math.nan,
            "jarak_km": diffs["distance_km"],
            "selisih_elevasi_m": diffs["elevation_m"],
            "selisih_hujan_mm": diffs["rainfall_mm"],
            "r2": m["metrics"].get("r2"),
            "rmse": m["metrics"].get("rmse"),
            **{f"sim_{k}": v for k, v in sims.items()},
        })
    return pd.DataFrame(rows).sort_values("skor", ascending=False, na_position="last").reset_index(drop=True)
