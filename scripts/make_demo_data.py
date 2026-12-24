"""Buat data DEMO sintetis untuk uji aplikasi di DI Yogyakarta.

Semua data di sini rekaan (bukan pengukuran) dan hanya untuk menguji alur aplikasi.
Ganti dengan data Anda sendiri:
  - data/reference/dem_diy.tif          DEM (mis. DEMNAS), CRS bebas, nodata terisi
  - data/reference/rain_annual_diy.tif  curah hujan tahunan (mm), CRS bebas
  - models/*.joblib + models/registry.json

Jalankan dari root repo:  python scripts/make_demo_data.py
"""
from __future__ import annotations

import json
import sys
import tempfile
import zipfile
from pathlib import Path

import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
import rasterio
import sklearn
from pyproj import Transformer
from rasterio.transform import from_origin
from shapely.geometry import Polygon, box
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import cross_val_predict

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from core import config  # noqa: E402
from core.recommender import target_descriptors  # noqa: E402

rng = np.random.default_rng(42)
UTM = "EPSG:32749"  # WGS 84 / UTM 49S, zona untuk DIY
to_utm = Transformer.from_crs(4326, UTM, always_xy=True)


# ------------------------------------------------------------ raster acuan

def make_reference():
    out = config.REFERENCE_DIR
    out.mkdir(parents=True, exist_ok=True)
    lon0, lat0, lon1, lat1 = config.STUDY_BBOX

    res = 0.0009  # ~100 m
    w, h = int(round((lon1 - lon0) / res)), int(round((lat1 - lat0) / res))
    lon = lon0 + (np.arange(w) + 0.5) * res
    lat = lat1 - (np.arange(h) + 0.5) * res
    LON, LAT = np.meshgrid(lon, lat)
    d_merapi = np.hypot(LON - 110.446, LAT + 7.541)
    elev = 8 + 260 * np.clip((LAT + 7.97) / 0.42, 0, 1)
    elev += 2900 * np.exp(-d_merapi / 0.055)
    elev += 650 * np.exp(-(((LON - 110.16) / 0.06) ** 2 + ((LAT + 7.72) / 0.07) ** 2))   # Menoreh
    elev += 260 * np.clip((LON - 110.52) / 0.08, 0, 1) * (LAT < -7.78)                # Gunungkidul
    elev += rng.normal(0, 3, elev.shape)
    _write(out / "dem_diy.tif", elev.astype("float32"), from_origin(lon0, lat1, res, res), "EPSG:4326", -9999.0)

    rres = 0.05  # mirip resolusi CHIRPS
    rw, rh = int(round((lon1 - lon0) / rres)), int(round((lat1 - lat0) / rres))
    rlon = lon0 + (np.arange(rw) + 0.5) * rres
    rlat = lat1 - (np.arange(rh) + 0.5) * rres
    RL, RT = np.meshgrid(rlon, rlat)
    rain = 1650 + 1250 * np.clip((RT + 8.15) / 0.6, 0, 1) + 120 * np.sin(RL * 25)
    _write(out / "rain_annual_diy.tif", rain.astype("float32"), from_origin(lon0, lat1, rres, rres), "EPSG:4326", -9999.0)

    (out / "DEMO_DATA").write_text(
        "File di folder ini adalah data SINTETIS untuk uji aplikasi.\n"
        "Ganti dem_diy.tif dan rain_annual_diy.tif dengan data Anda, lalu hapus file DEMO_DATA ini.\n",
        encoding="utf-8",
    )


def _write(path, arr, transform, crs, nodata, extra=None):
    profile = dict(driver="GTiff", dtype=arr.dtype, count=1 if arr.ndim == 2 else arr.shape[0],
                   height=arr.shape[-2], width=arr.shape[-1], crs=crs, transform=transform,
                   nodata=nodata, compress="deflate", tiled=True, blockxsize=256, blockysize=256)
    if extra:
        profile.update(extra)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(arr if arr.ndim == 3 else arr[None])


# ------------------------------------------------- citra & batas sawah demo

def make_demo_inputs():
    out = config.DEMO_DIR
    out.mkdir(parents=True, exist_ok=True)

    # AOI di dataran sawah Bantul
    x0, y1 = to_utm.transform(110.30, -7.80)
    x0, y1 = np.floor(x0 / 10) * 10, np.ceil(y1 / 10) * 10
    w = h = 1300
    transform = from_origin(x0, y1, 10, 10)

    # Petak sawah: grid blok, sebagian sedang tidak di fase puncak
    fields = []
    k = 0
    for i in range(4):
        for j in range(4):
            cx = x0 + 1200 + j * 2800 + rng.uniform(-200, 200)
            cy = y1 - 1200 - i * 2800 + rng.uniform(-200, 200)
            fw, fh = rng.uniform(700, 1500), rng.uniform(500, 1100)
            poly = Polygon([(cx, cy), (cx + fw, cy + rng.uniform(-60, 60)), (cx + fw, cy - fh), (cx + rng.uniform(-60, 60), cy - fh)])
            k += 1
            phase = "awal" if k in (3, 11) else "puncak"
            fields.append({"nama": f"Petak {k:02d}", "fase": phase, "geometry": poly})
    gdf_utm = gpd.GeoDataFrame(fields, crs=UTM)

    # NDVI sintetis: latar (permukiman, jalan) rendah; sawah fase puncak tinggi
    yy, xx = np.mgrid[0:h, 0:w]
    ndvi = 0.30 + 0.12 * np.sin(xx / 37.0) * np.cos(yy / 53.0) + rng.normal(0, 0.05, (h, w))
    from rasterio.features import rasterize
    fid = rasterize([(g, i + 1) for i, g in enumerate(gdf_utm.geometry)], out_shape=(h, w), transform=transform, dtype="int32")
    for i, row in gdf_utm.iterrows():
        sel = fid == i + 1
        base = 0.62 if row["fase"] == "awal" else rng.uniform(0.77, 0.84)
        ndvi[sel] = base + rng.normal(0, 0.035, sel.sum())
    ndvi = np.clip(ndvi, -0.1, 0.93).astype("float32")

    nir = np.clip(0.36 + rng.normal(0, 0.03, (h, w)), 0.2, 0.55).astype("float32")
    red = nir * (1 - ndvi) / (1 + ndvi)
    # DN Sentinel-2 L2A baseline >= 04.00: DN = rho * 10000 - BOA_ADD_OFFSET
    dn_red = np.rint(red * config.S2_QUANTIFICATION - config.S2_OFFSET_PB04).astype("uint16")
    dn_nir = np.rint(nir * config.S2_QUANTIFICATION - config.S2_OFFSET_PB04).astype("uint16")
    dn_red[:, :25] = 0  # pita no-data di tepi barat, seperti tepi petak Sentinel-2
    dn_nir[:, :25] = 0

    _write(out / "s2_l2a_dn_b4_b8.tif", np.stack([dn_red, dn_nir]), transform, UTM, 0,
           {"dtype": "uint16"})
    with rasterio.open(out / "s2_l2a_dn_b4_b8.tif", "r+") as ds:
        ds.set_band_description(1, "B4 (Red)")
        ds.set_band_description(2, "B8 (NIR)")
    _write(out / "s2_l2a_dn_b4.tif", dn_red, transform, UTM, 0)
    _write(out / "s2_l2a_dn_b8.tif", dn_nir, transform, UTM, 0)

    gdf = gdf_utm.to_crs(4326)
    gdf[["nama", "geometry"]].to_file(out / "sawah_demo.geojson", driver="GeoJSON")
    gdf[["nama", "geometry"]].to_file(out / "sawah_demo.kml", driver="KML")
    with tempfile.TemporaryDirectory() as tmp:
        shp = Path(tmp) / "sawah_demo.shp"
        gdf[["nama", "geometry"]].to_file(shp)
        with zipfile.ZipFile(out / "sawah_demo_shp.zip", "w", zipfile.ZIP_DEFLATED) as zf:
            for p in Path(tmp).iterdir():
                zf.write(p, p.name)
    (out / "DEMO_DATA").write_text("Citra dan batas sawah di folder ini SINTETIS, hanya untuk uji aplikasi.\n", encoding="utf-8")


# ---------------------------------------------------------------- model demo

SITES = [
    # id, nama, lat, lon, intercept, slope, deskriptor manual (None = hitung dari raster acuan)
    ("sleman-2024-mt1", "Sleman MT1 2024 (demo)", -7.715, 110.36, 6.2, 8.0, None),
    ("bantul-2024-mt1", "Bantul MT1 2024 (demo)", -7.875, 110.34, 5.8, 9.0, None),
    ("kulonprogo-2023-mt2", "Kulon Progo MT2 2023 (demo)", -7.86, 110.17, 5.5, 7.0, None),
    ("lomboktengah-2023-mt1", "Lombok Tengah MT1 2023 (demo)", -8.70, 116.27, 4.9, 6.0,
     {"elevation_m": 120.0, "slope_deg": 1.8, "aspect_northness": 0.0, "aspect_eastness": 0.0, "rainfall_mm": 1450.0}),
    ("bandung-2024-mt1", "Bandung MT1 2024 (demo)", -7.00, 107.60, 6.5, 10.0,
     {"elevation_m": 680.0, "slope_deg": 3.5, "aspect_northness": 0.05, "aspect_eastness": -0.02, "rainfall_mm": 2350.0}),
]


def make_models():
    entries = []
    for i, (mid, name, lat, lon, b0, b1, desc) in enumerate(SITES):
        n = 320
        ndvi = rng.uniform(0.66, 0.88, n)
        y = b0 + b1 * (ndvi - 0.78) + rng.normal(0, 0.35, n)
        X = pd.DataFrame({"ndvi": ndvi})
        model = RandomForestRegressor(n_estimators=150, min_samples_leaf=5, random_state=i, n_jobs=1)
        pred_cv = cross_val_predict(model, X, y, cv=5)
        model.fit(X, y)
        fname = f"{mid}.joblib"
        joblib.dump(model, config.MODELS_DIR / fname, compress=3)

        if desc is None:
            x, yy = to_utm.transform(lon, lat)
            sq = gpd.GeoDataFrame(geometry=[box(x - 1500, yy - 1500, x + 1500, yy + 1500)], crs=UTM).to_crs(4326)
            d = target_descriptors(sq)
            desc = {k: round(float(d[k]), 3) for k in ("elevation_m", "slope_deg", "aspect_northness", "aspect_eastness", "rainfall_mm")}
        entries.append({
            "id": mid,
            "name": name,
            "region": name.split(" MT")[0],
            "location": {"lat": lat, "lon": lon},
            "year": int(mid.split("-")[1]),
            "season": mid.split("-")[2].upper(),
            "features": ["ndvi"],
            "target": "Produktivitas gabah kering giling (GKG)",
            "target_unit": "t/ha",
            "metrics": {
                "r2": round(float(r2_score(y, pred_cv)), 3),
                "rmse": round(float(np.sqrt(mean_squared_error(y, pred_cv))), 3),
                "n": n,
                "validation": "5-fold cross-validation",
            },
            "ndvi_range_train": [round(float(ndvi.min()), 3), round(float(ndvi.max()), 3)],
            "descriptors": desc,
            "sklearn_version": sklearn.__version__,
            "file": fname,
            "author": "Contoh (demo)",
            "demo": True,
        })
    reg = {"schema_version": 1, "models": entries}
    (config.REGISTRY_PATH).write_text(json.dumps(reg, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    make_reference()
    make_demo_inputs()
    make_models()
    print("Data demo dibuat di", config.REFERENCE_DIR, config.DEMO_DIR, config.MODELS_DIR)
