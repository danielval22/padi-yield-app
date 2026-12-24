"""Uji pipeline inti dengan data demo DIY."""
from contextlib import ExitStack

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.features import geometry_mask
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
from shapely.geometry import Point, box

from core import config, processing
from core.io import ImageSpec, InputError, open_image, read_boundary
from core.processing import compute_ndvi, fields_csv, fields_geojson, predict_lut, run_pipeline, to_geotiff, to_reflectance
from core.recommender import load_model, load_registry, score_models, target_descriptors

DEMO = config.DEMO_DIR


def b(name):
    return (DEMO / name).read_bytes()


@pytest.fixture(scope="module")
def registry():
    return load_registry()


@pytest.fixture(scope="module")
def bantul(registry):
    entry = next(m for m in registry if m["id"] == "bantul-2024-mt1")
    model, note = load_model(entry)
    assert note is None
    return entry, model


@pytest.fixture(scope="module")
def gdf():
    return read_boundary(b("sawah_demo.geojson"), "sawah_demo.geojson")


def run(spec, gdf, model_entry, model, thr=0.70, **files):
    with ExitStack() as stack:
        src = open_image(stack, spec, gdf, **files)
        return run_pipeline(src, spec, gdf, thr, model, model_entry)


# --------------------------------------------------------------- rumus dasar

def test_reflectance_formula():
    dn = np.array([1500, 5500], dtype="uint16")
    assert np.allclose(to_reflectance(dn, ImageSpec(value_type="dn", offset=-1000)), [0.05, 0.45])
    assert np.allclose(to_reflectance(dn, ImageSpec(value_type="dn", offset=0)), [0.15, 0.55])
    refl = np.array([0.05, 0.45], dtype="float32")
    assert np.allclose(to_reflectance(refl, ImageSpec(value_type="reflectance")), refl)


def test_ndvi_formula():
    red = np.array([0.05, 0.0], dtype="float32")
    nir = np.array([0.45, 0.0], dtype="float32")
    out = compute_ndvi(red, nir)
    assert out[0] == pytest.approx(0.8)
    assert np.isnan(out[1])


def test_offset_changes_ndvi_but_scale_does_not():
    red_dn, nir_dn = np.array([1500.0]), np.array([5500.0])
    ndvi_true = compute_ndvi((red_dn - 1000) / 10000, (nir_dn - 1000) / 10000)
    ndvi_raw = compute_ndvi(red_dn, nir_dn)
    assert ndvi_true[0] == pytest.approx(0.8)
    assert ndvi_raw[0] == pytest.approx(4000 / 7000)  # bias jika offset tidak dikoreksi


def test_lut_prediction_matches_direct(bantul):
    entry, model = bantul
    ndvi = np.random.default_rng(0).uniform(0.70, 0.90, 200_000).astype("float32")
    # sertakan nilai yang persis sama dengan ambang pohon (kasus tepi aturan x <= ambang)
    ths = np.unique(np.concatenate([t.tree_.threshold[t.tree_.feature >= 0] for t in model.estimators_]))
    ndvi = np.concatenate([ndvi, ths.astype("float32"), np.nextafter(ths.astype("float32"), 2)])
    direct = model.predict(pd.DataFrame({"ndvi": ndvi}))
    lut = predict_lut(model, "ndvi", ndvi)
    assert np.abs(direct - lut).max() < 1e-5


# ---------------------------------------------------------------- input

@pytest.mark.parametrize("name", ["sawah_demo.geojson", "sawah_demo_shp.zip", "sawah_demo.kml"])
def test_boundary_formats(name, gdf):
    g = read_boundary(b(name), name)
    assert len(g) == 16
    assert g.crs.to_epsg() == 4326
    assert g.to_crs(32749).area.sum() == pytest.approx(gdf.to_crs(32749).area.sum(), rel=1e-3)
    assert g["nama_petak"].iloc[0].startswith("Petak")


def test_boundary_rejects_points():
    pts = gpd.GeoDataFrame(geometry=[Point(110.3, -7.8)], crs=4326).to_json().encode()
    with pytest.raises(InputError, match="poligon"):
        read_boundary(pts, "titik.geojson")


def test_boundary_rejects_zip_without_shp():
    import io
    import zipfile
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("catatan.txt", "bukan shapefile")
    with pytest.raises(InputError, match=".shp"):
        read_boundary(buf.getvalue(), "x.zip")


def _mem_tif(arr, crs, transform):
    with MemoryFile() as mem:
        with mem.open(driver="GTiff", dtype=arr.dtype, count=arr.shape[0], height=arr.shape[1],
                      width=arr.shape[2], crs=crs, transform=transform) as dst:
            dst.write(arr)
        return mem.read()


def test_geographic_image_rejected(gdf):
    tif = _mem_tif(np.ones((2, 10, 10), "uint16"), "EPSG:4326", from_origin(110.3, -7.8, 0.0001, 0.0001))
    with ExitStack() as stack, pytest.raises(InputError, match="UTM"):
        open_image(stack, ImageSpec(), gdf, multiband=tif)


def test_no_overlap_rejected():
    far = gpd.GeoDataFrame(geometry=[box(116.2, -8.8, 116.3, -8.7)], crs=4326)
    far["_fid"], far["nama_petak"] = 1, "Lombok"
    with ExitStack() as stack, pytest.raises(InputError, match="tidak bertampalan"):
        open_image(stack, ImageSpec(), far, multiband=b("s2_l2a_dn_b4_b8.tif"))


def test_band_index_checked(gdf):
    with ExitStack() as stack, pytest.raises(InputError, match="hanya punya 2 band"):
        open_image(stack, ImageSpec(nir_band=8), gdf, multiband=b("s2_l2a_dn_b4_b8.tif"))


# ---------------------------------------------------------------- pipeline

@pytest.fixture(scope="module")
def result(gdf, bantul):
    entry, model = bantul
    return run(ImageSpec(), gdf, entry, model, multiband=b("s2_l2a_dn_b4_b8.tif"))


def test_pipeline_matches_independent_numpy(result, gdf, bantul):
    """Hitung ulang tanpa memakai kode pipeline, lalu bandingkan."""
    entry, model = bantul
    with rasterio.open(DEMO / "s2_l2a_dn_b4_b8.tif") as ds:
        dn = ds.read().astype("float64")
        inside = ~geometry_mask(gdf.to_crs(ds.crs).geometry, out_shape=ds.shape, transform=ds.transform)
        px_ha = abs(ds.transform.a * ds.transform.e) / 10_000
    valid = (dn[0] > 0) & (dn[1] > 0)
    red, nir = (dn[0] - 1000) / 10000, (dn[1] - 1000) / 10000
    ndvi = (nir - red) / (nir + red)
    sel = inside & valid & (ndvi >= 0.70)
    pred = model.predict(pd.DataFrame({"ndvi": ndvi[sel]}))
    t = result.totals
    assert px_ha == pytest.approx(0.01)
    assert t["piksel_dalam_batas"] == int((inside & valid).sum())
    assert t["piksel_lolos"] == int(sel.sum())
    assert t["produksi_piksel_lolos_t"] == pytest.approx(pred.sum() * px_ha, rel=1e-3)
    assert t["produktivitas_rata2_t_ha"] == pytest.approx(pred.mean(), rel=1e-3)


def test_fields_sum_to_totals(result):
    f, t = result.fields, result.totals
    assert f["luas_petak_ha"].sum() == pytest.approx(t["luas_sawah_ha"])
    assert f["produksi_piksel_lolos_t"].sum() == pytest.approx(t["produksi_piksel_lolos_t"])
    # petak 03 dan 11 sengaja dibuat di fase awal (NDVI ~0,62)
    early = f.set_index("nama_petak").loc[["Petak 03", "Petak 11"], "persen_lolos"]
    assert (early < 20).all()
    assert (f.drop(index=f.index[f["nama_petak"].isin(["Petak 03", "Petak 11"])])["persen_lolos"] > 80).all()


def test_separate_files_equal_multiband(result, gdf, bantul):
    entry, model = bantul
    r2 = run(ImageSpec(layout="separate"), gdf, entry, model,
             red_file=b("s2_l2a_dn_b4.tif"), nir_file=b("s2_l2a_dn_b8.tif"))
    assert r2.totals == result.totals


def test_reflectance_input_equals_dn(result, gdf, bantul):
    entry, model = bantul
    with rasterio.open(DEMO / "s2_l2a_dn_b4_b8.tif") as ds:
        dn = ds.read().astype("float32")
        refl = np.where(dn > 0, (dn - 1000) / 10000, np.nan).astype("float32")
        tif = _mem_tif(refl, ds.crs, ds.transform)
    r2 = run(ImageSpec(value_type="reflectance"), gdf, entry, model, multiband=tif)
    assert r2.totals["piksel_lolos"] == result.totals["piksel_lolos"]
    assert r2.totals["produksi_piksel_lolos_t"] == pytest.approx(result.totals["produksi_piksel_lolos_t"], rel=1e-6)


def test_chunk_size_does_not_change_result(result, gdf, bantul, monkeypatch):
    entry, model = bantul
    monkeypatch.setattr(config, "CHUNK_ROWS", 97)
    r2 = run(ImageSpec(), gdf, entry, model, multiband=b("s2_l2a_dn_b4_b8.tif"))
    assert r2.totals == result.totals


def test_pixel_limit(gdf, bantul, monkeypatch):
    entry, model = bantul
    monkeypatch.setattr(config, "MAX_PIXELS", 1000)
    with pytest.raises(InputError, match="melebihi batas"):
        run(ImageSpec(), gdf, entry, model, multiband=b("s2_l2a_dn_b4_b8.tif"))


def test_exports(result, gdf):
    with MemoryFile(to_geotiff(result.productivity, result, config.NODATA)) as mem, mem.open() as ds:
        arr = ds.read(1)
        assert arr.shape == result.productivity.shape
        assert ds.crs.to_epsg() == 32749
        assert ds.nodata == config.NODATA
    csv = fields_csv(result).decode()
    assert csv.count("\n") == 17
    gj = gpd.read_file(fields_geojson(result, gdf).decode())
    assert len(gj) == 16 and "produktivitas_rata2_t_ha" in gj.columns


# ---------------------------------------------------------- pemilih model

def test_recommender_prefers_nearby_similar_model(gdf, registry):
    d = target_descriptors(gdf)
    assert -7.92 < d["lat"] < -7.80 and 110.30 < d["lon"] < 110.43
    for k in ("elevation_m", "slope_deg", "rainfall_mm"):
        assert np.isfinite(d[k])
    rank = score_models(d, registry)
    assert rank.iloc[0]["id"] == "bantul-2024-mt1"
    assert set(rank.iloc[-2:]["id"]) == {"lomboktengah-2023-mt1", "bandung-2024-mt1"}
    assert rank["skor"].between(0, 100).all()


def test_recommender_outside_reference_uses_distance_only(registry):
    far = gpd.GeoDataFrame({"_fid": [1], "nama_petak": ["x"]}, geometry=[box(116.25, -8.72, 116.29, -8.68)], crs=4326)
    d = target_descriptors(far)
    assert np.isnan(d["elevation_m"]) and np.isnan(d["rainfall_mm"])
    rank = score_models(d, registry)
    assert rank.iloc[0]["id"] == "lomboktengah-2023-mt1"


def test_ndvi_export_uses_nan_nodata(result):
    with MemoryFile(to_geotiff(result.ndvi, result, float("nan"))) as mem, mem.open() as ds:
        arr = ds.read(1, masked=True)
        assert np.isnan(ds.nodata)
        assert arr.count() == int(np.isfinite(result.ndvi).sum())
        assert float(arr.max()) <= 1.0


def test_overlay_downsamples_large_raster(result):
    from core.mapviz import overlay, NDVI_STOPS
    url, bounds = overlay(result.ndvi, result.transform, result.crs, 0, 1, NDVI_STOPS, max_px=300)
    assert url.startswith("data:image/png;base64,")
    (s, w), (n, e) = bounds
    assert 110.29 < w < e < 110.44 and -7.93 < s < n < -7.79
