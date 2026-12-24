"""Pipeline: DN -> reflektan -> NDVI -> mask -> prediksi RF -> produktivitas & produksi."""
from __future__ import annotations

import io
import json
from dataclasses import dataclass, field

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.io import MemoryFile
from rasterio.windows import Window

from . import config
from .io import ImageSource, ImageSpec, InputError


def to_reflectance(dn: np.ndarray, spec: ImageSpec) -> np.ndarray:
    """Reflektan = (DN + BOA_ADD_OFFSET) / QUANTIFICATION_VALUE (Sentinel-2 L2A)."""
    arr = dn.astype("float32", copy=False)
    if spec.value_type == "reflectance":
        return arr
    return (arr + np.float32(spec.offset)) / np.float32(spec.quantification)


def compute_ndvi(red: np.ndarray, nir: np.ndarray) -> np.ndarray:
    denom = nir + red
    out = np.full(red.shape, np.nan, dtype="float32")
    ok = np.abs(denom) > 1e-6
    out[ok] = (nir[ok] - red[ok]) / denom[ok]
    return np.clip(out, -1.0, 1.0, out=out, where=ok)


_THRESHOLD_CACHE: dict[int, np.ndarray | None] = {}


def _tree_thresholds(model) -> np.ndarray | None:
    """Semua ambang pemisah di semua pohon (model satu variabel), terurut unik.

    Model pohon satu variabel adalah fungsi tangga: prediksinya konstan di setiap interval
    di antara dua ambang berurutan. None jika model bukan ensemble pohon scikit-learn.
    """
    key = id(model)
    if key not in _THRESHOLD_CACHE:
        trees = [model] if hasattr(model, "tree_") else list(np.ravel(getattr(model, "estimators_", [])))
        if not trees or not all(hasattr(t, "tree_") for t in trees):
            _THRESHOLD_CACHE[key] = None
        else:
            ths = [t.tree_.threshold[t.tree_.feature >= 0] for t in trees]
            _THRESHOLD_CACHE[key] = np.unique(np.concatenate(ths))
    return _THRESHOLD_CACHE[key]


def predict_lut(model, feature_name: str, ndvi_values: np.ndarray) -> np.ndarray:
    """Prediksi RF satu variabel yang eksak tetapi cepat.

    Setiap piksel dipetakan ke interval ambang pohonnya (aturan scikit-learn: x <= ambang ke kiri),
    lalu model hanya dijalankan pada satu nilai wakil per interval (paling banyak beberapa ribu).
    Hasilnya identik dengan model.predict pada semua piksel.
    """
    x = np.ascontiguousarray(ndvi_values, dtype="float32")
    if x.size == 0:
        return np.empty(0, dtype="float32")
    ths = _tree_thresholds(model)
    # scikit-learn membandingkan X float32 dengan ambang float64
    key = np.searchsorted(ths, x.astype("float64"), side="left") if ths is not None else x
    _, first, inv = np.unique(key, return_index=True, return_inverse=True)
    pred = np.asarray(model.predict(pd.DataFrame({feature_name: x[first]})), dtype="float32")
    return pred[inv.ravel()]


@dataclass
class Result:
    ndvi: np.ndarray
    productivity: np.ndarray  # t/ha, NODATA di luar piksel lolos
    transform: rasterio.Affine
    crs: rasterio.crs.CRS
    pixel_area_ha: float
    threshold: float
    fields: pd.DataFrame
    totals: dict
    warnings: list[str] = field(default_factory=list)
    model_id: str = ""
    unit: str = "t/ha"


def run_pipeline(
    src: ImageSource,
    spec: ImageSpec,
    boundary: gpd.GeoDataFrame,
    threshold: float,
    model,
    model_entry: dict,
) -> Result:
    features = model_entry.get("features", ["ndvi"])
    if features != ["ndvi"]:
        raise InputError(
            f"Model '{model_entry['id']}' membutuhkan variabel {features}. Versi ini baru mendukung model dengan satu input NDVI."
        )

    h, w = src.shape
    win0 = src.window
    shapes = list(zip(boundary.to_crs(src.crs).geometry, boundary["_fid"].astype(int)))
    n_fields = int(boundary["_fid"].max())

    ndvi_out = np.full((h, w), np.nan, dtype="float32")
    prod_out = np.full((h, w), config.NODATA, dtype="float32")
    n_inside = np.zeros(n_fields + 1, dtype="int64")
    n_pass = np.zeros(n_fields + 1, dtype="int64")
    sum_prod = np.zeros(n_fields + 1, dtype="float64")
    sum_ndvi_pass = np.zeros(n_fields + 1, dtype="float64")
    above_train = 0
    ndvi_max_train = model_entry.get("ndvi_range_train", [None, None])[1]

    red_nodata = src.red.nodatavals[src.red_bidx - 1]
    nir_nodata = src.nir.nodatavals[src.nir_bidx - 1]

    for r0 in range(0, h, config.CHUNK_ROWS):
        nrows = min(config.CHUNK_ROWS, h - r0)
        win = Window(win0.col_off, win0.row_off + r0, w, nrows)
        red_raw = src.red.read(src.red_bidx, window=win)
        nir_raw = src.nir.read(src.nir_bidx, window=win)

        valid = np.isfinite(red_raw) & np.isfinite(nir_raw)
        if red_nodata is not None:
            valid &= red_raw != red_nodata
        if nir_nodata is not None:
            valid &= nir_raw != nir_nodata
        if spec.value_type == "dn":
            valid &= (red_raw > 0) & (nir_raw > 0)  # DN 0 = no data pada Sentinel-2

        red = to_reflectance(red_raw, spec)
        nir = to_reflectance(nir_raw, spec)
        ndvi = compute_ndvi(red, nir)
        ndvi[~valid] = np.nan
        ndvi_out[r0:r0 + nrows] = ndvi

        fid = rasterize(
            shapes, out_shape=(nrows, w), transform=src.red.window_transform(win), fill=0, dtype="int32"
        )
        inside = (fid > 0) & valid & np.isfinite(ndvi)
        passing = inside & (ndvi >= threshold)

        n_inside += np.bincount(fid[inside], minlength=n_fields + 1)
        if passing.any():
            pred = predict_lut(model, "ndvi", ndvi[passing])
            block = prod_out[r0:r0 + nrows]
            block[passing] = pred
            ids = fid[passing]
            n_pass += np.bincount(ids, minlength=n_fields + 1)
            sum_prod += np.bincount(ids, weights=pred, minlength=n_fields + 1)
            sum_ndvi_pass += np.bincount(ids, weights=ndvi[passing], minlength=n_fields + 1)
            if ndvi_max_train is not None:
                above_train += int((ndvi[passing] > ndvi_max_train).sum())

    px_ha = src.pixel_area_ha
    fields = boundary[["_fid", "nama_petak"]].copy()
    idx = fields["_fid"].to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_prod = np.where(n_pass[idx] > 0, sum_prod[idx] / n_pass[idx], np.nan)
        fields["luas_petak_ha"] = n_inside[idx] * px_ha
        fields["luas_lolos_ha"] = n_pass[idx] * px_ha
        fields["persen_lolos"] = np.where(n_inside[idx] > 0, 100.0 * n_pass[idx] / n_inside[idx], np.nan)
        fields["ndvi_rata2_lolos"] = np.where(n_pass[idx] > 0, sum_ndvi_pass[idx] / n_pass[idx], np.nan)
        fields["produktivitas_rata2_t_ha"] = mean_prod
        fields["produksi_piksel_lolos_t"] = sum_prod[idx] * px_ha
        fields["estimasi_produksi_petak_t"] = mean_prod * fields["luas_petak_ha"]

    tot_inside = int(n_inside[1:].sum())
    tot_pass = int(n_pass[1:].sum())
    mean_all = float(sum_prod[1:].sum() / tot_pass) if tot_pass else float("nan")
    totals = {
        "piksel_dalam_batas": tot_inside,
        "piksel_lolos": tot_pass,
        "persen_lolos": 100.0 * tot_pass / tot_inside if tot_inside else 0.0,
        "luas_sawah_ha": tot_inside * px_ha,
        "luas_lolos_ha": tot_pass * px_ha,
        "produktivitas_rata2_t_ha": mean_all,
        "produksi_piksel_lolos_t": float(sum_prod[1:].sum() * px_ha),
        "estimasi_produksi_area_penuh_t": mean_all * tot_inside * px_ha if tot_pass else float("nan"),
        "luas_piksel_ha": px_ha,
    }

    warnings = list(src.warnings)
    if tot_inside == 0:
        raise InputError("Tidak ada piksel citra yang valid di dalam batas sawah.")
    if tot_pass == 0:
        warnings.append(
            f"Tidak ada piksel dengan NDVI ≥ {threshold:.2f}. Kemungkinan citra tidak berada di fase vegetatif puncak, atau tertutup awan."
        )
    elif totals["persen_lolos"] < 30:
        warnings.append(
            f"Hanya {totals['persen_lolos']:.0f}% piksel sawah yang lolos ambang NDVI ≥ {threshold:.2f}. "
            "Periksa apakah tanggal citra tepat di fase vegetatif puncak."
        )
    if above_train and tot_pass:
        share = 100.0 * above_train / tot_pass
        if share >= 1:
            warnings.append(
                f"{share:.0f}% piksel lolos punya NDVI di atas nilai tertinggi data latih model ({ndvi_max_train:.2f}). "
                "Random Forest tidak mengekstrapolasi, jadi prediksi piksel tersebut tertahan di nilai tertinggi model."
            )

    return Result(
        ndvi=ndvi_out,
        productivity=prod_out,
        transform=src.transform,
        crs=src.crs,
        pixel_area_ha=px_ha,
        threshold=threshold,
        fields=fields,
        totals=totals,
        warnings=warnings,
        model_id=model_entry["id"],
        unit=model_entry.get("target_unit", "t/ha"),
    )


# ------------------------------------------------------------------- ekspor

def to_geotiff(arr: np.ndarray, result: Result, nodata: float | None) -> bytes:
    """Tulis array (tanpa disalin) sebagai GeoTIFF terkompresi. Untuk NDVI pakai nodata=NaN."""
    data = arr
    profile = {
        "driver": "GTiff", "dtype": "float32", "count": 1,
        "height": data.shape[0], "width": data.shape[1],
        "crs": result.crs, "transform": result.transform, "nodata": nodata,
        "compress": "deflate", "tiled": True, "blockxsize": 256, "blockysize": 256,
    }
    with MemoryFile() as mem:
        with mem.open(**profile) as dst:
            dst.write(data, 1)
        return mem.read()


def fields_csv(result: Result) -> bytes:
    df = result.fields.drop(columns=["_fid"]).copy()
    buf = io.StringIO()
    df.to_csv(buf, index=False, float_format="%.4f")
    return buf.getvalue().encode("utf-8")


def fields_geojson(result: Result, boundary: gpd.GeoDataFrame) -> bytes:
    gdf = boundary.merge(result.fields.drop(columns=["nama_petak"]), on="_fid").drop(columns=["_fid"])
    return json.dumps(json.loads(gdf.to_json(na="null")), ensure_ascii=False).encode("utf-8")
