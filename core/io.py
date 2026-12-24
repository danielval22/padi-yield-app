"""Membaca dan memvalidasi input pengguna: batas sawah (vektor) dan citra Sentinel-2 (raster)."""
from __future__ import annotations

import tempfile
import zipfile
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.io import MemoryFile
from rasterio.windows import Window, from_bounds
from shapely import make_valid
from shapely.geometry import box

from . import config


class InputError(ValueError):
    """Kesalahan input yang pesannya aman ditampilkan ke pengguna."""


# ---------------------------------------------------------------- batas sawah

BOUNDARY_TYPES = ["geojson", "json", "zip", "kml", "gpkg"]
NAME_COLUMNS = ["nama", "name", "nama_petak", "petak", "id_petak", "id", "fid"]


def read_boundary(data: bytes, filename: str) -> gpd.GeoDataFrame:
    """Baca batas sawah dari GeoJSON, Shapefile (.zip), KML, atau GeoPackage.

    Hasil selalu dalam EPSG:4326 dengan kolom `_fid` (1..n) dan `nama_petak`.
    """
    suffix = Path(filename).suffix.lower()
    if suffix.lstrip(".") not in BOUNDARY_TYPES:
        raise InputError(
            f"Format batas sawah '{suffix}' belum didukung. Gunakan GeoJSON, Shapefile dalam .zip, KML, atau GeoPackage."
        )

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        if suffix == ".zip":
            try:
                with zipfile.ZipFile(_bytes_io(data)) as zf:
                    zf.extractall(tmp)
            except zipfile.BadZipFile as exc:
                raise InputError("File .zip rusak atau bukan arsip zip.") from exc
            shp = sorted(p for p in tmp.rglob("*.shp") if not p.name.startswith("._"))
            if not shp:
                raise InputError("Tidak ada file .shp di dalam .zip. Pastikan .shp, .shx, .dbf, dan .prj ikut dikompres.")
            path = shp[0]
            if not path.with_suffix(".prj").exists() and not path.with_suffix(".PRJ").exists():
                raise InputError("Shapefile tidak punya file .prj, jadi sistem koordinatnya tidak diketahui. Sertakan file .prj di dalam .zip.")
        else:
            path = tmp / f"boundary{suffix}"
            path.write_bytes(data)
        try:
            gdf = gpd.read_file(path)
        except Exception as exc:  # pyogrio memberi pesan GDAL yang teknis
            raise InputError(f"Batas sawah tidak bisa dibaca: {exc}") from exc

    if gdf.empty:
        raise InputError("File batas sawah tidak berisi fitur apa pun.")
    if gdf.crs is None:
        if suffix in (".geojson", ".json", ".kml"):
            gdf = gdf.set_crs(4326)  # GeoJSON (RFC 7946) dan KML selalu WGS 84
        else:
            raise InputError("Batas sawah tidak punya sistem koordinat (CRS).")

    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()
    gdf["geometry"] = gdf.geometry.apply(make_valid)
    gdf = gdf.explode(index_parts=False)
    gdf = gdf[gdf.geometry.geom_type.isin(["Polygon", "MultiPolygon"])]
    if gdf.empty:
        raise InputError("Batas sawah harus berupa poligon. File ini hanya berisi titik atau garis.")

    gdf = gdf.to_crs(4326).reset_index(drop=True)
    name_col = _pick_name_column(gdf)
    gdf["nama_petak"] = (
        gdf[name_col].astype(str) if name_col else [f"Petak {i + 1}" for i in range(len(gdf))]
    )
    gdf["_fid"] = np.arange(1, len(gdf) + 1, dtype="int32")
    return gdf[["_fid", "nama_petak", "geometry"]]


def _pick_name_column(gdf: gpd.GeoDataFrame) -> str | None:
    """Kolom nama menurut urutan prioritas NAME_COLUMNS, abaikan kolom yang kosong semua."""
    lower = {c.lower(): c for c in gdf.columns if c != "geometry"}
    for cand in NAME_COLUMNS:
        col = lower.get(cand)
        if col is not None and gdf[col].astype(str).str.strip().replace({"None": "", "nan": ""}).ne("").any():
            return col
    return None


def boundary_outside_study_area(gdf: gpd.GeoDataFrame) -> bool:
    return not gdf.union_all().intersects(box(*config.STUDY_BBOX))


# ---------------------------------------------------------------------- citra

@dataclass
class ImageSpec:
    layout: str = "multiband"  # "multiband" | "separate"
    red_band: int = 1
    nir_band: int = 2
    value_type: str = "dn"  # "dn" | "reflectance"
    quantification: float = config.S2_QUANTIFICATION
    offset: float = config.S2_OFFSET_PB04


@dataclass
class ImageSource:
    """Dataset rasterio yang sudah dibuka beserta band Red dan NIR."""

    red: rasterio.DatasetReader
    red_bidx: int
    nir: rasterio.DatasetReader
    nir_bidx: int
    window: Window
    warnings: list[str] = field(default_factory=list)

    @property
    def crs(self):
        return self.red.crs

    @property
    def transform(self):
        return self.red.window_transform(self.window)

    @property
    def shape(self) -> tuple[int, int]:
        return int(self.window.height), int(self.window.width)

    @property
    def pixel_area_ha(self) -> float:
        a = self.red.transform
        return abs(a.a * a.e - a.b * a.d) / 10_000.0


def open_image(
    stack: ExitStack,
    spec: ImageSpec,
    boundary: gpd.GeoDataFrame,
    multiband: bytes | None = None,
    red_file: bytes | None = None,
    nir_file: bytes | None = None,
) -> ImageSource:
    """Buka citra dari bytes, validasi, dan hitung jendela baca yang menutup batas sawah."""
    if spec.layout == "multiband":
        if multiband is None:
            raise InputError("Unggah citra GeoTIFF multiband terlebih dahulu.")
        ds = _open_bytes(stack, multiband, "citra")
        red_ds = nir_ds = ds
    else:
        if red_file is None or nir_file is None:
            raise InputError("Unggah dua file: band Red (B4) dan band NIR (B8).")
        red_ds = _open_bytes(stack, red_file, "band Red")
        nir_ds = _open_bytes(stack, nir_file, "band NIR")
        if (red_ds.crs != nir_ds.crs or red_ds.transform != nir_ds.transform
                or red_ds.shape != nir_ds.shape):
            raise InputError("File band Red dan NIR harus punya CRS, ukuran piksel, dan cakupan yang sama persis.")

    # Dua file terpisah: masing-masing file dibaca dari band pertamanya
    red_bidx, nir_bidx = (spec.red_band, spec.nir_band) if spec.layout == "multiband" else (1, 1)
    for ds, bidx, label in ((red_ds, red_bidx, "Red"), (nir_ds, nir_bidx, "NIR")):
        if not 1 <= bidx <= ds.count:
            raise InputError(f"Band {label} = {bidx}, padahal file hanya punya {ds.count} band.")

    warnings: list[str] = []
    if red_ds.crs is None:
        raise InputError("Citra tidak punya sistem koordinat (CRS). Ekspor ulang sebagai GeoTIFF yang menyertakan CRS.")
    if not red_ds.crs.is_projected:
        raise InputError(
            f"Citra memakai koordinat geografis ({red_ds.crs.to_string()}), sehingga luas piksel tidak bisa dihitung dalam meter. "
            "Proyeksikan ke UTM dulu; untuk DIY gunakan WGS 84 / UTM zona 49S (EPSG:32749)."
        )
    units = (red_ds.crs.linear_units or "").lower()
    if units not in ("metre", "meter", "m"):
        raise InputError(f"Satuan CRS citra adalah '{units}', bukan meter. Proyeksikan ke UTM (EPSG:32749 untuk DIY).")

    res_x, res_y = red_ds.res
    if abs(res_x - config.EXPECTED_RES_M) > 0.5 or abs(res_y - config.EXPECTED_RES_M) > 0.5:
        warnings.append(
            f"Resolusi citra {res_x:g} × {res_y:g} m, bukan 10 m seperti band B4/B8 Sentinel-2. "
            "Hasil tetap dihitung dengan luas piksel sebenarnya."
        )

    bounds = boundary.to_crs(red_ds.crs).total_bounds
    img = red_ds.bounds
    inter = (max(bounds[0], img.left), max(bounds[1], img.bottom), min(bounds[2], img.right), min(bounds[3], img.top))
    if inter[0] >= inter[2] or inter[1] >= inter[3]:
        raise InputError("Batas sawah tidak bertampalan dengan citra. Periksa apakah keduanya berada di lokasi yang sama.")
    if inter != (bounds[0], bounds[1], bounds[2], bounds[3]):
        warnings.append("Sebagian batas sawah berada di luar cakupan citra; bagian itu tidak dihitung.")

    win = from_bounds(*inter, transform=red_ds.transform).round_offsets().round_lengths()
    win = win.intersection(Window(0, 0, red_ds.width, red_ds.height))
    n_pix = int(win.width) * int(win.height)
    if n_pix > config.MAX_PIXELS:
        raise InputError(
            f"Area yang diproses {n_pix:,} piksel, melebihi batas {config.MAX_PIXELS:,} piksel per proses. "
            "Proses per kabupaten atau potong batas sawah menjadi beberapa bagian."
        )
    return ImageSource(red_ds, red_bidx, nir_ds, nir_bidx, win, warnings)


def _open_bytes(stack: ExitStack, data: bytes, label: str) -> rasterio.DatasetReader:
    try:
        mem = stack.enter_context(MemoryFile(data))
        return stack.enter_context(mem.open())
    except Exception as exc:
        raise InputError(f"File {label} tidak bisa dibuka sebagai GeoTIFF: {exc}") from exc


def _bytes_io(data: bytes):
    import io

    return io.BytesIO(data)
