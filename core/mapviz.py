"""Peta Leaflet (lewat folium) dan pewarnaan raster hasil."""
from __future__ import annotations

import base64
import io

import folium
import geopandas as gpd
import numpy as np
from PIL import Image
from rasterio.transform import array_bounds
from rasterio.warp import Resampling, calculate_default_transform, reproject

from . import config

# Warna mengikuti token UI kit (hijau TNC) dan tetap terbaca di peta citra satelit
NDVI_STOPS = [(0.0, "#8c510a"), (0.35, "#dfc27d"), (0.55, "#f6e8c3"), (0.7, "#80cdc1"), (0.85, "#1f8f45"), (1.0, "#00301a")]
PROD_STOPS = [(0.0, "#fff7bc"), (0.35, "#c2e699"), (0.65, "#49a942"), (1.0, "#00592f")]


def _hex(c: str) -> tuple[int, int, int]:
    c = c.lstrip("#")
    return int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)


def colorize(arr: np.ndarray, vmin: float, vmax: float, stops, nodata=None) -> np.ndarray:
    valid = np.isfinite(arr)
    if nodata is not None:
        valid &= arr != nodata
    t = np.where(valid, np.clip((arr - vmin) / max(vmax - vmin, 1e-9), 0, 1), 0.0)
    xs = [s[0] for s in stops]
    rgb = np.zeros(arr.shape + (4,), dtype="uint8")
    for i in range(3):
        rgb[..., i] = np.interp(t, xs, [_hex(s[1])[i] for s in stops]).astype("uint8")
    rgb[..., 3] = np.where(valid, 230, 0)
    return rgb


def gradient_css(stops) -> str:
    return "linear-gradient(90deg, " + ", ".join(f"{c} {p * 100:.0f}%" for p, c in stops) + ")"


def overlay(arr, transform, crs, vmin, vmax, stops, nodata=None, max_px=1400):
    """Reproyeksi ke EPSG:4326, warnai, dan kembalikan (data URL PNG, bounds [[s,w],[n,e]])."""
    h, w = arr.shape
    west, south, east, north = array_bounds(h, w, transform)
    # Perkecil dulu (ambil tiap k piksel) agar tidak menyalin array penuh; tampilan hanya ~max_px piksel
    k = max(1, int(max(h, w) // max_px))
    src = np.array(arr[::k, ::k], dtype="float32", copy=True)
    transform = transform @ transform.scale(w / src.shape[1], h / src.shape[0])
    if nodata is not None:
        src[src == nodata] = np.nan
    h, w = src.shape
    dst_t, dw, dh = calculate_default_transform(crs, "EPSG:4326", w, h, west, south, east, north)
    scale = max(dw, dh) / max_px
    if scale > 1:
        dw, dh = int(dw / scale), int(dh / scale)
        dst_t, dw, dh = calculate_default_transform(crs, "EPSG:4326", w, h, west, south, east, north,
                                                    dst_width=dw, dst_height=dh)
    dst = np.full((dh, dw), np.nan, dtype="float32")
    reproject(src, dst, src_transform=transform, src_crs=crs, src_nodata=np.nan,
              dst_transform=dst_t, dst_crs="EPSG:4326", dst_nodata=np.nan, resampling=Resampling.nearest)
    rgba = colorize(dst, vmin, vmax, stops)
    buf = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buf, format="PNG", optimize=True)
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    w_, s_, e_, n_ = array_bounds(dh, dw, dst_t)
    return url, [[s_, w_], [n_, e_]]


def result_overlays(result) -> list[dict]:
    """Overlay PNG siap tampil. Disimpan di session state sebagai pengganti array penuh."""
    url, bounds = overlay(result.ndvi, result.transform, result.crs, 0.0, 1.0, NDVI_STOPS)
    out = [{"name": "NDVI", "url": url, "bounds": bounds, "show": False,
            "legend": {"min": 0.0, "max": 1.0, "css": gradient_css(NDVI_STOPS)}}]
    lo, hi = prod_range(result)
    url, bounds = overlay(result.productivity, result.transform, result.crs, lo, hi, PROD_STOPS, nodata=config.NODATA)
    out.append({"name": f"Produktivitas ({result.unit})", "url": url, "bounds": bounds, "show": True,
                "legend": {"min": lo, "max": hi, "css": gradient_css(PROD_STOPS)}})
    return out


BASEMAPS = {
    "Citra satelit": ("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                      "Tiles &copy; Esri"),
    "OpenStreetMap": ("https://tile.openstreetmap.org/{z}/{x}/{y}.png",
                      '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'),
    "Topografi": ("https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{z}/{y}/{x}",
                  "Tiles &copy; Esri"),
}


def build_map(boundary: gpd.GeoDataFrame | None, registry: list[dict], overlay: dict | None = None,
              selected_model: str | None = None, basemap: str = "Citra satelit",
              leaflet_base: str = "/app/static/vendor/leaflet"):
    """Peta dengan SATU basemap dan paling banyak SATU overlay hasil.

    streamlit-folium menambahkan semua layer ke peta tanpa memedulikan `show`, sehingga pilihan
    basemap dan lapisan hasil dilakukan lewat kontrol Streamlit, bukan layer control Leaflet.
    """
    m = folium.Map(location=config.MAP_CENTER, zoom_start=10, tiles=None, control_scale=True)
    # Leaflet disajikan dari folder static aplikasi, bukan CDN pihak ketiga. Folium bawaan juga memuat
    # jQuery, Bootstrap, dan awesome-markers dari 5 CDN; peta ini tidak memakainya.
    m.default_js = [("leaflet", f"{leaflet_base}/leaflet.js")]
    m.default_css = [("leaflet_css", f"{leaflet_base}/leaflet.css")]
    url, attr = BASEMAPS.get(basemap, BASEMAPS["Citra satelit"])
    folium.TileLayer(tiles=url, attr=attr, name=basemap, max_zoom=19, control=False).add_to(m)

    if overlay is not None:
        folium.raster_layers.ImageOverlay(overlay["url"], bounds=overlay["bounds"], name=overlay["name"],
                                          zindex=2).add_to(m)

    if boundary is not None:
        folium.GeoJson(
            boundary[["nama_petak", "geometry"]].to_json(),
            name="Batas sawah",
            style_function=lambda _: {"color": "#ffffff", "weight": 1.6, "fillOpacity": 0.0},
            highlight_function=lambda _: {"weight": 3, "color": "#49a942"},
            tooltip=folium.GeoJsonTooltip(fields=["nama_petak"], aliases=["Petak"]),
        ).add_to(m)
        minx, miny, maxx, maxy = boundary.total_bounds
        m.fit_bounds([[miny, minx], [maxy, maxx]])

    fg = folium.FeatureGroup(name="Lokasi model")
    for e in registry:
        sel = e["id"] == selected_model
        folium.CircleMarker(
            location=[e["location"]["lat"], e["location"]["lon"]],
            radius=9 if sel else 6,
            color="#ffffff", weight=2, fill=True, fill_opacity=1.0,
            fill_color="#00703c" if sel else "#49a942",
            tooltip=f"{e['name']} · R² {e['metrics'].get('r2', float('nan')):.2f}",
        ).add_to(fg)
    fg.add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    return m


def prod_range(result) -> tuple[float, float]:
    v = result.productivity[result.productivity != config.NODATA]
    if v.size == 0:
        return 0.0, 1.0
    lo, hi = np.percentile(v, [2, 98])
    if hi - lo < 0.1:
        lo, hi = lo - 0.5, hi + 0.5
    return float(lo), float(hi)
