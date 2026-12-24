"""Estimasi produktivitas padi dari NDVI Sentinel-2 dengan Random Forest.

Tahap uji coba: DI Yogyakarta. Jalankan lokal dengan:  streamlit run app.py
"""
from __future__ import annotations

import json
import math
from contextlib import ExitStack

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from core import config
from core.io import (BOUNDARY_TYPES, ImageSpec, InputError, boundary_outside_study_area,
                     open_image, read_boundary)
from core.mapviz import BASEMAPS, build_map, result_overlays
from core.processing import fields_csv, fields_geojson, run_pipeline, to_geotiff
from core.recommender import load_model, load_registry, score_models, target_descriptors

APP_NAME = "Estimasi Produktivitas Padi"
CONTACT = "isi-email-pengelola@domain.ac.id"

# Logo sementara (malai padi, garis) — ganti dengan logo aplikasi Anda
_LOGO_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#a6d39f" '
    'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 21V9"/>'
    '<path d="M12 13c-3 0-5-2-5-5 3 0 5 2 5 5z"/><path d="M12 11c3 0 5-2 5-5-3 0-5 2-5 5z"/>'
    '<path d="M12 16c-2.5 0-4.5-1.6-4.5-4 2.5 0 4.5 1.6 4.5 4z"/><path d="M12 15c2.5 0 4.5-1.6 4.5-4-2.5 0-4.5 1.6-4.5 4z"/></svg>'
)
LOGO_URI = "data:image/svg+xml;base64," + __import__("base64").b64encode(_LOGO_SVG.encode()).decode()

st.set_page_config(page_title=APP_NAME, page_icon=str(config.ROOT / "static" / "favicon.png"), layout="wide",
                   initial_sidebar_state="expanded")

st.html("""
<style>
/* header bawaan Streamlit (60px, transparan) menimpa bagian atas halaman; topbar diletakkan di bawahnya */
.block-container {padding-top: 4.1rem; padding-bottom: 2rem; max-width: 100%;}
[data-testid="stHeader"] {background: transparent;}
.st-key-topbar {background: linear-gradient(100deg, #001f11 0%, #003a20 40%, #00592f 75%, #00703c 100%);
  border-radius: 18px; padding: 8px 12px 8px 18px; min-height: 60px;
  box-shadow: 0 18px 48px -18px rgba(6,30,18,.35), 0 2px 8px rgba(6,30,18,.06);}
.st-key-topbar p, .st-key-topbar span {color: #fff;}
.st-key-topbar button[kind="tertiary"] p {color: rgba(255,255,255,.8); font-weight: 500; font-size: 15.5px;}
.st-key-topbar button[kind="tertiary"]:hover p {color: #fff;}
.st-key-topbar .st-key-btn_submit button {background: #fff; border: 0; border-radius: 11px;
  box-shadow: 0 0 0 4px rgba(73,169,66,.4);}
.st-key-topbar .st-key-btn_submit button p {color: #00703c; font-weight: 700;}
.brand {display: flex; align-items: center; gap: 12px; font-size: 17px; font-weight: 650;
  letter-spacing: -0.02em; color: #fff; white-space: nowrap;}
.brand-divider {width: 1px; height: 26px; background: rgba(255,255,255,.16);}
.brand-sub {font-size: 13.5px; font-weight: 500; color: rgba(255,255,255,.7);}
.chip-demo {display: inline-block; font-size: 12.5px; font-weight: 700; padding: 2px 10px;
  border-radius: 999px; background: rgba(212,154,31,.16); color: #8a5a00;}
.st-key-topbar .chip-demo {background: rgba(212,154,31,.25); color: #f0c46a;}
.step {display: flex; align-items: center; gap: 10px; font-size: 16px; font-weight: 700;
  margin: 6px 0 2px; color: #111a15;}
.step-num {display: inline-flex; width: 24px; height: 24px; border-radius: 999px; background: #e2f1e4;
  color: #00703c; font-size: 12.5px; font-weight: 700; align-items: center; justify-content: center;}
.fieldlog {font-size: 15px; color: #48574e;}
.fieldlog b {font-family: 'Outfit', sans-serif; font-size: 22px; font-weight: 600; color: #00703c;
  font-variant-numeric: proportional-nums; letter-spacing: -0.02em; margin-right: 4px;}
[data-testid="stMetricValue"] {font-family: 'Outfit', 'Plus Jakarta Sans', sans-serif; font-weight: 600;
  color: #00703c; letter-spacing: -0.02em;}
.legend {display: flex; align-items: center; gap: 10px; font-size: 13.5px; color: #48574e; margin-top: 4px;}
.legend-bar {flex: 1; height: 10px; border-radius: 999px; max-width: 320px;}
.legend-num {font-variant-numeric: tabular-nums;}
</style>
""")


# ----------------------------------------------------------------- utilitas

def fmt(x, d: int = 1) -> str:
    """Format angka gaya Indonesia: 1.234,5"""
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "–"
    s = f"{x:,.{d}f}"
    return s.replace(",", "_").replace(".", ",").replace("_", ".")


def step(n: int, title: str):
    st.markdown(f'<div class="step"><span class="step-num">{n}</span>{title}</div>', unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def demo_file(name: str) -> bytes:
    return (config.DEMO_DIR / name).read_bytes()


@st.cache_data(show_spinner=False)
def get_registry() -> list[dict]:
    return load_registry()


@st.cache_resource(show_spinner=False)
def get_model(model_id: str):
    entry = next(m for m in get_registry() if m["id"] == model_id)
    return load_model(entry)


@st.cache_data(show_spinner=False, max_entries=16)
def parse_boundary(token: str, _data: bytes, name: str):
    return read_boundary(_data, name)


@st.cache_data(show_spinner=False, max_entries=16)
def descriptors_for(token: str, _gdf) -> dict:
    return target_descriptors(_gdf)


# ------------------------------------------------------------------ dialog

@st.dialog("Tentang aplikasi", width="large")
def dlg_about():
    st.markdown(f"""
**{APP_NAME}** memperkirakan produktivitas dan produksi padi per piksel dari NDVI Sentinel-2
menggunakan model Random Forest Regression.

- Hanya piksel di dalam batas sawah dengan NDVI di atas ambang (default 0,70) yang diproses,
  karena hubungan NDVI–hasil hanya berlaku di fase vegetatif puncak.
- Model dipilih berdasarkan kemiripan lokasi: jarak, elevasi, kemiringan dan arah hadap lereng, serta curah hujan.
- Produksi per piksel = produktivitas × luas piksel. Piksel 10 m = 0,01 ha.

Wilayah uji coba saat ini: **{config.STUDY_NAME}**. Semua pemrosesan berjalan di server aplikasi;
file yang Anda unggah tidak disimpan setelah sesi berakhir.
""")


@st.dialog("Panduan format data", width="large")
def dlg_guide():
    st.markdown("""
**Batas sawah**
- GeoJSON, Shapefile dalam satu .zip (.shp, .shx, .dbf, .prj), KML, atau GeoPackage.
- Poligon. Kolom `nama` (atau `name`, `id`) dipakai sebagai nama petak.

**Citra Sentinel-2 L2A**
- GeoTIFF dengan CRS terproyeksi dalam meter. Untuk DIY: WGS 84 / UTM 49S (EPSG:32749).
- Resolusi 10 m. Band yang dipakai: B4 (Red) dan B8 (NIR).
- Satu file multiband (pilih nomor band Red dan NIR) atau dua file terpisah dengan grid yang sama persis.
- Maksimum 20 juta piksel (±45 × 45 km pada 10 m) di area yang diproses dan 300 MB per file. Proses per kabupaten bila perlu.

**Konversi DN ke reflektan**

`reflektan = (DN + BOA_ADD_OFFSET) / QUANTIFICATION_VALUE`

- `QUANTIFICATION_VALUE` = 10000.
- `BOA_ADD_OFFSET` = −1000 untuk processing baseline 04.00 atau lebih baru (produk sejak 25 Januari 2022), 0 untuk sebelumnya.
  Nilai pastinya ada di metadata produk (`MTD_MSIL2A.xml`).
- Faktor 10000 hilang dalam rumus NDVI, tetapi offset tidak. Karena itu konversi dilakukan sebelum NDVI dihitung.
- DN bernilai 0 dianggap no data.
""")


@st.dialog("Kontak")
def dlg_contact():
    st.markdown(f"Pertanyaan, laporan galat, atau kerja sama: **{CONTACT}**")


@st.dialog("Submit model", width="large")
def dlg_submit():
    st.markdown("""
Model yang dikirim ditinjau dulu sebelum masuk ke registri, karena file model scikit-learn
(.joblib/.pkl) dapat menjalankan kode saat dibuka. Isi metadata di bawah, unduh file JSON-nya,
lalu kirim bersama file model ke pengelola.
""")
    with st.form("submit_form"):
        c1, c2 = st.columns(2)
        name = c1.text_input("Nama model", placeholder="Sleman MT1 2025")
        region = c2.text_input("Wilayah", placeholder="Kab. Sleman, DIY")
        lat = c1.number_input("Lintang pusat area latih", -11.0, 6.0, -7.80, format="%.4f")
        lon = c2.number_input("Bujur pusat area latih", 95.0, 141.0, 110.40, format="%.4f")
        year = c1.number_input("Tahun", 2015, 2035, 2025)
        season = c2.selectbox("Musim tanam", ["MT1", "MT2", "MT3"])
        unit = c1.selectbox("Satuan output", ["t/ha", "ku/ha"])
        target = c2.selectbox("Jenis gabah", ["Gabah kering giling (GKG)", "Gabah kering panen (GKP)"])
        r2 = c1.number_input("R² validasi", 0.0, 1.0, 0.0, step=0.01)
        rmse = c2.number_input("RMSE validasi", 0.0, 50.0, 0.0, step=0.01)
        n = c1.number_input("Jumlah sampel", 1, 100000, 100)
        skl = c2.text_input("Versi scikit-learn saat melatih", placeholder="1.9.1")
        nmin = c1.number_input("NDVI minimum data latih", -1.0, 1.0, 0.65, step=0.01)
        nmax = c2.number_input("NDVI maksimum data latih", -1.0, 1.0, 0.90, step=0.01)
        author = st.text_input("Pembuat / institusi")
        ok = st.form_submit_button("Buat metadata", type="primary")
    if ok:
        if not name or not region or not skl:
            st.error("Isi nama model, wilayah, dan versi scikit-learn.")
            return
        meta = {
            "name": name, "region": region, "location": {"lat": lat, "lon": lon}, "year": int(year),
            "season": season, "features": ["ndvi"], "target": target, "target_unit": unit,
            "metrics": {"r2": r2, "rmse": rmse, "n": int(n)}, "ndvi_range_train": [nmin, nmax],
            "sklearn_version": skl, "author": author,
        }
        st.download_button("Unduh metadata.json", json.dumps(meta, indent=2, ensure_ascii=False),
                           file_name="metadata.json", mime="application/json", on_click="ignore")
        st.caption(f"Kirim metadata.json dan file model ke {CONTACT}.")


# ------------------------------------------------------------------ topbar

def topbar(demo: bool):
    with st.container(key="topbar", horizontal=True, vertical_alignment="center", gap="small"):
        chip = '<span class="chip-demo" title="Data sintetis, bukan pengukuran">Demo data</span>' if demo else ""
        st.html(f"""
<div class="brand">
  <img src="{LOGO_URI}" width="30" height="30" alt="">
  <span>{APP_NAME}</span><span class="brand-divider"></span>
  <span class="brand-sub">Uji coba · {config.STUDY_NAME}</span>{chip}
</div>""", width="content")
        st.space("stretch")
        if st.button("Tentang", type="tertiary", key="btn_about"):
            dlg_about()
        if st.button("Panduan data", type="tertiary", key="btn_guide"):
            dlg_guide()
        if st.button("Kontak", type="tertiary", key="btn_contact"):
            dlg_contact()
        if st.button("Submit model", key="btn_submit"):
            dlg_submit()


# ------------------------------------------------------------------ sidebar

BASELINES = {
    "≥ 04.00 · offset −1000": config.S2_OFFSET_PB04,
    "< 04.00 · offset 0": 0.0,
    "Atur manual": None,
}


def sidebar(registry: list[dict]) -> dict:
    s: dict = {"errors": [], "notes": []}
    with st.sidebar:
        demo = st.toggle("Gunakan data demo (sintetis)", key="use_demo",
                         help="Citra, batas sawah, DEM, curah hujan, dan model demo adalah data rekaan untuk mencoba alur aplikasi.")
        s["demo"] = demo

        # 1. Batas sawah
        step(1, "Batas sawah")
        if demo:
            s["boundary"] = ("demo:sawah_demo.geojson", demo_file("sawah_demo.geojson"), "sawah_demo.geojson")
            st.caption("16 petak sawah sintetis di Bantul.")
        else:
            up = st.file_uploader("GeoJSON, Shapefile (.zip), KML, atau GeoPackage", type=BOUNDARY_TYPES,
                                  key="up_boundary", max_upload_size=50)
            s["boundary"] = (f"{up.file_id}:{up.size}", up.getvalue(), up.name) if up else None
        s["gdf"] = None
        if s["boundary"]:
            try:
                s["gdf"] = parse_boundary(*s["boundary"])
                st.caption(f"{len(s['gdf'])} poligon terbaca.")
                if boundary_outside_study_area(s["gdf"]):
                    st.warning(f"Batas sawah berada di luar {config.STUDY_NAME}. DEM dan curah hujan acuan hanya mencakup "
                               f"{config.STUDY_NAME}, jadi pemilih model hanya memakai jarak.")
            except InputError as exc:
                st.error(str(exc))

        # 2. Citra
        step(2, "Citra Sentinel-2 L2A")
        layout = st.radio("Susunan file", ["Satu file multiband", "Dua file terpisah"], key="layout", horizontal=True)
        s["layout"] = "multiband" if layout.startswith("Satu") else "separate"
        s["img"] = {}
        if demo:
            if s["layout"] == "multiband":
                s["img"] = {"multiband": ("demo:b4b8", demo_file("s2_l2a_dn_b4_b8.tif"))}
            else:
                s["img"] = {"red_file": ("demo:b4", demo_file("s2_l2a_dn_b4.tif")),
                            "nir_file": ("demo:b8", demo_file("s2_l2a_dn_b8.tif"))}
            st.caption("Citra sintetis 13 × 13 km, DN L2A baseline 04.00, band 1 = B4, band 2 = B8.")
        elif s["layout"] == "multiband":
            up = st.file_uploader("GeoTIFF multiband", type=["tif", "tiff"], key="up_multi")
            if up:
                s["img"]["multiband"] = (f"{up.file_id}:{up.size}", up.getvalue())
        else:
            up_r = st.file_uploader("Band Red (B4)", type=["tif", "tiff"], key="up_red")
            up_n = st.file_uploader("Band NIR (B8)", type=["tif", "tiff"], key="up_nir")
            if up_r:
                s["img"]["red_file"] = (f"{up_r.file_id}:{up_r.size}", up_r.getvalue())
            if up_n:
                s["img"]["nir_file"] = (f"{up_n.file_id}:{up_n.size}", up_n.getvalue())

        red_b, nir_b = 1, 2
        if s["layout"] == "multiband":
            c1, c2 = st.columns(2)
            red_b = c1.number_input("Band Red (B4)", 1, 30, 1, key="red_band")
            nir_b = c2.number_input("Band NIR (B8)", 1, 30, 2, key="nir_band")
        vt = st.radio("Nilai piksel", ["DN (0–10000+)", "Reflektan (0–1)"], key="value_type", horizontal=True)
        spec = ImageSpec(layout=s["layout"], red_band=int(red_b), nir_band=int(nir_b),
                         value_type="dn" if vt.startswith("DN") else "reflectance")
        if spec.value_type == "dn":
            bl = st.selectbox("Processing baseline", list(BASELINES), key="baseline",
                              help="Baseline 04.00 berlaku untuk produk sejak 25 Januari 2022. "
                                   "Nilai pastinya ada di metadata MTD_MSIL2A.xml (BOA_ADD_OFFSET).")
            if BASELINES[bl] is None:
                c1, c2 = st.columns(2)
                spec.quantification = float(c1.number_input("QUANTIFICATION_VALUE", 1.0, 1e6, 10000.0, key="quant"))
                spec.offset = float(c2.number_input("BOA_ADD_OFFSET", -10000.0, 10000.0, -1000.0, key="offset"))
            else:
                spec.offset = BASELINES[bl]
            st.caption(f"Reflektan = (DN {'+' if spec.offset >= 0 else '−'} {abs(spec.offset):g}) / {spec.quantification:g}")
        s["spec"] = spec

        # 3. Ambang NDVI
        step(3, "Ambang NDVI")
        s["threshold"] = st.slider("NDVI minimum yang diproses", 0.50, 0.90, config.NDVI_DEFAULT_THRESHOLD,
                                   0.01, key="ndvi_thr",
                                   help="Model NDVI–hasil hanya berlaku di fase vegetatif puncak (NDVI sekitar 0,8). "
                                        "Piksel di bawah ambang ini tidak diprediksi.")

        # 4. Model
        step(4, "Model")
        weights = {}
        with st.expander("Bobot pemilih model"):
            for k, label in config.WEIGHT_LABELS.items():
                weights[k] = st.slider(label, 0.0, 1.0, config.DEFAULT_WEIGHTS[k], 0.05, key=f"w_{k}")
        s["ranking"] = None
        s["descriptors"] = None
        if s["gdf"] is not None:
            desc = descriptors_for(s["boundary"][0], s["gdf"])
            s["descriptors"] = desc
            s["ranking"] = score_models(desc, registry, weights)
            ids = list(s["ranking"]["id"])
            # batas sawah baru -> pilih otomatis model dengan skor tertinggi
            if st.session_state.get("_model_for") != s["boundary"][0]:
                st.session_state["model_id"] = ids[0]
                st.session_state["_model_for"] = s["boundary"][0]
        else:
            ids = [m["id"] for m in registry]
        by_id = {m["id"]: m for m in registry}

        def label(mid):
            if s["ranking"] is None:
                return by_id[mid]["name"]
            sc = float(s["ranking"].loc[s["ranking"]["id"] == mid, "skor"].iloc[0])
            return f"{fmt(sc, 0)} · {by_id[mid]['name']}"

        s["model_id"] = st.selectbox("Model RF", ids, format_func=label, key="model_id",
                                     help="Angka di depan adalah skor kemiripan (0–100). Diurutkan dari yang paling mirip dengan area Anda.")
        if config.REFERENCE_IS_DEMO:
            st.caption("DEM dan curah hujan acuan masih data demo sintetis.")

        ready = s["gdf"] is not None and (
            "multiband" in s["img"] if s["layout"] == "multiband" else {"red_file", "nir_file"} <= set(s["img"]))
        s["run"] = st.button("Jalankan prediksi", type="primary", width="stretch", disabled=not ready, key="btn_run")
        if not ready:
            st.caption("Lengkapi batas sawah dan citra untuk menjalankan prediksi.")
    return s


def signature(s: dict) -> tuple:
    spec = s["spec"]
    return (s["boundary"][0] if s["boundary"] else None,
            tuple(sorted((k, v[0]) for k, v in s["img"].items())),
            spec.layout, spec.red_band, spec.nir_band, spec.value_type, spec.quantification, spec.offset,
            round(s["threshold"], 4), s["model_id"])


# --------------------------------------------------------------- pemrosesan

def run(s: dict, entry: dict) -> dict:
    model, version_note = get_model(entry["id"])
    with ExitStack() as stack:
        src = open_image(stack, s["spec"], s["gdf"], **{k: v[1] for k, v in s["img"].items()})
        res = run_pipeline(src, s["spec"], s["gdf"], s["threshold"], model, entry)
    if version_note:
        res.warnings.insert(0, version_note)
    vals = res.productivity[res.productivity != config.NODATA]
    hist = None
    if vals.size:
        counts, edges = np.histogram(vals, bins=30)
        hist = pd.DataFrame({"awal": edges[:-1], "akhir": edges[1:], "piksel": counts})
    return {
        "signature": signature(s),
        "model_id": entry["id"], "model_name": entry["name"], "unit": res.unit,
        "threshold": res.threshold, "totals": res.totals, "fields": res.fields,
        "warnings": res.warnings, "overlays": result_overlays(res), "hist": hist,
        "tif_prod": to_geotiff(res.productivity, res, config.NODATA),
        "tif_ndvi": to_geotiff(res.ndvi, res, float("nan")),
        "csv": fields_csv(res), "geojson": fields_geojson(res, s["gdf"]),
    }


# ---------------------------------------------------------------- tampilan

def model_card(entry: dict, ranking: pd.DataFrame | None, desc: dict | None):
    st.markdown(f"#### {entry['name']}")
    if entry.get("demo"):
        st.markdown('<span class="chip-demo">Demo data</span>', unsafe_allow_html=True)
    m = entry["metrics"]
    c1, c2, c3 = st.columns(3)
    c1.metric("R²", fmt(m.get("r2"), 2))
    c2.metric("RMSE", f"{fmt(m.get('rmse'), 2)}")
    c3.metric("Sampel", fmt(m.get("n"), 0))
    rng = entry.get("ndvi_range_train", [None, None])
    st.markdown(
        f"- Target: {entry.get('target', '–')} ({entry.get('target_unit', 't/ha')})\n"
        f"- Musim: {entry.get('season', '–')} {entry.get('year', '')}\n"
        f"- Rentang NDVI data latih: {fmt(rng[0], 2)}–{fmt(rng[1], 2)}\n"
        f"- Validasi: {m.get('validation', '–')}\n"
        f"- Pembuat: {entry.get('author', '–')}"
    )
    if ranking is not None and desc is not None:
        st.markdown("**Kemiripan dengan area Anda**")
        st.caption(
            f"Area Anda: elevasi {fmt(desc.get('elevation_m'), 0)} m · lereng {fmt(desc.get('slope_deg'), 1)}° · "
            f"curah hujan {fmt(desc.get('rainfall_mm'), 0)} mm/tahun"
        )
        view = ranking[["nama", "skor", "jarak_km", "selisih_elevasi_m", "selisih_hujan_mm", "r2"]]
        st.dataframe(
            view, hide_index=True, width="stretch",
            column_config={
                "nama": st.column_config.TextColumn("Model"),
                "skor": st.column_config.ProgressColumn("Skor", min_value=0, max_value=100, format="%.0f"),
                "jarak_km": st.column_config.NumberColumn("Jarak (km)", format="%.0f"),
                "selisih_elevasi_m": st.column_config.NumberColumn("Δ elevasi (m)", format="%.0f"),
                "selisih_hujan_mm": st.column_config.NumberColumn("Δ hujan (mm)", format="%.0f"),
                "r2": st.column_config.NumberColumn("R²", format="%.2f"),
            },
        )


def results_card(r: dict):
    t = r["totals"]
    u = r["unit"]
    st.markdown("#### Hasil prediksi")
    st.caption(f"Model: {r['model_name']} · ambang NDVI ≥ {fmt(r['threshold'], 2)}")
    for w in r["warnings"]:
        st.warning(w)
    c1, c2 = st.columns(2)
    c1.metric("Produktivitas", f"{fmt(t['produktivitas_rata2_t_ha'], 2)} {u}",
              help="Rata-rata prediksi pada piksel yang lolos ambang NDVI.")
    c2.metric("Luas lolos", f"{fmt(t['luas_lolos_ha'], 1)} ha",
              help=f"{fmt(t['persen_lolos'], 0)}% dari {fmt(t['luas_sawah_ha'], 1)} ha sawah di dalam batas.")
    unit_prod = "t" if u == "t/ha" else "ku"
    c1.metric("Produksi lolos", f"{fmt(t['produksi_piksel_lolos_t'], 1)} {unit_prod}",
              help="Jumlah produktivitas × luas piksel, hanya untuk piksel yang lolos ambang NDVI.")
    c2.metric("Estimasi total", f"{fmt(t['estimasi_produksi_area_penuh_t'], 1)} {unit_prod}",
              help="Produktivitas rata-rata × luas seluruh sawah di dalam batas. Mengasumsikan piksel yang tidak lolos "
                   "berproduksi setara rata-rata piksel lolos.")
    st.caption(f"Luas per piksel {fmt(t['luas_piksel_ha'], 4)} ha · {fmt(t['piksel_lolos'], 0)} piksel diproses")
    st.markdown("**Unduh**")
    c1, c2 = st.columns(2)
    c1.download_button("Produktivitas .tif", r["tif_prod"], "produktivitas.tif", "image/tiff",
                       on_click="ignore", width="stretch", key="dl_prod")
    c2.download_button("NDVI .tif", r["tif_ndvi"], "ndvi.tif", "image/tiff",
                       on_click="ignore", width="stretch", key="dl_ndvi")
    c1.download_button("Rekap .csv", r["csv"], "rekap_petak.csv", "text/csv",
                       on_click="ignore", width="stretch", key="dl_csv")
    c2.download_button("Rekap .geojson", r["geojson"], "rekap_petak.geojson", "application/geo+json",
                       on_click="ignore", width="stretch", key="dl_geojson")


def main():
    registry = get_registry()
    topbar(st.session_state.get("use_demo", False))
    s = sidebar(registry)
    entry = next(m for m in registry if m["id"] == s["model_id"])

    if s["run"]:
        try:
            with st.spinner("Menghitung NDVI dan memprediksi produktivitas..."):
                st.session_state["result"] = run(s, entry)
        except InputError as exc:
            st.session_state.pop("result", None)
            st.error(str(exc))
        except MemoryError:
            st.session_state.pop("result", None)
            st.error("Memori server tidak cukup untuk area ini. Proses area yang lebih kecil, mis. per kecamatan.")

    r = st.session_state.get("result")
    stale = r is not None and r["signature"] != signature(s)
    if stale:
        r = None

    gdf = s["gdf"]
    parts = []
    if gdf is not None:
        parts.append(f"<b>{len(gdf)}</b> petak")
    if r:
        parts.append(f"<b>{fmt(r['totals']['luas_sawah_ha'], 1)}</b> ha sawah dalam citra")
        parts.append(f"<b>{fmt(r['totals']['persen_lolos'], 0)}%</b> lolos ambang NDVI")
    parts.append(f"<b>{len(registry)}</b> model di registri")
    st.markdown('<div class="fieldlog">' + " &nbsp;·&nbsp; ".join(parts) + "</div>", unsafe_allow_html=True)

    col_map, col_card = st.columns([1.7, 1], gap="medium")
    with col_map:
        with st.container(horizontal=True, vertical_alignment="center", gap="medium"):
            basemap = st.segmented_control("Peta dasar", list(BASEMAPS), default="Citra satelit", key="basemap",
                                           label_visibility="collapsed")
            overlay = None
            if r:
                names = [ov["name"] for ov in r["overlays"]]
                pick = st.segmented_control("Lapisan hasil", names, default=names[-1], key="result_layer",
                                            label_visibility="collapsed")
                overlay = next((ov for ov in r["overlays"] if ov["name"] == pick), None)
        base = "/" + st.get_option("server.baseUrlPath").strip("/")
        fmap = build_map(gdf, registry, overlay, s["model_id"], basemap=basemap or "Citra satelit",
                         leaflet_base=f"{base.rstrip('/')}/app/static/vendor/leaflet")
        st_folium(fmap, height=600, use_container_width=True, returned_objects=[], key="map")
        if overlay:
            leg = overlay["legend"]
            d = 2 if overlay["name"] == "NDVI" else 1
            st.html(
                f'<div class="legend"><span>{overlay["name"]}</span>'
                f'<span class="legend-num">{fmt(leg["min"], d)}</span>'
                f'<span class="legend-bar" style="background:{leg["css"]}"></span>'
                f'<span class="legend-num">{fmt(leg["max"], d)}</span></div>'
            )
    with col_card:
        with st.container(border=True):
            if r:
                results_card(r)
            else:
                if stale:
                    st.info("Input berubah sejak prediksi terakhir. Tekan Jalankan prediksi untuk memperbarui hasil.")
                elif gdf is None:
                    st.info("Unggah batas sawah dan citra di panel kiri, atau aktifkan data demo.")
                model_card(entry, s["ranking"], s["descriptors"])

    if r:
        st.markdown("#### Rekap per petak")
        u = r["unit"]
        st.dataframe(
            r["fields"].drop(columns=["_fid"]), hide_index=True, width="stretch",
            column_config={
                "nama_petak": "Petak",
                "luas_petak_ha": st.column_config.NumberColumn("Luas (ha)", format="%.2f"),
                "luas_lolos_ha": st.column_config.NumberColumn("Luas lolos (ha)", format="%.2f"),
                "persen_lolos": st.column_config.NumberColumn("Lolos (%)", format="%.0f"),
                "ndvi_rata2_lolos": st.column_config.NumberColumn("NDVI rata-rata", format="%.3f"),
                "produktivitas_rata2_t_ha": st.column_config.NumberColumn(f"Produktivitas ({u})", format="%.2f"),
                "produksi_piksel_lolos_t": st.column_config.NumberColumn("Produksi piksel lolos", format="%.2f"),
                "estimasi_produksi_petak_t": st.column_config.NumberColumn("Estimasi produksi petak", format="%.2f"),
            },
        )
        if r["hist"] is not None:
            st.markdown("#### Sebaran produktivitas piksel")
            chart = alt.Chart(r["hist"]).mark_bar(color="#49a942").encode(
                x=alt.X("awal:Q", bin="binned", title=f"Produktivitas ({u})"),
                x2="akhir:Q",
                y=alt.Y("piksel:Q", title="Jumlah piksel"),
                tooltip=[alt.Tooltip("awal:Q", format=".2f", title="Dari"),
                         alt.Tooltip("akhir:Q", format=".2f", title="Sampai"),
                         alt.Tooltip("piksel:Q", format=",", title="Piksel")],
            ).properties(height=220)
            st.altair_chart(chart, width="stretch")


main()
