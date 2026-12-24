# Estimasi Produktivitas Padi (uji coba DI Yogyakarta)

Aplikasi Streamlit untuk memperkirakan produktivitas dan produksi padi per piksel dari NDVI
Sentinel-2 L2A dengan model Random Forest Regression, plus pemilih model berdasarkan kemiripan
lokasi (jarak, elevasi, lereng, arah hadap, curah hujan). Tanpa Google Earth Engine: semua data
berasal dari pengguna (citra, batas sawah) dan dari pembuat aplikasi (DEM, curah hujan, model).

> Data di `data/` dan model di `models/` saat ini **sintetis (demo)**. Ganti sebelum dipakai untuk analisis.

## Struktur

```
app.py                     UI Streamlit (topbar, sidebar alur kerja, peta, hasil)
core/io.py                 baca & validasi batas sawah dan citra
core/processing.py         DN -> reflektan -> NDVI -> mask -> prediksi RF -> produksi; ekspor
core/recommender.py        registri model, deskriptor lokasi dari DEM/curah hujan, skor kemiripan
core/mapviz.py             peta Leaflet (folium) dan pewarnaan raster
core/config.py             konstanta (ambang, batas piksel, bobot, path data)
models/registry.json       metadata model + file .joblib
data/reference/            DEM dan curah hujan acuan (untuk pemilih model)
data/demo/                 citra & batas sawah demo
static/                    font UI kit, Leaflet lokal, favicon
.streamlit/config.toml     tema dari Seagrass Map UI kit
requirements.txt           versi terkunci (Python 3.12, Debian 11 / Streamlit Community Cloud)
tests/                     uji otomatis (pytest) + uji browser (Playwright)
```

## Menjalankan di komputer sendiri

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Gunakan Python 3.12 agar sama dengan server.

## Deploy gratis ke Streamlit Community Cloud

1. Buat repo GitHub, unggah seluruh isi folder ini (tanpa `.venv`).
2. Buka https://share.streamlit.io, masuk dengan akun GitHub.
3. **Create app** → pilih repo, branch `main`, file `app.py`.
4. **Advanced settings** → Python **3.12**. Tidak perlu secrets.
5. **Deploy**. Instalasi pertama sekitar 2–4 menit. Tidak perlu `packages.txt`; semua paket tersedia sebagai wheel.

Catatan layanan gratis: repo publik → aplikasi publik (hanya 1 aplikasi privat per akun);
aplikasi tidur setelah 12 jam tanpa pengunjung (pengunjung berikutnya menekan tombol untuk membangunkan);
memori terbatas; file yang diunggah pengguna tidak disimpan permanen.
**Isi repo publik (termasuk model dan data acuan) dapat dilihat siapa pun.**

## Mengganti data demo dengan data Anda

### DEM dan curah hujan (`data/reference/`)
- `dem_diy.tif`: DEM (mis. DEMNAS), CRS apa pun, nodata terisi. Resolusi 30–100 m sudah cukup untuk pemilih model.
- `rain_annual_diy.tif`: curah hujan tahunan (mm), CRS apa pun.
- Hapus file `data/reference/DEMO_DATA` setelah diganti.
- Ukuran file per file sebaiknya < 100 MB (batas GitHub).

### Model (`models/`)
Simpan model scikit-learn dengan `joblib.dump(model, "models/<id>.joblib", compress=3)`.
Model dilatih dengan **DataFrame berkolom `ndvi`** (satu variabel). Tambahkan entri ke `models/registry.json`:

```json
{
  "id": "sleman-2025-mt1",
  "name": "Sleman MT1 2025",
  "region": "Sleman",
  "location": {"lat": -7.715, "lon": 110.36},
  "year": 2025,
  "season": "MT1",
  "features": ["ndvi"],
  "target": "Produktivitas gabah kering giling (GKG)",
  "target_unit": "t/ha",
  "metrics": {"r2": 0.71, "rmse": 0.38, "n": 120, "validation": "5-fold cross-validation"},
  "ndvi_range_train": [0.68, 0.89],
  "descriptors": {"elevation_m": 250, "slope_deg": 1.8, "aspect_northness": -0.1,
                  "aspect_eastness": 0.0, "rainfall_mm": 2600},
  "sklearn_version": "1.9.1",
  "file": "sleman-2025-mt1.joblib",
  "author": "Nama / institusi"
}
```

- `descriptors` = rata-rata di area latih. Untuk model di DIY, hitung dengan fungsi yang sama dengan aplikasi:
  `from core.recommender import target_descriptors; target_descriptors(gdf_area_latih)`.
- `aspect_northness`/`aspect_eastness` = rata-rata cos/sin arah hadap (0 untuk lahan datar).
- **Versi scikit-learn** saat melatih harus sama dengan `requirements.txt` (sekarang 1.9.1). Jika berbeda,
  ubah versi di `requirements.in`, lalu kunci ulang (lihat bawah) dan jalankan tes.
- Hanya tambahkan file .joblib yang Anda percaya: file joblib/pickle dapat menjalankan kode saat dibuka.

## Konversi DN dan aturan NDVI

- Reflektan = (DN + BOA_ADD_OFFSET) / 10000; offset −1000 untuk baseline ≥ 04.00 (sejak 25 Jan 2022), 0 sebelumnya.
- Hanya piksel di dalam batas sawah dengan NDVI ≥ ambang (default 0,70) yang diprediksi.
- Prediksi memakai metode interval ambang pohon: hasil identik dengan `model.predict` tetapi jauh lebih cepat.
- Produksi = produktivitas × luas piksel (10 m = 0,01 ha). Ditampilkan dua angka: produksi piksel lolos,
  dan estimasi seluruh sawah (rata-rata × luas sawah).

## Pengujian

```bash
pip install pytest
pytest -q                       # 27 tes: rumus, input, pipeline, pemilih model, aplikasi utuh (AppTest)
```

Uji browser (opsional, butuh `pip install playwright` dan `playwright install chromium`):

```bash
streamlit run app.py --server.headless true --server.port 8599 &
python tests/e2e_browser.py http://localhost:8599 hasil_e2e
```

Kunci ulang dependensi setelah mengubah `requirements.in`:

```bash
uv pip compile requirements.in --python-version 3.12 --python-platform x86_64-manylinux_2_31 \
   --only-binary :all: -o requirements.txt
```

Buat ulang data demo: `python scripts/make_demo_data.py`.
