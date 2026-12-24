# Aturan kerja untuk agen/pengembang

Konteks lengkap proyek ada di dokumen serah-terima `01_KONTEKS_LENGKAP.md` (paket `padi-handoff`).
Ringkasan aturan:

- Python 3.12. Pasang: `pip install -r requirements.txt`. Jalankan: `streamlit run app.py`.
- Tes wajib lolos sebelum selesai: `pytest -q -W error` (27 tes). Uji browser opsional: `tests/e2e_browser.py`.
- Dependensi: ubah `requirements.in`, lalu kunci ulang dengan perintah `uv pip compile` di README.
  Semua paket harus berupa wheel untuk manylinux_2_31 (Streamlit Community Cloud, Debian 11).
- Tanpa Google Earth Engine. DEM dan curah hujan acuan ada di `data/reference/`.
- Model: scikit-learn RandomForestRegressor, satu fitur `ndvi`, entri di `models/registry.json`.
  Versi scikit-learn model = versi di requirements.txt. Jangan memuat .joblib yang belum direview.
- Antarmuka Bahasa Indonesia. Data contoh berlabel "Demo data". Jangan pakai logo TNC dari UI kit.
- Peta: satu basemap + satu overlay per render (streamlit-folium mengabaikan `show=False`).
  Leaflet disajikan dari `static/vendor/leaflet` — `.streamlit/config.toml` (enableStaticServing) wajib ada.
- Pesan galat untuk pengguna memakai `InputError` (core/io.py): sebut apa yang salah dan cara memperbaikinya.
