# Konteks lengkap: Aplikasi Estimasi Produktivitas Padi (Crop Yield Prediction)

Dokumen serah-terima. Disusun 17 November 2026 dari percakapan 21 Oktober 2026 (Claude, sesi Claude Code
di claude.ai, Project "Website/Aplikasi Crop Yield Prediction"). Tujuannya: model atau pengembang lain bisa
melanjutkan tanpa membaca ulang percakapan.

Status singkat: **prototipe Streamlit berjalan penuh dengan data demo sintetis untuk DI Yogyakarta;
27 tes otomatis dan 14 pemeriksaan browser lolos. Belum di-deploy. Menunggu data asli pemilik proyek.**

---

## 1. Tentang proyek

Pemilik proyek adalah peneliti penginderaan jauh di bidang pertanian: monitoring kesehatan tanaman,
kesesuaian lahan, dan prediksi produktivitas dari variabel penentu (indeks vegetasi, curah hujan, elevasi,
dll.). Ia ingin membungkus analisisnya ke dalam website/aplikasi yang bisa dipakai orang lain, gratis
bagi pembuat dan pengguna.

Kebutuhan aslinya ada di `input-asli/promptpertanian.md`. Ringkasannya:

- **Analisis utama**: estimasi produktivitas padi dengan **Random Forest Regression (RFR)** dari **NDVI Sentinel-2**.
- Model RF yang sudah ada disimpan di backend, dipakai ulang untuk waktu/tempat lain.
- Karena model satu lokasi belum tentu cocok di lokasi lain, perlu **model pemilih** yang menentukan model RF
  mana yang paling cocok untuk suatu tempat berdasarkan: karakteristik fisik (elevasi, arah hadap lereng,
  kemiringan lereng dari DEM), iklim (curah hujan), dan **terutama jarak** ke lokasi pembuatan model
  (contoh: ada model Lombok dan Bandung, analisis di Yogya → cari yang paling dekat/mirip).
- **Input citra** dari pengguna dulu (API Copernicus nanti). Ada aturan format & band: wajib **Red (B4)** dan
  **NIR (B8)** Sentinel-2. Pilihan input **reflektan atau DN**; jika DN, konversi ke reflektan di pemrosesan.
- **Aturan NDVI**: padi harus di fase vegetatif puncak (NDVI ~>0,8), jadi hanya piksel NDVI > ambang
  (mis. 0,7) yang diproses.
- **Hasil**: produktivitas per piksel dan produksi = produktivitas × luas piksel, dengan satuan yang sesuai.
- **UI/UX**: peta (Leaflet) sebagai dasar; navbar (logo, contact, about, info dasar, tombol **Submit model**);
  sidebar berisi fitur utama (input citra, input batas sawah, dll.). Gaya mengikuti UI kit yang dilampirkan
  (`input-asli/seagrass-map-ui-kit.zip`).

---

## 2. Keputusan yang sudah diambil

| Tanggal | Keputusan | Alasan / sumber |
|---|---|---|
| 21 Okt 2026 | Bentuk produk: **aplikasi web GIS berbasis peta** dengan panel hasil bergaya dashboard (bukan dashboard murni) | Pengguna mengunggah data dan aplikasi menghitung; dashboard murni hanya menampilkan hasil jadi |
| 21 Okt 2026 | **Tanpa Google Earth Engine** | Permintaan pemilik: GEE butuh token. Semua data dari pengguna/pembuat aplikasi |
| 21 Okt 2026 | **Wilayah uji coba: DI Yogyakarta** | Permintaan pemilik |
| 21 Okt 2026 | Prototipe dibangun dengan **Streamlit (Python penuh)**, deploy target **Streamlit Community Cloud** (gratis) | Pemilik bertanya soal Streamlit dan menekankan "frontend & backend nyambung, tidak error". Streamlit = satu proses Python, tidak ada API/CORS yang bisa putus. Rekomendasi awal Claude (React + proses di browser, "opsi D") disimpan sebagai jalur lanjutan (lihat §15) |
| 21 Okt 2026 | Bahasa antarmuka sementara **Bahasa Indonesia** | UI kit menyarankan Inggris; keputusan final masih terbuka |
| 21 Okt 2026 | Batas pemrosesan **20 juta piksel per proses** | Hasil uji memori (lihat §11) |
| 21 Okt 2026 | Submit model = **form metadata → unduh metadata.json → kirim manual ke pengelola** | File joblib/pickle bisa menjalankan kode saat dibuka; Community Cloud tidak punya penyimpanan permanen |

---

## 3. Riset hosting gratis (dicek 21 Oktober 2026)

| Layanan | Temuan | Dampak |
|---|---|---|
| **Streamlit Community Cloud** | Gratis ("Totally free"), login GitHub, tanpa kartu kredit. Python default 3.12, Debian 11 (glibc 2.31). Repo publik → aplikasi publik; hanya **1 aplikasi privat** per akun. Tidur setelah **12 jam** tanpa trafik. Memori: dokumen resmi (Feb 2024) maks **2,7 GB**; sumber pihak ketiga 2026 menyebut **±1 GB**. Instalasi pakai **uv**, fallback pip. File runtime tidak permanen | Dipilih untuk prototipe |
| Hugging Face Spaces | Sejak pertengahan 2026, Space **Docker/Gradio baru butuh PRO ($9/bulan)**; hanya Space statis yang gratis | Tidak cocok untuk backend Python gratis |
| Render (free) | 512 MB RAM, 0,1 CPU, tidur setelah 15 menit tanpa trafik, bangun ±1 menit | Terlalu lemah untuk raster |
| Google Cloud Run | Kuota gratis besar tetapi butuh akun billing (kartu) | Alternatif bila ingin backend Python terpisah |
| Google Earth Engine Apps | Gratis nonkomersial (tier Community 150 EECU-jam/bulan), tapi citra unggahan sulit, model scikit-learn tidak bisa dimuat langsung, UI terbatas | Ditolak (juga karena butuh token) |
| Cloudflare Pages / GitHub Pages | Hosting statis gratis; Cloudflare Pages batas 25 MiB per file | Untuk opsi D (React di browser) |
| Copernicus Data Space Ecosystem | Akun gratis: 10.000 processing unit & 10.000 request/bulan (Sentinel Hub) | Untuk fitur citra otomatis nanti |

Daftar tautan sumber: `04_SUMBER.md`.

---

## 4. Arsitektur saat ini (Streamlit)

```mermaid
flowchart LR
  U[Pengguna di browser] -->|unggah batas sawah + GeoTIFF B4/B8| APP[app.py<br/>Streamlit UI]
  APP --> IO[core/io.py<br/>baca & validasi input]
  APP --> PR[core/processing.py<br/>DN→reflektan→NDVI→mask→RF→produksi]
  APP --> RC[core/recommender.py<br/>deskriptor lokasi + skor model]
  APP --> MV[core/mapviz.py<br/>peta folium/Leaflet]
  RC --> REF[(data/reference/<br/>DEM + curah hujan)]
  RC --> REG[(models/registry.json<br/>+ *.joblib)]
  MV --> LF[static/vendor/leaflet<br/>Leaflet 1.9.4 lokal]
```

Struktur kode (`kode/padi-yield-app/`):

```
app.py                     UI: topbar, sidebar alur kerja 1–4, peta, kartu model/hasil, tabel, histogram, dialog
core/__init__.py           set GDAL_CACHEMAX=128 sebelum rasterio diimpor
core/config.py             konstanta: path, bbox DIY, offset S2, MAX_PIXELS, CHUNK_ROWS, ambang NDVI, bobot & skala pemilih
core/io.py                 read_boundary (GeoJSON/.zip SHP/KML/GPKG), ImageSpec, open_image (validasi CRS/band/overlap/ukuran)
core/processing.py         to_reflectance, compute_ndvi, predict_lut (eksak), run_pipeline (per blok baris), ekspor GeoTIFF/CSV/GeoJSON
core/recommender.py        load_registry, load_model (cek versi sklearn), target_descriptors (DEM→lereng/arah hadap di UTM), score_models
core/mapviz.py             colorize, overlay (reproyeksi ke EPSG:4326 + PNG), result_overlays, build_map (1 basemap + 1 overlay)
models/registry.json       metadata 5 model demo
models/*.joblib            5 model RF demo (scikit-learn 1.9.1)
data/reference/            dem_diy.tif, rain_annual_diy.tif (SINTETIS) + penanda DEMO_DATA
data/demo/                 citra S2 DN sintetis (multiband & per band), batas sawah (GeoJSON, SHP .zip, KML)
scripts/make_demo_data.py  generator seluruh data & model demo
static/                    font UI kit, Leaflet 1.9.4 (BSD-2), favicon.png
.streamlit/config.toml     tema UI kit, enableStaticServing=true, maxUploadSize=300, toolbarMode=viewer
requirements.in / .txt     dependensi langsung / terkunci (50 paket)
tests/test_core.py         23 tes inti
tests/test_app.py          4 tes aplikasi utuh (Streamlit AppTest)
tests/e2e_browser.py       uji browser Playwright (manual)
README.md                  cara jalan, deploy, ganti data, skema registry
```

---

## 5. Alur analisis dan rumus (sudah terimplementasi)

1. **Batas sawah** — GeoJSON, Shapefile dalam .zip (wajib ada .prj), KML, GeoPackage. Diubah ke EPSG:4326.
   Geometri diperbaiki (`make_valid`), di-explode, hanya poligon. Kolom nama dipilih menurut prioritas
   `nama, name, nama_petak, petak, id_petak, id, fid` (yang tidak kosong). Kolom `_fid` 1..n.
2. **Citra** — GeoTIFF, CRS **terproyeksi dalam meter** (DIY: WGS 84 / UTM 49S, **EPSG:32749**); CRS geografis
   ditolak dengan pesan cara memperbaiki. Resolusi bukan 10 m → peringatan (luas piksel tetap dihitung
   dari transform). Satu file multiband (nomor band Red/NIR dipilih) atau dua file terpisah (grid harus
   identik; masing-masing dibaca band 1). Hanya jendela yang menutup batas sawah yang dibaca.
3. **DN → reflektan**: `ρ = (DN + BOA_ADD_OFFSET) / QUANTIFICATION_VALUE`, QUANTIFICATION_VALUE = 10000,
   BOA_ADD_OFFSET = **−1000 untuk processing baseline ≥ 04.00 (produk sejak 25 Januari 2022)**, 0 untuk
   sebelumnya, atau manual. DN 0 = no data. Faktor skala hilang dalam NDVI, **offset tidak** → wajib
   dikonversi sebelum NDVI. (Ekspor GEE `S2_SR_HARMONIZED` offset-nya sudah dihapus: cukup /10000.)
4. **NDVI** = (NIR − Red)/(NIR + Red). **Mask** = di dalam batas sawah ∧ data valid ∧ NDVI ≥ ambang
   (default 0,70, slider 0,50–0,90).
5. **Prediksi RF** per piksel lolos, metode **interval ambang pohon** (`predict_lut`): kumpulkan semua
   ambang dari semua pohon, petakan tiap piksel ke intervalnya dengan `searchsorted(side="left")`
   (aturan scikit-learn: x ≤ ambang → kiri; X float32 dibandingkan dengan ambang float64), jalankan
   `model.predict` hanya pada satu nilai wakil per interval. **Hasil identik dengan `model.predict`**
   (diuji termasuk nilai tepat di ambang), jauh lebih cepat. Fallback untuk model non-pohon: nilai unik.
6. **Produksi** per piksel = produktivitas (t/ha) × luas piksel (ha); 10 m → 0,01 ha.
   Ditampilkan **dua angka**: *produksi piksel lolos* dan *estimasi seluruh sawah* (rata-rata
   produktivitas × luas seluruh sawah di dalam batas), masing-masing dengan tooltip penjelasan.
7. **Peringatan otomatis**: % piksel lolos < 30%; tidak ada piksel lolos; ≥1% piksel lolos punya NDVI di
   atas NDVI maksimum data latih model (RF tidak mengekstrapolasi); versi scikit-learn model ≠ aplikasi;
   sebagian batas di luar citra; batas di luar DIY (pemilih hanya pakai jarak).
8. **Keluaran**: rekap per petak (luas, luas lolos, % lolos, NDVI rata-rata, produktivitas, produksi
   piksel lolos, estimasi produksi petak), histogram, unduhan GeoTIFF produktivitas (nodata −9999),
   GeoTIFF NDVI (nodata NaN), CSV, GeoJSON.

Pemrosesan per blok 512 baris (`CHUNK_ROWS`) agar hemat memori; hasil tidak berubah oleh ukuran blok (diuji).

---

## 6. Model pemilih (rekomendasi model RF)

Deskriptor area target (`target_descriptors`):
- centroid (dihitung di UTM), lalu
- dari DEM: jendela sekitar batas + buffer, **direproyeksi ke UTM** (zona otomatis dari centroid), gradien
  `np.gradient` → kemiringan (derajat) dan arah hadap (arah turun lereng, derajat dari utara);
  elevasi & kemiringan rata-rata di dalam batas (`all_touched=True`); arah hadap dirangkum sebagai
  `aspect_northness = Σcos/n_semua`, `aspect_eastness = Σsin/n_semua` hanya dari piksel lereng ≥ 1°
  (lahan datar menarik nilainya ke 0);
- curah hujan rata-rata di dalam batas.
Jika batas di luar cakupan raster acuan → nilai NaN dan komponen itu dilewati.

Skor tiap model (0–100):
`skor = 100 × Σ wᵢ·exp(−|Δᵢ|/skalaᵢ) / Σ wᵢ` (hanya komponen yang tersedia).

| Komponen | Selisih | Skala | Bobot default |
|---|---|---|---|
| Jarak | haversine centroid ↔ lokasi model (km) | 50 km | 0,35 |
| Elevasi | |Δ| m | 250 m | 0,20 |
| Curah hujan | |Δ| mm/tahun | 500 mm | 0,25 |
| Kemiringan | |Δ| derajat | 5° | 0,10 |
| Arah hadap | jarak vektor (northness, eastness) | 0,5 | 0,10 |

Bobot bisa digeser pengguna (expander "Bobot pemilih model"). Saat batas sawah baru dimuat, model dengan
skor tertinggi otomatis terpilih; pengguna tetap bisa mengganti. Deskriptor area latih tiap model ada di
`registry.json`.

Rencana tahap 2 (belum dibuat): Area of Applicability (Meyer & Pebesma 2021) dan/atau meta-model yang
memprediksi galat model di lokasi baru dari data validasi lintas lokasi.

---

## 7. Skema registri model (`models/registry.json`)

```json
{
  "schema_version": 1,
  "models": [{
    "id": "sleman-2025-mt1",
    "name": "Sleman MT1 2025",
    "region": "Sleman",
    "location": {"lat": -7.715, "lon": 110.36},
    "year": 2025, "season": "MT1",
    "features": ["ndvi"],
    "target": "Produktivitas gabah kering giling (GKG)",
    "target_unit": "t/ha",
    "metrics": {"r2": 0.71, "rmse": 0.38, "n": 120, "validation": "5-fold cross-validation"},
    "ndvi_range_train": [0.68, 0.89],
    "descriptors": {"elevation_m": 250, "slope_deg": 1.8, "aspect_northness": -0.1,
                    "aspect_eastness": 0.0, "rainfall_mm": 2600},
    "sklearn_version": "1.9.1",
    "file": "sleman-2025-mt1.joblib",
    "author": "Nama / institusi",
    "demo": false
  }]
}
```

- Model dilatih dengan **DataFrame berkolom `ndvi`** (satu variabel). Versi ini menolak model dengan
  `features` selain `["ndvi"]` (pesan jelas).
- Simpan: `joblib.dump(model, "models/<id>.joblib", compress=3)`.
- Versi scikit-learn saat melatih harus sama dengan `requirements.txt` (sekarang **1.9.1**).
- Deskriptor model di DIY dihitung dengan fungsi yang sama: `target_descriptors(gdf_area_latih)`.

5 model demo saat ini (semua sintetis, `"demo": true`):

| id | R² | RMSE | Elevasi | Curah hujan |
|---|---|---|---|---|
| sleman-2024-mt1 | 0,569 | 0,403 | 252 m | 2618 mm |
| bantul-2024-mt1 | 0,702 | 0,352 | 72 m | 2253 mm |
| kulonprogo-2023-mt2 | 0,583 | 0,366 | 90 m | 2351 mm |
| lomboktengah-2023-mt1 | 0,439 | 0,355 | 120 m | 1450 mm |
| bandung-2024-mt1 | 0,711 | 0,395 | 680 m | 2350 mm |

---

## 8. UI: penerapan Seagrass Map UI kit di Streamlit

UI kit (versi 2026-10-21.3, dari Seagrass Data Portal) berisi token CSS light/dark, CSS halaman peta,
font **Plus Jakarta Sans** & **Outfit**, 23 ikon garis, komponen (AppShell, TopBar, Toolkit, Lens,
DatasetCard, FieldLog, ZoomLadder, Markers, Dialog, Field, RadioCard, Range, Switch, Chip, Badge, Menu,
SearchBox, MapNote, EmptyCard, PhoneShell), `layout.md`, `types/index.d.ts` (sumbernya React).
Prinsip isi kit: label & angka di depan, sentence case, tanpa emoji/tanda seru, data contoh diberi chip
**Demo data**, pesan galat menyebut penyebab + cara memperbaiki. **Logo di kit adalah logo The Nature
Conservancy (TNC) — tidak boleh dipakai; sudah diganti logo sementara (malai padi).**

Yang diterapkan:

| Kit | Di aplikasi Streamlit |
|---|---|
| Token warna (`--tnc-green #00703c`, `--tnc-leaf #49a942`, `--ink #111a15`, `--tint #e2f1e4`, bar gradient `#001f11→#003a20→#00592f→#00703c`) | `.streamlit/config.toml` (theme) + CSS di `app.py` |
| Font | `static/fonts/*.woff2` via `[[theme.fontFaces]]` (butuh `enableStaticServing=true`) |
| TopBar (bar hijau gelap, tombol putih "Submit model") | `st.container(key="topbar", horizontal=True)` + CSS `.st-key-topbar` |
| Panel kiri | sidebar Streamlit: langkah 1 Batas sawah → 2 Citra → 3 Ambang NDVI → 4 Model → Jalankan |
| FieldLog | baris ringkas angka di atas peta (`.fieldlog`) |
| DatasetCard / Markers | penanda lokasi model di peta + kartu model (R², RMSE, sampel, rentang NDVI, tabel kemiripan) |
| Kartu kanan | kartu hasil (4 metrik, peringatan, 4 tombol unduh) |
| Toolkit "Map style" / Layers | `st.segmented_control` basemap (Citra satelit, OpenStreetMap, Topografi) + lapisan hasil (NDVI/Produktivitas) |
| Dialog | `@st.dialog`: Tentang, Panduan data, Kontak, Submit model |
| Chip Demo data | di topbar & kartu model saat data demo aktif |

Belum bisa: panel melayang di atas peta layar penuh, tema gelap, ZoomLadder, Lens. Untuk itu perlu opsi D (§15).

Format angka di metrik: gaya Indonesia (1.234,5). Tabel `st.dataframe` masih titik desimal (format printf).

---

## 9. Stack dan kompatibilitas

`requirements.txt` dikunci dengan `uv pip compile requirements.in --python-version 3.12
--python-platform x86_64-manylinux_2_31 --only-binary :all:` (50 paket). Versi utama:

streamlit 1.66.0 · streamlit-folium 0.27.4 · folium 0.20.0 · rasterio 1.5.2 (GDAL 3.12.2) ·
geopandas 1.2.0 · pyogrio 0.13.0 · shapely 2.2.0 · pyproj 3.8.0 · scikit-learn 1.9.1 · joblib 1.6.0 ·
numpy 2.5.4 · pandas 3.0.6 · altair · pillow. Leaflet 1.9.4 disajikan lokal (tanpa CDN).

| Platform | Status (dicek 21 Okt 2026) |
|---|---|
| Streamlit Community Cloud (Python 3.12, Debian 11) | Semua wheel ≤ manylinux_2_28 → terpasang tanpa `packages.txt`; diuji instal bersih via uv |
| Windows (Python 3.12 & 3.13) | Semua paket ada wheel (pip menambah `tzdata` otomatis untuk pandas) |
| macOS | Butuh **macOS 15+** (wheel pyproj 3.8.0: macosx_14_0_arm64 / macosx_15_0_x86_64; paket lain butuh 15 di arm64). Mac lebih lama → pakai deploy online |

---

## 10. Pengujian

- `pytest -q` → **27 tes lolos** (diulang 17 Nov 2026, log: `bukti-uji/pytest_log_2026-11-17.txt`),
  juga dengan `-W error` (semua warning dianggap galat), di venv bersih Python 3.12.
  - Rumus: reflektan, NDVI, efek offset vs skala.
  - Prediksi `predict_lut` identik dengan `model.predict` (200 ribu nilai + nilai tepat di ambang).
  - Input: 3 format batas sawah memberi luas sama; tolak titik, zip tanpa .shp, citra CRS geografis,
    tidak bertampalan, nomor band salah, melebihi batas piksel.
  - Pipeline dibandingkan dengan perhitungan numpy independen (jumlah piksel, produksi, rata-rata).
  - Multiband = dua file = input reflektan; ukuran blok tidak mengubah hasil; jumlah per petak = total.
  - Ekspor GeoTIFF/CSV/GeoJSON valid; overlay memperkecil raster besar.
  - Pemilih: sawah demo Bantul → model Bantul teratas; Lombok & Bandung terbawah; di luar DIY → jarak saja.
  - Aplikasi utuh (AppTest): mulai tanpa input, alur demo end-to-end, ganti susunan file (hasil usang lalu
    dijalankan ulang, angka sama), ambang lebih tinggi → produksi lebih kecil, offset manual, ganti model,
    keempat dialog.
- **Uji browser** (Playwright + Chromium, `tests/e2e_browser.py`) → **14/14 lolos**: halaman terbuka,
  unggah Shapefile .zip lewat uploader asli (16 poligon), rekomendasi "93 · Bantul MT1 2024 (demo)",
  unggah GeoTIFF, hasil tampil (Produktivitas 6,01 t/ha; Produksi lolos 6.280,4 t; Luas lolos 1.044,8 ha;
  Estimasi total 7.263,9 t), tanpa exception, peta Leaflet + overlay, hanya satu basemap dimuat, ganti ke
  OSM, ganti ke NDVI, font termuat, unduhan GeoTIFF valid (985×957, EPSG:32749), unduhan CSV, dialog Submit
  model. Bukti: `bukti-uji/uji-browser/`. (Tile Esri gagal dimuat di sandbox karena jaringan diblokir; bukan bug.)
- **Uji memori** (`bukti-uji/uji-memori/`): citra 25 juta piksel (5000×5000, file 40 MB) → pipeline 5,9 s,
  overlay+ekspor 8,8 s, **puncak RSS ±809 MB** (sebelum optimasi 935 MB). Hasil per sesi ±100 MB
  (overlay 16,8 MB + GeoTIFF 83 MB). Karena itu `MAX_PIXELS = 20_000_000` (cukup untuk satu kabupaten DIY:
  Sleman ±9 juta, Bantul ±7,5 juta piksel pada 10 m).

---

## 11. Bug yang ditemukan dan diperbaiki (penting untuk pengembang berikutnya)

| # | Gejala | Akar masalah | Perbaikan |
|---|---|---|---|
| 1 | Mode "dua file terpisah" gagal: band NIR = 2 padahal file 1 band | Nomor band multiband dipakai juga untuk file terpisah | Mode terpisah selalu membaca band 1 (`core/io.py`) |
| 2 | KML memberi nama petak salah (kolom `id` kosong) | Kolom nama dipilih menurut urutan kolom file | Pilih menurut urutan prioritas, abaikan kolom kosong (`_pick_name_column`) |
| 3 | Model terpilih tidak ikut rekomendasi setelah batas sawah diganti | `st.selectbox` mempertahankan nilai lama selama masih ada di opsi | Saat token batas sawah berubah, set `st.session_state["model_id"]` ke skor tertinggi |
| 4 | Basemap CartoDB berpotensi gagal | Folium memberi tahu: CartoDB kini butuh API key | Ganti ke Esri World Topo |
| 5 | Tombol di topbar tidak bisa diklik | Header bawaan Streamlit (60 px, transparan) menimpa topbar | `padding-top: 4.1rem` pada `.block-container`, `toolbarMode = "viewer"` |
| 6 | Tiga basemap dimuat sekaligus; yang tampil yang terakhir | **streamlit-folium menambahkan semua layer ke peta dan mengabaikan `show=False`** | Pilihan basemap & lapisan hasil lewat `st.segmented_control`; peta hanya berisi 1 basemap + 1 overlay |
| 7 | Prediksi bergeser hingga 0,19 t/ha di sebagian piksel | LUT awal membulatkan NDVI 4 desimal; ambang RF sering sama di banyak pohon | Metode interval ambang pohon (eksak) |
| 8 | RuntimeWarning cast NaN → uint8 di pewarnaan | NaN masuk `np.interp` | `t = where(valid, …, 0)` |
| 9 | PendingDeprecationWarning Affine `*` | API affine baru | Pakai operator `@` |
| 10 | Peta bergantung pada 5 CDN (jsdelivr, cdnjs, bootstrapcdn…) | Default folium memuat Leaflet, jQuery, Bootstrap, awesome-markers dari CDN | `m.default_js/default_css` ke `static/vendor/leaflet` (path memperhitungkan `server.baseUrlPath`) |
| 11 | Puncak memori tinggi | Overlay menyalin array penuh; ekspor menyalin; cache GDAL default 5% RAM host | Decimate sebelum reproyeksi, ekspor tanpa salin, `GDAL_CACHEMAX=128` |

Catatan lingkungan (bukan bug aplikasi): di sandbox pengembangan `pip` tidak bisa menjangkau PyPI sedangkan
`uv` bisa; `pkill -f "<pola>"` ikut membunuh shell yang baris perintahnya berisi pola itu.

---

## 12. Jebakan teknis yang perlu diingat

- Streamlit `st.container(key="x")` → elemen DOM punya kelas `.st-key-x` (dipakai untuk CSS topbar).
- `st.html` membersihkan `<svg>` inline → logo dibuat sebagai `<img src="data:image/svg+xml;base64,…">`.
- `st.segmented_control` dirender sebagai `role="radio"` (penting untuk locator Playwright).
- AppTest tidak praktis untuk `file_uploader` → ada toggle **"Gunakan data demo"** yang memakai jalur kode sama.
- `st.cache_data` dengan parameter berawalan `_` tidak di-hash → kunci cache memakai token `file_id:size`.
- Hasil disimpan di `st.session_state["result"]` beserta `signature` input; jika input berubah, hasil
  dianggap usang dan disembunyikan.
- Ikon Material Streamlit dan `page_icon=":material/…"` memicu unduhan font dari fonts.gstatic.com →
  diganti `static/favicon.png`, tanpa ikon di tombol.
- Folium `TileLayer("CartoDB positron")` butuh API key sekarang.
- `.streamlit/config.toml` **wajib ikut terunggah ke GitHub**: tanpa `enableStaticServing` peta (Leaflet lokal)
  dan font tidak muncul.
- Model joblib dari pihak lain jangan dimuat sebelum direview (eksekusi kode saat unpickle).
- Isi repo publik (model, data acuan) dapat dilihat siapa pun.

---

## 13. Batasan dan risiko yang diketahui

- Memori Community Cloud tidak pasti (2,7 GB resmi lama vs ±1 GB laporan 2026). Banyak pengguna bersamaan
  × ±100 MB hasil per sesi.
- Aplikasi tidur setelah 12 jam tanpa pengunjung.
- Basemap Esri/OSM bergantung pada layanan tile pihak ketiga (syarat pemakaian & atribusi sudah dipasang).
- RF satu variabel = fungsi tangga, tidak mengekstrapolasi; NDVI jenuh di atas ±0,8.
- Estimasi seluruh sawah mengasumsikan piksel tidak lolos berproduksi setara rata-rata piksel lolos.
- Belum ada mask awan (band SCL), belum ada input tanggal akuisisi.
- Hanya model dengan satu fitur `ndvi`.

---

## 14. Yang perlu disiapkan pemilik proyek

1. DEM DIY (mis. DEMNAS) → `data/reference/dem_diy.tif`; curah hujan tahunan → `data/reference/rain_annual_diy.tif`;
   lalu hapus `data/reference/DEMO_DATA`. Resolusi 30–100 m cukup; < 100 MB per file (batas GitHub).
2. Model RF (.joblib) + versi scikit-learn yang dipakai saat melatih.
3. Metadata tiap model: lokasi, tahun & musim tanam, R², RMSE, n, satuan (t/ha atau ku/ha; GKG atau GKP),
   rentang NDVI data latih, deskriptor area latih.
4. Nama aplikasi, logo, email kontak (sekarang placeholder `isi-email-pengelola@domain.ac.id`).
5. Keputusan bahasa UI dan repo publik vs satu-satunya slot aplikasi privat.

---

## 15. Backlog / tahap berikutnya

1. Ganti data demo dengan data asli DIY, jalankan `pytest`, deploy ke Streamlit Community Cloud.
2. Hapus/ubah tes yang bergantung pada data demo (mis. "model Bantul teratas") setelah data asli masuk.
3. Mask awan dari band SCL; input tanggal akuisisi; pencarian lokasi.
4. Penyimpanan kiriman model (GitHub API dengan token di secrets, atau Supabase) + antrean review.
5. Dukungan model multi-variabel (NDVI + curah hujan/elevasi per piksel).
6. Pemilih model tahap 2 (AOA / meta-model galat).
7. Citra otomatis Copernicus Data Space (kredensial di `st.secrets`).
8. Bila ingin UI kit penuh (panel melayang, tema gelap): **opsi D** — React + Vite + Leaflet, pemrosesan di
   browser (Web Worker; geotiff.js; proj4; RF lewat tabel interval ambang atau ONNX Runtime Web),
   hosting statis (Cloudflare Pages/GitHub Pages), fungsi serverless (Cloudflare Workers) untuk Copernicus &
   kiriman model. Alternatif backend Python: React + FastAPI di Cloud Run (butuh billing).

---

## 16. Keputusan terbuka

1. Bahasa antarmuka (Indonesia sekarang; kit menyarankan Inggris; atau dwibahasa).
2. Nama aplikasi, logo, kontak.
3. Repo publik atau privat (model & data acuan ikut publik bila repo publik).
4. Tetap Streamlit, atau beralih ke opsi D setelah validasi.
