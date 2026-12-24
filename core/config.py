"""Konstanta aplikasi. Semua path relatif terhadap root repo."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

MODELS_DIR = ROOT / "models"
REGISTRY_PATH = MODELS_DIR / "registry.json"

# Raster acuan untuk pemilih model (disediakan pembuat aplikasi, bukan pengguna).
# Ganti file demo ini dengan DEM dan curah hujan milik Anda, nama file boleh tetap.
REFERENCE_DIR = ROOT / "data" / "reference"
DEM_PATH = REFERENCE_DIR / "dem_diy.tif"
RAIN_PATH = REFERENCE_DIR / "rain_annual_diy.tif"
REFERENCE_IS_DEMO = (REFERENCE_DIR / "DEMO_DATA").exists()

DEMO_DIR = ROOT / "data" / "demo"

# Wilayah kajian tahap uji: DI Yogyakarta (lon_min, lat_min, lon_max, lat_max)
STUDY_BBOX = (110.00, -8.22, 110.85, -7.53)
STUDY_NAME = "DI Yogyakarta"
MAP_CENTER = (-7.82, 110.40)

# Sentinel-2 L2A
S2_QUANTIFICATION = 10000.0
S2_OFFSET_PB04 = -1000.0  # BOA_ADD_OFFSET, processing baseline >= 04.00 (sejak 25 Jan 2022)
EXPECTED_RES_M = 10.0

# Batas pemrosesan per proses (memori Streamlit Community Cloud terbatas)
MAX_PIXELS = 20_000_000  # ~800 MB puncak pada 25 juta piksel; 20 juta cukup untuk satu kabupaten DIY
CHUNK_ROWS = 512

NDVI_DEFAULT_THRESHOLD = 0.70

NODATA = -9999.0

# Pemilih model: skala jarak (nilai selisih yang dianggap "satu satuan beda")
SIMILARITY_SCALES = {
    "distance_km": 50.0,
    "elevation_m": 250.0,
    "slope_deg": 5.0,
    "aspect": 0.5,  # selisih vektor (northness, eastness)
    "rainfall_mm": 500.0,
}
DEFAULT_WEIGHTS = {
    "distance_km": 0.35,
    "elevation_m": 0.20,
    "rainfall_mm": 0.25,
    "slope_deg": 0.10,
    "aspect": 0.10,
}
WEIGHT_LABELS = {
    "distance_km": "Jarak",
    "elevation_m": "Elevasi",
    "rainfall_mm": "Curah hujan",
    "slope_deg": "Kemiringan lereng",
    "aspect": "Arah hadap lereng",
}
