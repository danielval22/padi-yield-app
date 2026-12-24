import os

# Cache blok GDAL default = 5% RAM fisik host. Di server bersama (Streamlit Community Cloud)
# nilai itu bisa melebihi jatah memori kontainer, jadi dibatasi sebelum rasterio diimpor.
os.environ.setdefault("GDAL_CACHEMAX", "128")
