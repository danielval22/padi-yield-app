"""Uji end-to-end di browser sungguhan: server Streamlit + Chromium (Playwright).

Bukan bagian dari pytest biasa. Jalankan manual:
    streamlit run app.py --server.headless true --server.port 8599 &
    python tests/e2e_browser.py http://localhost:8599 <folder_output> [chromium_path]
"""
import json
import re
import sys
from pathlib import Path

import rasterio
from playwright.sync_api import expect, sync_playwright

URL = sys.argv[1]
OUT = Path(sys.argv[2])
CHROME = sys.argv[3] if len(sys.argv) > 3 else None
DEMO = Path(__file__).resolve().parent.parent / "data" / "demo"
OUT.mkdir(parents=True, exist_ok=True)

report = {"console_errors": [], "failed_requests": [], "checks": {}}


def check(name, ok, detail=""):
    report["checks"][name] = {"ok": bool(ok), "detail": str(detail)[:300]}
    print(("OK   " if ok else "GAGAL"), name, str(detail)[:200])


with sync_playwright() as p:
    browser = p.chromium.launch(executable_path=CHROME) if CHROME else p.chromium.launch()
    page = browser.new_page(viewport={"width": 1500, "height": 1000}, accept_downloads=True)
    page.on("console", lambda m: m.type == "error" and report["console_errors"].append(m.text))
    page.on("requestfailed", lambda r: report["failed_requests"].append(r.url[:120]))
    page.goto(URL, wait_until="networkidle")
    sidebar = page.locator('[data-testid="stSidebar"]')
    expect(sidebar.locator(".step", has_text="Batas sawah")).to_be_visible(timeout=60_000)
    check("halaman terbuka", True)

    # 1. batas sawah: Shapefile .zip lewat uploader asli
    uploaders = sidebar.locator('[data-testid="stFileUploader"] input[type="file"]')
    uploaders.nth(0).set_input_files(str(DEMO / "sawah_demo_shp.zip"))
    expect(sidebar.get_by_text("16 poligon terbaca")).to_be_visible(timeout=60_000)
    check("unggah shapefile .zip", True, "16 poligon")

    # model yang direkomendasikan otomatis terpilih
    model_box = sidebar.get_by_role("combobox", name="Model RF")
    expect(model_box).to_have_value(re.compile("Bantul"), timeout=30_000)
    check("rekomendasi model", True, model_box.input_value())

    # 2. citra multiband
    sidebar.locator('[data-testid="stFileUploader"] input[type="file"]').nth(1).set_input_files(
        str(DEMO / "s2_l2a_dn_b4_b8.tif"))
    run_btn = sidebar.get_by_role("button", name="Jalankan prediksi")
    expect(run_btn).to_be_enabled(timeout=60_000)
    check("unggah GeoTIFF", True)

    # 3. jalankan
    run_btn.click()
    main = page.locator('[data-testid="stMain"]')
    expect(main.get_by_text("Hasil prediksi")).to_be_visible(timeout=120_000)
    metrics = {m.locator('[data-testid="stMetricLabel"]').inner_text().strip():
               m.locator('[data-testid="stMetricValue"]').inner_text().strip()
               for m in main.locator('[data-testid="stMetric"]').all()}
    check("hasil prediksi tampil", "Produktivitas" in metrics, metrics)
    report["metrics"] = metrics

    n_exc = page.locator('[data-testid="stException"]').count()
    n_err = page.locator('[data-testid="stAlertContentError"]').count()
    check("tidak ada exception/galat di halaman", n_exc == 0 and n_err == 0, f"exception={n_exc}, error={n_err}")

    # 4. peta Leaflet di iframe streamlit-folium berisi overlay hasil
    frame = page.frame_locator('iframe[title="streamlit_folium.st_folium"]').first
    expect(frame.locator(".leaflet-container")).to_be_visible(timeout=60_000)
    overlays = frame.locator("img.leaflet-image-layer").count()
    polys = frame.locator("path.leaflet-interactive").count()
    check("peta Leaflet + overlay", overlays >= 1 and polys >= 16, f"overlay={overlays}, poligon/marker={polys}")

    def tile_urls():
        fr = next(f for f in page.frames if "streamlit_folium" in f.url)
        return fr.evaluate("Object.values(window.map._layers).filter(l => l instanceof L.TileLayer).map(l => l._url.slice(0, 80))")

    tiles = tile_urls()
    check("hanya satu basemap dimuat", len(tiles) == 1 and "World_Imagery" in tiles[0], tiles)
    main.get_by_role("radio", name="OpenStreetMap", exact=True).click()
    page.wait_for_timeout(4000)
    tiles = tile_urls()
    check("ganti basemap ke OSM", len(tiles) == 1 and "openstreetmap" in tiles[0], tiles)
    main.get_by_role("radio", name="NDVI", exact=True).click()
    expect(main.locator(".legend", has_text="NDVI")).to_be_visible(timeout=30_000)
    check("ganti lapisan ke NDVI", True)
    main.get_by_role("radio", name="Citra satelit", exact=True).click()
    page.wait_for_timeout(2000)

    # 5. font UI kit termuat
    font_ok = page.evaluate("document.fonts.ready.then(() => document.fonts.check('16px \"Plus Jakarta Sans\"'))")
    check("font Plus Jakarta Sans", font_ok)

    page.screenshot(path=str(OUT / "e2e_hasil.png"), full_page=True)

    # 6. unduh GeoTIFF produktivitas dan validasi isinya
    with page.expect_download(timeout=60_000) as dl:
        main.get_by_role("button", name="Produktivitas .tif").click()
    path = OUT / "produktivitas.tif"
    dl.value.save_as(path)
    with rasterio.open(path) as ds:
        check("unduhan GeoTIFF valid", ds.crs.to_epsg() == 32749 and ds.count == 1, f"{ds.width}×{ds.height}, {ds.crs}")

    with page.expect_download(timeout=60_000) as dl:
        main.get_by_role("button", name="Rekap .csv").click()
    csv = OUT / "rekap.csv"
    dl.value.save_as(csv)
    check("unduhan CSV", csv.read_text().count("\n") == 17)

    # 7. dialog Submit model: isi form dan unduh metadata
    page.get_by_role("button", name="Submit model").click()
    dlg = page.get_by_role("dialog")
    expect(dlg).to_be_visible(timeout=30_000)
    dlg.get_by_label("Nama model").fill("Uji E2E")
    dlg.get_by_label("Wilayah").fill("Bantul, DIY")
    dlg.get_by_label("Versi scikit-learn saat melatih").fill("1.9.1")
    dlg.get_by_role("button", name="Buat metadata").click()
    with page.expect_download(timeout=60_000) as dl:
        dlg.get_by_role("button", name="Unduh metadata.json").click()
    meta = json.loads(Path(dl.value.path()).read_text())
    check("dialog Submit model", meta["name"] == "Uji E2E" and meta["features"] == ["ndvi"])
    page.keyboard.press("Escape")

    browser.close()

report["console_errors"] = report["console_errors"][:20]
report["failed_requests"] = sorted(set(report["failed_requests"]))[:20]
(OUT / "e2e_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
failed = [k for k, v in report["checks"].items() if not v["ok"]]
print("\nconsole errors:", len(report["console_errors"]), "| request gagal:", len(report["failed_requests"]))
print("SEMUA LOLOS" if not failed else f"GAGAL: {failed}")
sys.exit(1 if failed else 0)
