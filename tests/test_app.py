"""Uji aplikasi Streamlit utuh (UI + backend dalam satu proses) dengan AppTest."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def new_app():
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    assert not at.exception, at.exception
    return at


def metric(at, label):
    return next(m.value for m in at.metric if m.label == label)


def test_starts_without_input():
    at = new_app()
    assert at.button(key="btn_run").disabled
    assert not at.error


def test_demo_flow_end_to_end():
    at = new_app()
    at.toggle(key="use_demo").set_value(True).run()
    assert not at.exception, at.exception
    # pemilih model menaruh model Bantul di urutan pertama untuk sawah demo di Bantul
    assert at.selectbox(key="model_id").value == "bantul-2024-mt1"
    assert not at.button(key="btn_run").disabled

    at.button(key="btn_run").click().run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    multi = metric(at, "Produktivitas")
    assert "t/ha" in multi
    prod_multi = metric(at, "Produksi lolos")

    # ganti ke dua file terpisah: hasil lama dianggap usang, jalankan ulang, angka harus sama
    at.radio(key="layout").set_value("Dua file terpisah").run()
    assert not at.exception, at.exception
    assert not [m for m in at.metric if m.label == "Produksi lolos"]
    at.button(key="btn_run").click().run()
    assert not at.exception, at.exception
    assert metric(at, "Produksi lolos") == prod_multi

    # ambang lebih tinggi -> produksi piksel lolos lebih kecil
    at.slider(key="ndvi_thr").set_value(0.80).run()
    at.button(key="btn_run").click().run()
    assert not at.exception, at.exception
    to_num = lambda s: float(s.split()[0].replace(".", "").replace(",", "."))
    assert to_num(metric(at, "Produksi lolos")) < to_num(prod_multi)


def test_manual_offset_and_model_switch():
    at = new_app()
    at.toggle(key="use_demo").set_value(True).run()
    at.selectbox(key="baseline").set_value("Atur manual").run()
    at.number_input(key="offset").set_value(-1000.0).run()
    at.selectbox(key="model_id").set_value("sleman-2024-mt1").run()
    at.button(key="btn_run").click().run()
    assert not at.exception, at.exception
    assert any("Sleman" in c.value for c in at.caption)


def test_dialog_buttons():
    at = new_app()
    for key in ("btn_about", "btn_guide", "btn_contact", "btn_submit"):
        at.button(key=key).click().run()
        assert not at.exception, (key, at.exception)
