import base64

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from docrestore import ocr


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def _page_png() -> bytes:
    page = np.full((300, 400), 235, np.uint8)
    cv2.putText(page, "Hello document", (20, 150), cv2.FONT_HERSHEY_SIMPLEX, 1.4, 20, 3)
    return cv2.imencode(".png", page)[1].tobytes()


def test_health_and_methods(client):
    assert client.get("/api/health").json()["status"] == "ok"
    ids = [m["id"] for m in client.get("/api/methods").json()]
    assert {"otsu", "sauvola", "adaptive", "background-division"} <= set(ids)


def test_restore_with_baseline(client):
    r = client.post("/api/restore", files={"file": ("p.png", _page_png(), "image/png")},
                    data={"method": "sauvola", "run_ocr": "false"})
    assert r.status_code == 200, r.text
    body = r.json()
    img = cv2.imdecode(np.frombuffer(base64.b64decode(body["restored"]), np.uint8), cv2.IMREAD_GRAYSCALE)
    assert img.shape == (300, 400) and body["ocr"] is None


def test_restore_with_neural_model_if_present(client):
    neural = [m["id"] for m in client.get("/api/methods").json() if m["kind"] == "neural"]
    if not neural:
        pytest.skip("no ONNX models in models/")
    r = client.post("/api/restore", files={"file": ("p.png", _page_png(), "image/png")},
                    data={"method": neural[0], "run_ocr": "false"})
    assert r.status_code == 200, r.text


def test_rejects_bad_input(client):
    r = client.post("/api/restore", files={"file": ("x.png", b"not an image", "image/png")}, data={"method": "otsu"})
    assert r.status_code == 415
    r = client.post("/api/restore", files={"file": ("p.png", _page_png(), "image/png")}, data={"method": "nope"})
    assert r.status_code == 404


def test_sample_path_traversal_blocked(client):
    for url in ("/api/samples/..%2F..%2Fpyproject.toml", "/api/samples/%2E%2E%2Fsettings.py", "/api/unknown"):
        r = client.get(url)
        assert r.status_code == 404, url
        assert b"[project]" not in r.content


@pytest.mark.skipif(not ocr.available(), reason="Tesseract not installed")
def test_pdf_roundtrip(client):
    import pymupdf as fitz

    doc = fitz.open()
    page = doc.new_page(width=400, height=300)
    page.insert_text((40, 150), "Searchable test page", fontsize=22)
    r = client.post("/api/restore-pdf", files={"file": ("d.pdf", doc.tobytes(), "application/pdf")},
                    data={"method": "background-division"})
    assert r.status_code == 200 and r.content[:4] == b"%PDF"
    with fitz.open(stream=r.content, filetype="pdf") as out:
        assert "Searchable" in out[0].get_text()
