import json
import os
from pathlib import Path

import piexif
import pytest
from PIL import Image

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="session")
def qapp():
    from PySide6.QtCore import QThreadPool
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    yield app
    QThreadPool.globalInstance().waitForDone(2000)


@pytest.fixture
def tmp_photo_dir(tmp_path: Path) -> Path:
    """Three photos exercising the three metadata sources the indexer
    supports: EXIF-only, Takeout-JSON-only, and neither (mtime fallback)."""
    root = tmp_path / "photos"
    root.mkdir()

    img1 = Image.new("RGB", (800, 600), color=(200, 50, 50))
    exif_dict = {
        "0th": {},
        "Exif": {36867: b"2018:05:20 14:30:00"},
        "GPS": {1: b"N", 2: ((48, 1), (51, 1), (29, 1)), 3: b"E", 4: ((2, 1), (21, 1), (3, 1))},
    }
    img1.save(root / "IMG_0001.jpg", exif=piexif.dump(exif_dict))

    img2 = Image.new("RGB", (640, 480), color=(50, 200, 50))
    img2.save(root / "IMG_0002.jpg")
    (root / "IMG_0002.jpg.json").write_text(json.dumps({
        "title": "IMG_0002.jpg",
        "photoTakenTime": {"timestamp": "1500000000"},
        "geoData": {"latitude": 35.6812, "longitude": 139.7671},
    }))

    img3 = Image.new("RGB", (400, 300), color=(50, 50, 200))
    img3.save(root / "IMG_0003.jpg")

    return root
