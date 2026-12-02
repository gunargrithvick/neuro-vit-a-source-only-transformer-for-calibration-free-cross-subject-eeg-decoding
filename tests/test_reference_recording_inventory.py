import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from fetch_reference_recordings import fetch, inventory_tasks


@pytest.mark.parametrize(
    ("key", "name", "count"),
    [
        ("lee2019_mi", "verified_downloads.json", 108),
        ("bnci2014_001", "compact_mi/raw_manifest.json", 18),
    ],
)
def test_bundled_inventory_seeds_download_and_preparation_paths(tmp_path, key, name, count):
    bundled = ROOT / "docs/input_manifests"
    jobs = inventory_tasks(tmp_path, bundled, key)
    assert len(jobs) == count
    raw_manifest = tmp_path / name
    assert raw_manifest.read_bytes() == (bundled / raw_manifest.name).read_bytes()
    existing = b'{"files":[]}\n'
    raw_manifest.write_bytes(existing)
    assert inventory_tasks(tmp_path, bundled, key) == jobs
    assert raw_manifest.read_bytes() == existing
    for root, entry in jobs:
        assert root == raw_manifest.parent
        assert entry["checksum_algorithm"] == "sha256"
        assert "\\" not in entry["path"]
        assert entry["bytes_url"].startswith("https://")


def test_fetch_checks_already_downloaded_file(tmp_path):
    path = tmp_path / "recording.mat"
    contents = b"small synthetic recording"
    path.write_bytes(contents)
    entry = {
        "path": path.name,
        "size": len(contents),
        "checksum_algorithm": "sha256",
        "checksum": hashlib.sha256(contents).hexdigest(),
    }
    fetch((tmp_path, entry))
    path.write_bytes(b"x" * len(contents))
    with pytest.raises(ValueError, match="Source checksum mismatch"):
        fetch((tmp_path, entry))


def test_inventory_refuses_path_outside_raw_directory(tmp_path):
    inventory = tmp_path / "inventory"
    inventory.mkdir()
    row = dict(dataset="bnci2014_001", path="C:/recording.mat", bytes=1, sha256="0" * 64,
               url="https://example.org/recording.mat")
    (inventory / "raw_manifest.json").write_text(json.dumps({"files": [row]}), encoding="utf-8")
    with pytest.raises(ValueError, match="relative recording path"):
        inventory_tasks(tmp_path / "raw", inventory, "bnci2014_001")
    assert not (tmp_path / "raw").exists()
