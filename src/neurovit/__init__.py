"""NeuroViT source-only EEG evaluation package."""

import hashlib
from pathlib import Path


def _source_manifest() -> str:
    files = sorted(Path(__file__).parent.glob("*.py"))
    payload = "".join(f"{p.name}:{hashlib.sha256(p.read_bytes()).hexdigest()}\n" for p in files)
    return hashlib.sha256(payload.encode()).hexdigest()


# Captured once, before importing submodules. A notebook updating its attached
# source files must not mistake cached Python classes for the new pinned files.
SOURCE_MANIFEST_AT_IMPORT = _source_manifest()

from .model import NeuroViT, NeuroViTConfig  # noqa: E402

__all__ = ["NeuroViT", "NeuroViTConfig", "SOURCE_MANIFEST_AT_IMPORT"]
