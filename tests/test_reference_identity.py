"""Reproducibility identity checks for the frozen reference-mixing study."""

from pathlib import Path

import torch

from neurovit.reference_data import sha_file
from neurovit.reference_study import runtime_identity


ROOT = Path(__file__).resolve().parents[1]


def test_runtime_identity_pins_operational_and_analysis_files():
    identity = runtime_identity({"study": "test"}, {"input": "pin"}, torch.device("cpu"))
    expected = {
        "scripts/run_reference_study.py",
        "scripts/reference_parallel.py",
        "scripts/reference_diagnostics.py",
        "scripts/reference_reporting.py",
        "docs/reference_analysis_plan.md",
    }
    assert set(identity["operational_code"]) == expected
    for name in expected:
        assert identity["operational_code"][name] == sha_file(ROOT / name)
    assert "cudnn" in identity["environment"]
