"""Shared test setup: the modules in src/ import each other by bare name."""
import sys
from pathlib import Path

import matplotlib
import pytest
import torch

matplotlib.use("Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)
