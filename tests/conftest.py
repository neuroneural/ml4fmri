"""Shared toy data: two classes (toy_data) and four (toy_data_multiclass)."""
import os
import sys
from pathlib import Path
import numpy as np
import pytest

# Ensure repo src/ is importable during tests (run pytest from repo root)
SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# Make MPS behave if present; harmless elsewhere
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

@pytest.fixture(scope="session")
def toy_data():
    """
    Deterministic, balanced binary dataset.
    We *know* where each class lives:
      - y[0:Z]   -> class 0
      - y[Z:B]   -> class 1
    """
    rng = np.random.default_rng(0)
    B, T, D = 24, 30, 10
    Z = B // 2  # zeros first, ones second

    y = np.zeros(B, dtype=np.int64)
    y[Z:] = 1

    X = rng.normal(size=(B, T, D)).astype("float32")
    # Inject signal into class 1
    X[Z:, :, :5] += 0.4
    X[Z:, 10:24, :] -= 0.2

    return X, y  # numpy arrays

@pytest.fixture(scope="session")
def toy_data_multiclass():
    """
    Deterministic balanced 4-class dataset, each class marked by its own feature.
    Used to exercise the multiclass confusion columns and plotting.
    """
    rng = np.random.default_rng(0)
    B, T, D, C = 80, 20, 6, 4

    y = np.repeat(np.arange(C), B // C).astype(np.int64)
    X = rng.normal(size=(B, T, D)).astype("float32")
    for c in range(C):
        X[y == c, :, c] += 0.6   # separable, but not perfectly

    return X, y


@pytest.fixture(scope="session")
def dims(toy_data):
    X, y = toy_data
    _, _, D = X.shape
    C = int(np.unique(y).size)
    return D, C
