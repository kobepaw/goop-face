"""Shared fixtures and markers for goop-face tests."""

from __future__ import annotations

import os
from pathlib import Path

import httpx
import numpy as np
import pytest
from PIL import Image

# ---------------------------------------------------------------------------
# Marker registration (integration marker already in pyproject.toml, but
# this ensures it's always available even if pyproject.toml is stripped).
# ---------------------------------------------------------------------------

BACKEND_URL = os.environ.get("GOOP_FACE_URL", "http://localhost:8900")

FIXTURES_DIR = Path(__file__).parent / "fixtures" / "faces"


def pytest_configure(config):
    config.addinivalue_line("markers", "integration: requires live backend")


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def fixtures_dir() -> Path:
    """Return the path to the face fixture directory."""
    return FIXTURES_DIR


@pytest.fixture(scope="session")
def face_array() -> np.ndarray:
    """Load face_00.npy as a numpy array (512x512x3, uint8)."""
    return np.load(FIXTURES_DIR / "face_00.npy")


@pytest.fixture
def test_image_path(tmp_path, face_array) -> Path:
    """Create a temporary PNG image from the face_00 fixture."""
    img_path = tmp_path / "test_face.png"
    Image.fromarray(face_array).save(img_path, format="PNG")
    return img_path


@pytest.fixture(scope="module")
def backend_available():
    """Skip all tests in the module if the backend is not reachable.

    Usage: include this fixture in any integration test function/class.
    """
    try:
        resp = httpx.get(f"{BACKEND_URL}/health", timeout=5.0)
        if resp.status_code != 200:
            pytest.skip(f"Backend at {BACKEND_URL} returned {resp.status_code}")
    except (httpx.ConnectError, httpx.TimeoutException, OSError):
        pytest.skip(f"Backend at {BACKEND_URL} is not reachable")
