"""Integration tests against a live goop-face-engine backend.

These tests require a running backend at GOOP_FACE_URL (default: http://localhost:8900).
Run with: pytest -m integration

Skip automatically if backend is unreachable.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from goop_face.client import GoopFaceClient, ProtectionResult

BACKEND_URL = os.environ.get("GOOP_FACE_URL", "http://localhost:8900")

pytestmark = pytest.mark.integration


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def module_test_image(tmp_path_factory, backend_available) -> Path:
    """Create a module-scoped test PNG from face_00.npy.

    Also triggers backend_available check so the entire module is skipped
    if the backend is down.
    """
    fixtures_dir = Path(__file__).parent / "fixtures" / "faces"
    arr = np.load(fixtures_dir / "face_00.npy")
    tmp = tmp_path_factory.mktemp("images")
    img_path = tmp / "test_face.png"
    Image.fromarray(arr).save(img_path, format="PNG")
    return img_path


@pytest.fixture
def client() -> GoopFaceClient:
    """Create a GoopFaceClient pointed at the live backend."""
    c = GoopFaceClient(base_url=BACKEND_URL, timeout=120.0)
    yield c
    c.close()


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------


class TestHealthIntegration:
    def test_health_returns_ok(self, client, backend_available):
        result = client.health()
        assert result["status"] == "ok"

    def test_health_reports_engine_loaded(self, client, backend_available):
        result = client.health()
        # The health endpoint should report GPU/engine availability.
        # Accept either a 'gpu' or 'engine_loaded' key.
        assert "gpu" in result or "engine_loaded" in result


# ---------------------------------------------------------------------------
# Protect
# ---------------------------------------------------------------------------


class TestProtectIntegration:
    def test_protect_balanced_returns_result(self, client, module_test_image):
        result = client.protect(module_test_image, mode="balanced")

        assert isinstance(result, ProtectionResult)
        assert result.image_bytes is not None
        assert len(result.image_bytes) > 0

    def test_protect_stealth_mode(self, client, module_test_image):
        result = client.protect(module_test_image, mode="stealth")

        assert isinstance(result, ProtectionResult)
        assert result.evasion_score >= 0.0

    def test_protect_maximum_mode(self, client, module_test_image):
        result = client.protect(module_test_image, mode="maximum")

        assert isinstance(result, ProtectionResult)
        assert result.evasion_score >= 0.0

    def test_protect_evasion_score_positive(self, client, module_test_image):
        result = client.protect(module_test_image, mode="balanced")

        # Evasion score should be a percentage (0-100) or ratio (0-1).
        # Either way it should be non-negative.
        assert result.evasion_score >= 0.0

    def test_protect_ssim_within_range(self, client, module_test_image):
        result = client.protect(module_test_image, mode="balanced")

        # SSIM should be between 0 and 1 for valid images.
        assert 0.0 <= result.ssim <= 1.0

    def test_protect_returns_valid_image(self, client, module_test_image):
        result = client.protect(module_test_image, mode="balanced")

        # Verify the output bytes decode to a valid image.
        img = Image.open(io.BytesIO(result.image_bytes))
        assert img.size[0] > 0
        assert img.size[1] > 0
        # Should be RGB (3 channels).
        assert img.mode in ("RGB", "RGBA")


# ---------------------------------------------------------------------------
# Analyze
# ---------------------------------------------------------------------------


class TestAnalyzeIntegration:
    def test_analyze_returns_vulnerability_report(self, client, module_test_image):
        report = client.analyze(module_test_image)

        assert isinstance(report, dict)
        # The report should contain some meaningful keys.
        # Accept flexible structure since the backend may evolve.
        assert len(report) > 0

    def test_analyze_reports_models(self, client, module_test_image):
        report = client.analyze(module_test_image)

        # Expect the report to mention models or contain per-model data.
        # Check for common keys the engine might return.
        has_models = (
            "models" in report
            or "per_model" in report
            or "vulnerabilities" in report
            or any("model" in str(k).lower() for k in report)
        )
        assert has_models, f"Report does not mention models: {list(report.keys())}"


# ---------------------------------------------------------------------------
# CLI (subprocess)
# ---------------------------------------------------------------------------


class TestCLIIntegration:
    def test_cli_protect_produces_output_file(self, module_test_image, tmp_path):
        output_path = tmp_path / "protected.png"
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "goop_face.cli",
                "protect",
                str(module_test_image),
                "--mode",
                "balanced",
                "--url",
                BACKEND_URL,
                "-o",
                str(output_path),
            ],
            capture_output=True,
            text=True,
            timeout=180,
        )

        assert result.returncode == 0, f"CLI protect failed: {result.stderr}"
        assert output_path.exists(), "Output file was not created"
        assert output_path.stat().st_size > 0, "Output file is empty"

    def test_cli_analyze_prints_json(self, module_test_image):
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "goop_face.cli",
                "analyze",
                str(module_test_image),
                "--url",
                BACKEND_URL,
            ],
            capture_output=True,
            text=True,
            timeout=180,
        )

        assert result.returncode == 0, f"CLI analyze failed: {result.stderr}"
        # Output should be valid JSON.
        report = json.loads(result.stdout)
        assert isinstance(report, dict)

    def test_cli_detect_finds_faces(self, module_test_image):
        """Test the detect subcommand. This runs locally (no backend needed).

        Note: The synthetic test fixtures may or may not have InsightFace-
        detectable faces. We verify the CLI runs without error and produces
        output in the expected format.
        """
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "goop_face.cli",
                "detect",
                str(module_test_image),
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )

        assert result.returncode == 0, f"CLI detect failed: {result.stderr}"
        # Output should start with "Detected N face(s)"
        assert "Detected" in result.stdout
        assert "face(s)" in result.stdout
