"""Tests for the goop-face MCP server tools."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from PIL import Image

from goop_face.mcp import server as server_module
from goop_face.mcp.server import (
    _select_tier,
    analyze_face,
    batch_protect,
    detect_faces,
    protect_face,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_test_image(tmp_path: Path, name: str = "face.png") -> Path:
    """Create a simple test image and return its path."""
    img = Image.fromarray(np.zeros((100, 100, 3), dtype=np.uint8))
    path = tmp_path / name
    img.save(path)
    return path


def _mock_local_result():
    """Create a mock LocalProtectionResult."""
    mock = MagicMock()
    mock.protected_image = np.zeros((100, 100, 3), dtype=np.uint8)
    mock.faces_protected = 1
    mock.ssim_per_face = [0.87]
    mock.inference_ms = 42.0
    mock.model_version = "1.0.0-test"
    return mock


def _mock_server_result():
    """Create a mock ProtectionResult from GoopFaceClient."""
    mock = MagicMock()
    # Create a minimal valid PNG for image_bytes
    import io

    buf = io.BytesIO()
    Image.fromarray(np.zeros((112, 112, 3), dtype=np.uint8)).save(buf, format="PNG")
    mock.image_bytes = buf.getvalue()
    mock.evasion_score = 97.5
    mock.ssim = 0.91
    mock.models_evaded = 3
    mock.models_total = 3
    mock.lpips = 0.05
    return mock


def _inject_local_protector(mock_protector):
    """Inject a mock local protector into the server module."""
    from goop_face.mcp.config import MCPConfig

    server_module._config = MCPConfig()
    server_module._local_protector = mock_protector
    server_module._detector = None
    server_module._client = None


def _inject_server_client(mock_client, mock_detector=None):
    """Inject a mock server client into the server module."""
    from goop_face.mcp.config import MCPConfig

    server_module._config = MCPConfig(engine_url="http://test:8900")
    server_module._client = mock_client
    server_module._detector = mock_detector
    server_module._local_protector = None


# ---------------------------------------------------------------------------
# Config tests
# ---------------------------------------------------------------------------


class TestMCPConfig:
    def test_config_defaults(self):
        from goop_face.mcp.config import MCPConfig

        cfg = MCPConfig()
        assert cfg.engine_url is None
        assert cfg.api_key is None
        assert cfg.default_mode == "balanced"
        assert cfg.output_dir == Path(".")
        assert cfg.shield_url is None

    def test_config_loads_from_env(self, monkeypatch):
        from goop_face.mcp.config import MCPConfig

        monkeypatch.setenv("GOOP_FACE_ENGINE_URL", "http://gpu:8900")
        monkeypatch.setenv("GOOP_FACE_API_KEY", "secret-key")
        monkeypatch.setenv("GOOP_FACE_DEFAULT_MODE", "maximum")
        monkeypatch.setenv("GOOP_FACE_OUTPUT_DIR", "/tmp/faces")
        monkeypatch.setenv("GOOP_SHIELD_URL", "http://shield:8765")

        cfg = MCPConfig()
        assert cfg.engine_url == "http://gpu:8900"
        assert cfg.api_key == "secret-key"
        assert cfg.default_mode == "maximum"
        assert cfg.output_dir == Path("/tmp/faces")
        assert cfg.shield_url == "http://shield:8765"

    def test_config_explicit_overrides_env(self, monkeypatch):
        from goop_face.mcp.config import MCPConfig

        monkeypatch.setenv("GOOP_FACE_ENGINE_URL", "http://env:8900")
        cfg = MCPConfig(engine_url="http://explicit:8900")
        assert cfg.engine_url == "http://explicit:8900"

    def test_config_frozen(self):
        from goop_face.mcp.config import MCPConfig

        cfg = MCPConfig()
        with pytest.raises(Exception):
            cfg.engine_url = "http://nope"

    def test_config_forbids_extra(self):
        from goop_face.mcp.config import MCPConfig

        with pytest.raises(Exception):
            MCPConfig(unknown_field="bad")


# ---------------------------------------------------------------------------
# Tier selection tests
# ---------------------------------------------------------------------------


class TestTierSelection:
    def test_tier_local_available(self):
        server_module._local_protector = MagicMock()
        server_module._client = None
        assert _select_tier("local") == "local"

    def test_tier_local_unavailable(self):
        server_module._local_protector = None
        with pytest.raises(ValueError, match="Local protector not available"):
            _select_tier("local")

    def test_tier_server_available(self):
        server_module._client = MagicMock()
        assert _select_tier("server") == "server"

    def test_tier_server_no_backend(self):
        server_module._client = None
        with pytest.raises(ValueError, match="No backend configured"):
            _select_tier("server")

    def test_tier_auto_prefers_server(self):
        server_module._client = MagicMock()
        server_module._local_protector = MagicMock()
        assert _select_tier("auto") == "server"

    def test_tier_auto_falls_back_to_local(self):
        server_module._client = None
        server_module._local_protector = MagicMock()
        assert _select_tier("auto") == "local"

    def test_tier_auto_no_backends(self):
        server_module._client = None
        server_module._local_protector = None
        with pytest.raises(ValueError, match="No protection backend available"):
            _select_tier("auto")


# ---------------------------------------------------------------------------
# detect_faces tests
# ---------------------------------------------------------------------------


class TestDetectFaces:
    @pytest.mark.asyncio
    async def test_file_not_found(self):
        from goop_face.mcp.config import MCPConfig

        server_module._config = MCPConfig()
        result = json.loads(await detect_faces("/nonexistent/image.png"))
        assert "error" in result
        assert "File not found" in result["error"]

    @pytest.mark.asyncio
    async def test_no_detector(self, tmp_path):
        from goop_face.mcp.config import MCPConfig

        server_module._config = MCPConfig()
        server_module._detector = None
        img_path = _make_test_image(tmp_path)

        result = json.loads(await detect_faces(str(img_path)))
        assert "error" in result
        assert "Face detector not available" in result["error"]

    @pytest.mark.asyncio
    async def test_success(self, tmp_path):
        from goop_face.mcp.config import MCPConfig

        server_module._config = MCPConfig()
        mock_det = MagicMock()
        face = MagicMock()
        face.bbox = (10, 20, 110, 120)
        face.confidence = 0.9876
        mock_det.detect.return_value = [face]
        server_module._detector = mock_det

        img_path = _make_test_image(tmp_path)
        result = json.loads(await detect_faces(str(img_path)))

        assert result["face_count"] == 1
        assert len(result["faces"]) == 1
        assert result["faces"][0]["bbox"] == [10, 20, 110, 120]
        assert result["faces"][0]["confidence"] == 0.9876

    @pytest.mark.asyncio
    async def test_detection_error(self, tmp_path):
        from goop_face.mcp.config import MCPConfig

        server_module._config = MCPConfig()
        mock_det = MagicMock()
        mock_det.detect.side_effect = RuntimeError("corrupt image")
        server_module._detector = mock_det

        img_path = _make_test_image(tmp_path)
        result = json.loads(await detect_faces(str(img_path)))
        assert "error" in result
        assert "Face detection failed" in result["error"]


# ---------------------------------------------------------------------------
# protect_face tests
# ---------------------------------------------------------------------------


class TestProtectFace:
    @pytest.mark.asyncio
    async def test_file_not_found(self):
        from goop_face.mcp.config import MCPConfig

        server_module._config = MCPConfig()
        result = json.loads(await protect_face("/nonexistent/image.png"))
        assert "error" in result
        assert "File not found" in result["error"]

    @pytest.mark.asyncio
    async def test_invalid_mode(self, tmp_path):
        from goop_face.mcp.config import MCPConfig

        server_module._config = MCPConfig()
        img_path = _make_test_image(tmp_path)

        result = json.loads(await protect_face(str(img_path), mode="ultra"))
        assert "error" in result
        assert "Invalid mode" in result["error"]

    @pytest.mark.asyncio
    async def test_local_tier(self, tmp_path):
        mock_protector = MagicMock()
        mock_protector.protect.return_value = _mock_local_result()
        _inject_local_protector(mock_protector)

        img_path = _make_test_image(tmp_path)
        result = json.loads(await protect_face(str(img_path), tier="local"))

        assert result["tier"] == "local"
        assert result["faces_protected"] == 1
        assert result["ssim"] == 0.87
        assert result["evasion_score"] == 95.0
        assert result["model_version"] == "1.0.0-test"
        assert "output_path" in result
        assert "latency_ms" in result
        mock_protector.protect.assert_called_once()

    @pytest.mark.asyncio
    async def test_server_tier(self, tmp_path):
        mock_client = MagicMock()
        mock_client.protect.return_value = _mock_server_result()
        _inject_server_client(mock_client)

        img_path = _make_test_image(tmp_path)
        result = json.loads(await protect_face(str(img_path), tier="server"))

        assert result["tier"] == "server"
        assert result["evasion_score"] == 97.5
        assert result["ssim"] == 0.91
        assert result["faces_protected"] == 1
        assert "output_path" in result
        mock_client.protect.assert_called_once()

    @pytest.mark.asyncio
    async def test_auto_tier_prefers_server(self, tmp_path):
        mock_client = MagicMock()
        mock_client.protect.return_value = _mock_server_result()
        mock_protector = MagicMock()
        mock_protector.protect.return_value = _mock_local_result()

        from goop_face.mcp.config import MCPConfig

        server_module._config = MCPConfig(engine_url="http://test:8900")
        server_module._client = mock_client
        server_module._local_protector = mock_protector

        img_path = _make_test_image(tmp_path)
        result = json.loads(await protect_face(str(img_path), tier="auto"))

        assert result["tier"] == "server"
        mock_client.protect.assert_called_once()
        mock_protector.protect.assert_not_called()

    @pytest.mark.asyncio
    async def test_auto_tier_falls_back_to_local(self, tmp_path):
        mock_protector = MagicMock()
        mock_protector.protect.return_value = _mock_local_result()
        _inject_local_protector(mock_protector)

        img_path = _make_test_image(tmp_path)
        result = json.loads(await protect_face(str(img_path), tier="auto"))

        assert result["tier"] == "local"

    @pytest.mark.asyncio
    async def test_custom_output_path(self, tmp_path):
        mock_protector = MagicMock()
        mock_protector.protect.return_value = _mock_local_result()
        _inject_local_protector(mock_protector)

        img_path = _make_test_image(tmp_path)
        out = tmp_path / "custom_output.png"
        result = json.loads(
            await protect_face(str(img_path), tier="local", output_path=str(out))
        )

        assert result["output_path"] == str(out)

    @pytest.mark.asyncio
    async def test_server_tier_backend_error(self, tmp_path):
        mock_client = MagicMock()
        mock_client.protect.side_effect = ConnectionError("refused")
        _inject_server_client(mock_client)

        img_path = _make_test_image(tmp_path)
        result = json.loads(await protect_face(str(img_path), tier="server"))

        assert "error" in result
        assert "Backend error" in result["error"]

    @pytest.mark.asyncio
    async def test_local_tier_protection_error(self, tmp_path):
        mock_protector = MagicMock()
        mock_protector.protect.side_effect = RuntimeError("ONNX inference failed")
        _inject_local_protector(mock_protector)

        img_path = _make_test_image(tmp_path)
        result = json.loads(await protect_face(str(img_path), tier="local"))

        assert "error" in result
        assert "Local protection failed" in result["error"]


# ---------------------------------------------------------------------------
# analyze_face tests
# ---------------------------------------------------------------------------


class TestAnalyzeFace:
    @pytest.mark.asyncio
    async def test_no_backend(self, tmp_path):
        from goop_face.mcp.config import MCPConfig

        server_module._config = MCPConfig()
        img_path = _make_test_image(tmp_path)

        result = json.loads(await analyze_face(str(img_path)))
        assert "error" in result
        assert "No backend configured" in result["error"]

    @pytest.mark.asyncio
    async def test_file_not_found(self):
        from goop_face.mcp.config import MCPConfig

        server_module._config = MCPConfig()
        result = json.loads(await analyze_face("/nonexistent/image.png"))
        assert "error" in result
        assert "File not found" in result["error"]

    @pytest.mark.asyncio
    async def test_success(self, tmp_path):
        mock_client = MagicMock()
        mock_client.analyze.return_value = {
            "vulnerability_score": 85.0,
            "models": [
                {"name": "ArcFace", "match_score": 0.92},
                {"name": "FaceNet", "match_score": 0.88},
            ],
        }
        _inject_server_client(mock_client)

        img_path = _make_test_image(tmp_path)
        result = json.loads(await analyze_face(str(img_path)))

        assert result["vulnerability_score"] == 85.0
        assert len(result["models"]) == 2
        mock_client.analyze.assert_called_once()

    @pytest.mark.asyncio
    async def test_analysis_error(self, tmp_path):
        mock_client = MagicMock()
        mock_client.analyze.side_effect = RuntimeError("model error")
        _inject_server_client(mock_client)

        img_path = _make_test_image(tmp_path)
        result = json.loads(await analyze_face(str(img_path)))
        assert "error" in result
        assert "Analysis failed" in result["error"]


# ---------------------------------------------------------------------------
# batch_protect tests
# ---------------------------------------------------------------------------


class TestBatchProtect:
    @pytest.mark.asyncio
    async def test_batch_success(self, tmp_path):
        mock_protector = MagicMock()
        mock_protector.protect.return_value = _mock_local_result()
        _inject_local_protector(mock_protector)

        paths = [str(_make_test_image(tmp_path, f"face_{i}.png")) for i in range(3)]
        result = json.loads(await batch_protect(paths, tier="local"))

        assert result["summary"]["total"] == 3
        assert result["summary"]["succeeded"] == 3
        assert result["summary"]["failed"] == 0
        assert result["summary"]["avg_evasion"] == 95.0
        assert result["summary"]["avg_ssim"] == 0.87
        assert len(result["results"]) == 3

    @pytest.mark.asyncio
    async def test_batch_mixed_results(self, tmp_path):
        mock_protector = MagicMock()
        mock_protector.protect.return_value = _mock_local_result()
        _inject_local_protector(mock_protector)

        good_path = str(_make_test_image(tmp_path, "good.png"))
        bad_path = "/nonexistent/image.png"
        result = json.loads(await batch_protect([good_path, bad_path], tier="local"))

        assert result["summary"]["total"] == 2
        assert result["summary"]["succeeded"] == 1
        assert result["summary"]["failed"] == 1
