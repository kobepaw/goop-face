"""Tests for GoopFaceClient and AsyncGoopFaceClient with mocked HTTP."""

from __future__ import annotations

import base64
import json
from unittest.mock import patch

import httpx
import pytest

from goop_face.client import (
    AsyncGoopFaceClient,
    AuthenticationError,
    GoopFaceClient,
    GoopFaceError,
    ImageTooLargeError,
    InvalidModeError,
    ProtectionResult,
    RateLimitError,
    ServiceUnavailableError,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

FAKE_IMAGE_B64 = base64.b64encode(b"fake-png-bytes").decode()

PROTECT_RESPONSE = {
    "image": FAKE_IMAGE_B64,
    "evasion_score": 92.5,
    "models_evaded": 3,
    "models_total": 3,
    "ssim": 0.97,
    "lpips": 0.03,
}

HEALTH_RESPONSE = {"status": "ok", "gpu": True}


def _json_response(data: dict, status: int = 200) -> httpx.Response:
    """Build a fake httpx.Response with JSON body."""
    return httpx.Response(
        status_code=status,
        json=data,
        request=httpx.Request("POST", "http://test/v1/protect"),
    )


def _error_response(status: int, text: str = "error") -> httpx.Response:
    return httpx.Response(
        status_code=status,
        text=text,
        request=httpx.Request("POST", "http://test/v1/protect"),
    )


class _CountingTransport(httpx.BaseTransport):
    """Transport that returns configurable sequences of responses."""

    def __init__(self, responses: list[httpx.Response]):
        self._responses = list(responses)
        self.call_count = 0
        self.requests: list[httpx.Request] = []

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        idx = min(self.call_count, len(self._responses) - 1)
        self.call_count += 1
        self.requests.append(request)
        return self._responses[idx]


class _AsyncCountingTransport(httpx.AsyncBaseTransport):
    """Async transport that returns configurable sequences of responses."""

    def __init__(self, responses: list[httpx.Response]):
        self._responses = list(responses)
        self.call_count = 0
        self.requests: list[httpx.Request] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        idx = min(self.call_count, len(self._responses) - 1)
        self.call_count += 1
        self.requests.append(request)
        return self._responses[idx]


@pytest.fixture
def tmp_image(tmp_path):
    """Create a tiny test image file."""
    img = tmp_path / "face.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 100)
    return img


# ---------------------------------------------------------------------------
# TestGoopFaceClient (sync)
# ---------------------------------------------------------------------------


class TestGoopFaceClient:
    def test_protect_returns_result(self, tmp_image):
        transport = _CountingTransport([_json_response(PROTECT_RESPONSE)])
        client = GoopFaceClient(base_url="http://test")
        client._client = httpx.Client(transport=transport, base_url="http://test")

        result = client.protect(tmp_image)

        assert isinstance(result, ProtectionResult)
        assert result.evasion_score == 92.5
        assert result.models_evaded == 3
        assert result.models_total == 3
        assert result.ssim == 0.97
        assert result.lpips == 0.03
        assert result.image_bytes == base64.b64decode(FAKE_IMAGE_B64)
        client.close()

    def test_protect_raises_on_401(self, tmp_image):
        transport = _CountingTransport([_error_response(401, "unauthorized")])
        client = GoopFaceClient(base_url="http://test")
        client._client = httpx.Client(transport=transport, base_url="http://test")

        with pytest.raises(AuthenticationError, match="401"):
            client.protect(tmp_image)
        client.close()

    def test_protect_raises_on_429(self, tmp_image):
        transport = _CountingTransport([_error_response(429, "rate limited")])
        client = GoopFaceClient(base_url="http://test")
        client._client = httpx.Client(transport=transport, base_url="http://test")

        with pytest.raises(RateLimitError, match="429"):
            client.protect(tmp_image)
        client.close()

    @patch("goop_face.client.time.sleep")
    def test_protect_retries_on_503(self, mock_sleep, tmp_image):
        """First call returns 503, second succeeds."""
        transport = _CountingTransport(
            [
                _error_response(503, "busy"),
                _json_response(PROTECT_RESPONSE),
            ]
        )
        client = GoopFaceClient(base_url="http://test", max_retries=3)
        client._client = httpx.Client(transport=transport, base_url="http://test")

        result = client.protect(tmp_image)

        assert result.evasion_score == 92.5
        assert transport.call_count == 2
        mock_sleep.assert_called_once_with(1)  # first backoff: 1s
        client.close()

    @patch("goop_face.client.time.sleep")
    def test_protect_max_retries_exhausted(self, mock_sleep, tmp_image):
        """All retries return 503 => ServiceUnavailableError."""
        transport = _CountingTransport([_error_response(503, "busy")] * 4)
        client = GoopFaceClient(base_url="http://test", max_retries=3)
        client._client = httpx.Client(transport=transport, base_url="http://test")

        with pytest.raises(ServiceUnavailableError, match="503"):
            client.protect(tmp_image)

        assert transport.call_count == 4  # 1 initial + 3 retries
        assert mock_sleep.call_count == 3
        client.close()

    def test_context_manager_closes_client(self):
        transport = _CountingTransport([_json_response(HEALTH_RESPONSE)])
        with GoopFaceClient(base_url="http://test") as client:
            client._client = httpx.Client(transport=transport, base_url="http://test")
            result = client.health()
            assert result["status"] == "ok"
        # After exiting context manager, client should be closed
        # (no assertion needed; just ensure no exception)

    def test_progress_callback_called(self, tmp_image):
        transport = _CountingTransport([_json_response(PROTECT_RESPONSE)])
        client = GoopFaceClient(base_url="http://test")
        client._client = httpx.Client(transport=transport, base_url="http://test")

        statuses: list[str] = []
        result = client.protect(tmp_image, progress=statuses.append)

        assert statuses == ["uploading", "processing", "complete"]
        assert isinstance(result, ProtectionResult)
        client.close()

    def test_protect_uploads_full_input_image(self, tmp_image):
        transport = _CountingTransport([_json_response(PROTECT_RESPONSE)])
        client = GoopFaceClient(base_url="http://test")
        client._client = httpx.Client(transport=transport, base_url="http://test")

        client.protect(tmp_image)

        request = transport.requests[0]
        payload = json.loads(request.read().decode())
        assert payload["image"] == base64.b64encode(tmp_image.read_bytes()).decode()
        client.close()

    def test_analyze_uploads_full_input_image(self, tmp_image):
        transport = _CountingTransport([_json_response({"ok": True})])
        client = GoopFaceClient(base_url="http://test")
        client._client = httpx.Client(transport=transport, base_url="http://test")

        result = client.analyze(tmp_image)

        request = transport.requests[0]
        payload = json.loads(request.read().decode())
        assert result == {"ok": True}
        assert payload["image"] == base64.b64encode(tmp_image.read_bytes()).decode()
        client.close()


# ---------------------------------------------------------------------------
# TestAsyncGoopFaceClient
# ---------------------------------------------------------------------------


class TestAsyncGoopFaceClient:
    async def test_async_protect_returns_result(self, tmp_image):
        transport = _AsyncCountingTransport([_json_response(PROTECT_RESPONSE)])
        client = AsyncGoopFaceClient(base_url="http://test")
        client._client = httpx.AsyncClient(transport=transport, base_url="http://test")

        result = await client.protect(tmp_image)

        assert isinstance(result, ProtectionResult)
        assert result.evasion_score == 92.5
        assert result.models_evaded == 3
        await client.close()

    async def test_async_context_manager(self):
        transport = _AsyncCountingTransport([_json_response(HEALTH_RESPONSE)])
        async with AsyncGoopFaceClient(base_url="http://test") as client:
            client._client = httpx.AsyncClient(transport=transport, base_url="http://test")
            result = await client.health()
            assert result["status"] == "ok"

    @patch("goop_face.client.asyncio.sleep")
    async def test_async_retries_on_503(self, mock_sleep, tmp_image):
        transport = _AsyncCountingTransport(
            [
                _error_response(503, "busy"),
                _json_response(PROTECT_RESPONSE),
            ]
        )
        client = AsyncGoopFaceClient(base_url="http://test", max_retries=3)
        client._client = httpx.AsyncClient(transport=transport, base_url="http://test")

        result = await client.protect(tmp_image)

        assert result.evasion_score == 92.5
        assert transport.call_count == 2
        await client.close()


# ---------------------------------------------------------------------------
# TestErrorMapping
# ---------------------------------------------------------------------------


class TestErrorMapping:
    def test_401_raises_authentication_error(self, tmp_image):
        transport = _CountingTransport([_error_response(401)])
        client = GoopFaceClient(base_url="http://test")
        client._client = httpx.Client(transport=transport, base_url="http://test")

        with pytest.raises(AuthenticationError):
            client.protect(tmp_image)
        client.close()

    def test_413_raises_image_too_large_error(self, tmp_image):
        transport = _CountingTransport([_error_response(413)])
        client = GoopFaceClient(base_url="http://test")
        client._client = httpx.Client(transport=transport, base_url="http://test")

        with pytest.raises(ImageTooLargeError):
            client.protect(tmp_image)
        client.close()

    def test_422_raises_invalid_mode_error(self, tmp_image):
        transport = _CountingTransport([_error_response(422)])
        client = GoopFaceClient(base_url="http://test")
        client._client = httpx.Client(transport=transport, base_url="http://test")

        with pytest.raises(InvalidModeError):
            client.protect(tmp_image)
        client.close()

    def test_500_raises_generic_goop_face_error(self, tmp_image):
        transport = _CountingTransport([_error_response(500)])
        client = GoopFaceClient(base_url="http://test")
        client._client = httpx.Client(transport=transport, base_url="http://test")

        with pytest.raises(GoopFaceError, match="500"):
            client.protect(tmp_image)
        client.close()

    def test_all_exceptions_inherit_from_goop_face_error(self):
        assert issubclass(AuthenticationError, GoopFaceError)
        assert issubclass(ImageTooLargeError, GoopFaceError)
        assert issubclass(InvalidModeError, GoopFaceError)
        assert issubclass(RateLimitError, GoopFaceError)
        assert issubclass(ServiceUnavailableError, GoopFaceError)
