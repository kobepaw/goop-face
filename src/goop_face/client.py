"""API client for the goop-face inference backend."""

from __future__ import annotations

import asyncio
import base64
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import httpx

ProtectionMode = Literal["stealth", "balanced", "maximum"]


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class GoopFaceError(Exception):
    """Base exception for goop-face client errors."""


class AuthenticationError(GoopFaceError):
    """Raised on HTTP 401 — invalid or missing API key."""


class ImageTooLargeError(GoopFaceError):
    """Raised on HTTP 413 — image exceeds size limit."""


class InvalidModeError(GoopFaceError):
    """Raised on HTTP 422 — invalid protection mode."""


class RateLimitError(GoopFaceError):
    """Raised on HTTP 429 — too many requests."""


class ServiceUnavailableError(GoopFaceError):
    """Raised on HTTP 503 after retries are exhausted."""


_STATUS_EXCEPTIONS: dict[int, type[GoopFaceError]] = {
    401: AuthenticationError,
    413: ImageTooLargeError,
    422: InvalidModeError,
    429: RateLimitError,
}


def _raise_for_status(response: httpx.Response) -> None:
    """Map HTTP error status codes to user-friendly exceptions."""
    if response.is_success:
        return
    code = response.status_code
    exc_cls = _STATUS_EXCEPTIONS.get(code)
    if exc_cls is not None:
        raise exc_cls(f"HTTP {code}: {response.text}")
    if code == 503:
        raise ServiceUnavailableError(f"HTTP 503: {response.text}")
    if response.is_client_error or response.is_server_error:
        raise GoopFaceError(f"HTTP {code}: {response.text}")


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProtectionResult:
    """Result from a face protection request."""

    image_bytes: bytes
    evasion_score: float
    models_evaded: int
    models_total: int
    ssim: float
    lpips: float


# ---------------------------------------------------------------------------
# Sync client
# ---------------------------------------------------------------------------


class GoopFaceClient:
    """Client for the goop-face MCP/REST backend.

    Args:
        base_url: Backend server URL.
        api_key: Authentication key.
        timeout: Request timeout in seconds.
        max_retries: Number of retries on 503 (exponential backoff).
    """

    def __init__(
        self,
        base_url: str = "http://localhost:8900",
        api_key: str | None = None,
        timeout: float = 60.0,
        max_retries: int = 3,
    ):
        self.base_url = base_url.rstrip("/")
        self.max_retries = max_retries
        headers: dict[str, str] = {}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self._client = httpx.Client(base_url=self.base_url, headers=headers, timeout=timeout)

    def _request(self, method: str, url: str, **kwargs) -> httpx.Response:
        """Execute an HTTP request with retry logic on 503."""
        last_response: httpx.Response | None = None
        for attempt in range(self.max_retries + 1):
            response = self._client.request(method, url, **kwargs)
            if response.status_code != 503 or attempt == self.max_retries:
                _raise_for_status(response)
                return response
            last_response = response
            time.sleep(1 * (2**attempt))  # 1s, 2s, 4s
        # Should not reach here, but satisfy type checker
        assert last_response is not None
        _raise_for_status(last_response)
        return last_response  # pragma: no cover

    def protect(
        self,
        image_path: str | Path,
        mode: ProtectionMode = "balanced",
        progress: Callable[[str], None] | None = None,
    ) -> ProtectionResult:
        """Protect a facial image from recognition systems.

        Args:
            image_path: Path to the input image.
            mode: Protection strength — stealth, balanced, or maximum.
            progress: Optional callback receiving status strings.

        Returns:
            ProtectionResult with the protected image and metrics.
        """
        if progress:
            progress("uploading")

        image_path = Path(image_path)
        image_b64 = base64.b64encode(image_path.read_bytes()).decode()

        if progress:
            progress("processing")

        response = self._request(
            "POST",
            "/v1/protect",
            json={"image": image_b64, "mode": mode},
        )
        data = response.json()

        if progress:
            progress("complete")

        return ProtectionResult(
            image_bytes=base64.b64decode(data["image"]),
            evasion_score=data["evasion_score"],
            models_evaded=data["models_evaded"],
            models_total=data["models_total"],
            ssim=data["ssim"],
            lpips=data["lpips"],
        )

    def analyze(self, image_path: str | Path) -> dict:
        """Analyze an image's vulnerability to facial recognition.

        Args:
            image_path: Path to the image to analyze.

        Returns:
            Per-model vulnerability report.
        """
        image_path = Path(image_path)
        image_b64 = base64.b64encode(image_path.read_bytes()).decode()

        response = self._request(
            "POST",
            "/v1/analyze",
            json={"image": image_b64},
        )
        result: dict = response.json()
        return result

    def health(self) -> dict:
        """Check backend health status."""
        response = self._request("GET", "/health")
        result: dict = response.json()
        return result

    def close(self):
        self._client.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


# ---------------------------------------------------------------------------
# Async client
# ---------------------------------------------------------------------------


class AsyncGoopFaceClient:
    """Async client for the goop-face MCP/REST backend.

    Same interface as GoopFaceClient but using ``httpx.AsyncClient``.

    Args:
        base_url: Backend server URL.
        api_key: Authentication key.
        timeout: Request timeout in seconds.
        max_retries: Number of retries on 503 (exponential backoff).
    """

    def __init__(
        self,
        base_url: str = "http://localhost:8900",
        api_key: str | None = None,
        timeout: float = 60.0,
        max_retries: int = 3,
    ):
        self.base_url = base_url.rstrip("/")
        self.max_retries = max_retries
        headers: dict[str, str] = {}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self._client = httpx.AsyncClient(base_url=self.base_url, headers=headers, timeout=timeout)

    async def _request(self, method: str, url: str, **kwargs) -> httpx.Response:
        """Execute an HTTP request with retry logic on 503."""
        last_response: httpx.Response | None = None
        for attempt in range(self.max_retries + 1):
            response = await self._client.request(method, url, **kwargs)
            if response.status_code != 503 or attempt == self.max_retries:
                _raise_for_status(response)
                return response
            last_response = response
            await asyncio.sleep(1 * (2**attempt))  # 1s, 2s, 4s
        assert last_response is not None
        _raise_for_status(last_response)
        return last_response  # pragma: no cover

    async def protect(
        self,
        image_path: str | Path,
        mode: ProtectionMode = "balanced",
        progress: Callable[[str], None] | None = None,
    ) -> ProtectionResult:
        """Protect a facial image from recognition systems.

        Args:
            image_path: Path to the input image.
            mode: Protection strength — stealth, balanced, or maximum.
            progress: Optional callback receiving status strings.

        Returns:
            ProtectionResult with the protected image and metrics.
        """
        if progress:
            progress("uploading")

        image_path = Path(image_path)
        image_b64 = base64.b64encode(image_path.read_bytes()).decode()

        if progress:
            progress("processing")

        response = await self._request(
            "POST",
            "/v1/protect",
            json={"image": image_b64, "mode": mode},
        )
        data = response.json()

        if progress:
            progress("complete")

        return ProtectionResult(
            image_bytes=base64.b64decode(data["image"]),
            evasion_score=data["evasion_score"],
            models_evaded=data["models_evaded"],
            models_total=data["models_total"],
            ssim=data["ssim"],
            lpips=data["lpips"],
        )

    async def analyze(self, image_path: str | Path) -> dict:
        """Analyze an image's vulnerability to facial recognition.

        Args:
            image_path: Path to the image to analyze.

        Returns:
            Per-model vulnerability report.
        """
        image_path = Path(image_path)
        image_b64 = base64.b64encode(image_path.read_bytes()).decode()

        response = await self._request(
            "POST",
            "/v1/analyze",
            json={"image": image_b64},
        )
        result: dict = response.json()
        return result

    async def health(self) -> dict:
        """Check backend health status."""
        response = await self._request("GET", "/health")
        result: dict = response.json()
        return result

    async def close(self):
        await self._client.aclose()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        await self.close()
