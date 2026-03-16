"""MCP server exposing goop-face tools to AI agents.

Uses FastMCP over stdio transport. All tools accept file paths and return
JSON. `detect_faces` stays local; `protect_face` and `analyze_face` may
process locally or upload the full input image to a configured backend,
depending on tier and tool.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
import time
from pathlib import Path

from mcp.server.fastmcp import FastMCP
from PIL import Image, UnidentifiedImageError

# All logging to stderr — stdout reserved for MCP JSON-RPC
logging.basicConfig(
    stream=sys.stderr,
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger("goop_face.mcp")

mcp_server = FastMCP(
    "goop-face",
    instructions=(
        "Facial privacy protection tools. Face detection stays local. "
        "Local protection runs on-device; server-backed protection and "
        "analysis upload the full input image to the configured backend "
        "for processing. Supports local CPU inference or GPU backend for "
        "higher quality."
    ),
)

# ---------------------------------------------------------------------------
# Lazy-init singletons (loaded on first tool call)
# ---------------------------------------------------------------------------

_config = None
_detector = None
_client = None  # GoopFaceClient (for T2 server tier)
_local_protector = None  # LocalProtector (for T1 local tier)

MAX_BATCH_SIZE = 50


def _canonical_path(path: Path, *, must_exist: bool) -> Path:
    expanded = path.expanduser()
    try:
        return expanded.resolve(strict=must_exist)
    except FileNotFoundError:
        raise


def _is_within_root(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def _canonical_roots(roots: tuple[Path, ...]) -> tuple[Path, ...]:
    return tuple(_canonical_path(root, must_exist=False) for root in roots)


def _ensure_allowed_path(
    path: Path,
    roots: tuple[Path, ...],
    *,
    label: str,
    must_exist: bool,
) -> Path:
    canonical_path = _canonical_path(path, must_exist=must_exist)
    canonical_roots = _canonical_roots(roots)

    if not any(_is_within_root(canonical_path, root) for root in canonical_roots):
        allowed = ", ".join(str(root) for root in canonical_roots)
        raise ValueError(f"Access denied: {label} is outside approved roots ({allowed})")

    return canonical_path


def _validate_image_file(path: Path) -> None:
    try:
        with Image.open(path) as image:
            image.verify()
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Not an image file: {path}") from exc


def _validate_image_path(path_str: str) -> Path:
    """Validate and resolve an image path inside approved input roots."""
    assert _config is not None

    raw_path = Path(path_str)
    try:
        path = _ensure_allowed_path(
            raw_path,
            _config.input_roots,
            label="image_path",
            must_exist=True,
        )
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Image not found: {path_str}") from exc

    if not path.is_file():
        raise ValueError(f"Not a file: {path_str}")

    _validate_image_file(path)
    return path


def _resolve_output_path(output_path: str, input_path: Path) -> Path:
    """Resolve an output path inside approved output roots."""
    assert _config is not None

    raw_output = (
        Path(output_path)
        if output_path
        else (
            _config.output_dir / f"{input_path.stem}_protected{input_path.suffix}"
            if _config.output_dir != Path(".")
            else input_path.with_stem(f"{input_path.stem}_protected")
        )
    )

    canonical_parent = _ensure_allowed_path(
        raw_output.parent,
        _config.output_roots,
        label="output_path",
        must_exist=False,
    )
    return canonical_parent / raw_output.name


def _init():
    """Lazily initialize all components from config."""
    global _config, _detector, _client, _local_protector

    if _config is not None:
        return

    from goop_face.mcp.config import MCPConfig

    _config = MCPConfig()

    # Face detector (always local)
    try:
        from goop_face.detector import FaceDetector

        _detector = FaceDetector()
    except Exception as e:
        logger.warning("FaceDetector init failed: %s", e)

    # Remote backend client
    if _config.engine_url:
        from goop_face.client import GoopFaceClient

        _client = GoopFaceClient(
            base_url=_config.engine_url,
            api_key=_config.api_key,
        )

    # Local protector (T1)
    try:
        from goop_face.local_protect import LocalProtector

        _local_protector = LocalProtector()
    except Exception as e:
        logger.info("Local protector not available: %s", e)

    logger.info(
        "goop-face MCP initialized (engine=%s, local=%s)",
        _config.engine_url or "none",
        "yes" if _local_protector else "no",
    )


def _select_tier(requested: str) -> str:
    """Select inference tier based on request and available backends."""
    if requested == "local":
        if _local_protector is None:
            raise ValueError("Local protector not available (model not found?)")
        return "local"
    if requested == "server":
        if _client is None:
            raise ValueError("No backend configured (set GOOP_FACE_ENGINE_URL)")
        return "server"
    # auto: prefer server if available, fall back to local
    if _client is not None:
        return "server"
    if _local_protector is not None:
        return "local"
    raise ValueError(
        "No protection backend available. Set GOOP_FACE_ENGINE_URL or install local model."
    )


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


@mcp_server.tool()
async def protect_face(
    image_path: str,
    mode: str = "",
    tier: str = "auto",
    output_path: str = "",
) -> str:
    """Protect a facial image from recognition systems.

    Data flow depends on the selected tier:

    - `local`: reads the full image locally, detects faces locally, and runs
      the bundled ONNX model on aligned face crops.
    - `server`: uploads the full input image to the configured backend client.
    - `auto`: prefers `server` when a backend is configured; otherwise falls
      back to `local`.

    Args:
        image_path: Absolute path to the input image file.
        mode: Protection strength — stealth (subtle), balanced (default), or maximum (strongest).
        tier: Inference tier — auto (default), local (CPU, ~300ms), or server (GPU, ~10-28s).
        output_path: Where to save. Defaults to <input>_protected.<ext>.
    """
    _init()
    assert _config is not None
    t0 = time.monotonic()

    # Use config default_mode when caller doesn't specify
    if not mode:
        mode = _config.default_mode

    try:
        path = _validate_image_path(image_path)
    except (ValueError, FileNotFoundError) as e:
        return json.dumps({"error": str(e)})

    if mode not in ("stealth", "balanced", "maximum"):
        return json.dumps(
            {"error": f"Invalid mode: {mode}. Must be stealth, balanced, or maximum."}
        )

    try:
        selected_tier = _select_tier(tier)
    except ValueError as e:
        return json.dumps({"error": str(e)})

    try:
        out_path = _resolve_output_path(output_path, path)
    except (ValueError, FileNotFoundError) as e:
        return json.dumps({"error": str(e)})

    if selected_tier == "local":
        assert _local_protector is not None  # guaranteed by _select_tier
        try:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            result = await asyncio.to_thread(
                _local_protector.protect,
                str(path),
                output_path=str(out_path),
                mode=mode,
            )
        except Exception as e:
            return json.dumps({"error": f"Local protection failed: {e}"})
        latency_ms = (time.monotonic() - t0) * 1000
        face_count = result.faces_protected
        avg_ssim = (
            round(sum(result.ssim_per_face) / len(result.ssim_per_face), 4)
            if result.ssim_per_face
            else None
        )
        # Compute evasion score estimate from SSIM: lower SSIM means more
        # perturbation applied, which correlates with higher evasion.
        # Scale: SSIM 1.0 -> 0% evasion, SSIM 0.8 -> 100% evasion
        # This is an estimate; run with server tier for verified score.
        if avg_ssim is not None:
            evasion_estimate = round(min((1.0 - avg_ssim) / 0.2 * 100, 100.0), 1)
        else:
            evasion_estimate = None
        return json.dumps(
            {
                "output_path": str(out_path),
                "evasion_score_estimate": evasion_estimate,
                "evasion_score_note": (
                    "Estimated from SSIM; run with server tier for verified score"
                ),
                "ssim": avg_ssim,
                "mode": mode,
                "tier": "local",
                "faces_protected": face_count,
                "latency_ms": round(latency_ms, 1),
                "model_version": result.model_version,
            }
        )

    # Server tier — use GoopFaceClient.protect() which handles base64 internally
    assert _client is not None
    try:
        result = await asyncio.to_thread(_client.protect, str(path), mode=mode)
    except Exception as e:
        return json.dumps({"error": f"Backend error: {e}"})

    # Save the protected image bytes returned by the backend
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(result.image_bytes)

    latency_ms = (time.monotonic() - t0) * 1000
    return json.dumps(
        {
            "output_path": str(out_path),
            "evasion_score": result.evasion_score,
            "ssim": result.ssim,
            "mode": mode,
            "tier": "server",
            "faces_protected": 1,
            "latency_ms": round(latency_ms, 1),
        }
    )


@mcp_server.tool()
async def detect_faces(image_path: str) -> str:
    """Detect faces in an image. Runs entirely locally — no data leaves your machine.

    Args:
        image_path: Absolute path to the image file.
    """
    _init()

    try:
        path = _validate_image_path(image_path)
    except (ValueError, FileNotFoundError) as e:
        return json.dumps({"error": str(e)})

    if _detector is None:
        return json.dumps({"error": "Face detector not available"})

    try:
        faces = await asyncio.to_thread(_detector.detect, str(path))
    except Exception as e:
        return json.dumps({"error": f"Face detection failed: {e}"})

    return json.dumps(
        {
            "face_count": len(faces),
            "faces": [
                {
                    "bbox": [int(c) for c in face.bbox],
                    "confidence": round(float(face.confidence), 4),
                }
                for face in faces
            ],
        }
    )


@mcp_server.tool()
async def analyze_face(image_path: str) -> str:
    """Analyze a face image's vulnerability to facial recognition systems.

    Requires a running goop-face-engine backend (GOOP_FACE_ENGINE_URL) and
    uploads the full input image to that backend.

    Args:
        image_path: Absolute path to the face image file.
    """
    _init()

    try:
        path = _validate_image_path(image_path)
    except (ValueError, FileNotFoundError) as e:
        return json.dumps({"error": str(e)})

    if _client is None:
        return json.dumps(
            {"error": "No backend configured. Set GOOP_FACE_ENGINE_URL to use analyze."}
        )

    try:
        result = await asyncio.to_thread(_client.analyze, str(path))
        return json.dumps(result)
    except Exception as e:
        return json.dumps({"error": f"Analysis failed: {e}"})


@mcp_server.tool()
async def batch_protect(
    image_paths: list[str],
    mode: str = "",
    tier: str = "auto",
) -> str:
    """Protect multiple face images. Processes sequentially to manage resources.

    Args:
        image_paths: List of absolute image file paths.
        mode: Protection strength — stealth, balanced, or maximum.
        tier: Inference tier — auto, local, or server.
    """
    _init()
    assert _config is not None

    # Use config default_mode when caller doesn't specify
    if not mode:
        mode = _config.default_mode

    if not image_paths:
        return json.dumps({"error": "image_paths must not be empty"})

    if len(image_paths) > MAX_BATCH_SIZE:
        return json.dumps(
            {"error": f"Batch size {len(image_paths)} exceeds maximum of {MAX_BATCH_SIZE}"}
        )

    results = []
    succeeded = 0
    failed = 0

    for img_path in image_paths:
        result_json = await protect_face(image_path=img_path, mode=mode, tier=tier)
        result = json.loads(result_json)
        if "error" in result:
            failed += 1
        else:
            succeeded += 1
        results.append(result)

    successful_results = [r for r in results if "error" not in r]
    # For local tier results, use evasion_score_estimate; for server, use evasion_score
    avg_evasion = sum(
        r.get("evasion_score", r.get("evasion_score_estimate") or 0) for r in successful_results
    ) / max(len(successful_results), 1)
    avg_ssim = sum(r.get("ssim") or 0 for r in successful_results) / max(len(successful_results), 1)

    return json.dumps(
        {
            "results": results,
            "summary": {
                "total": len(image_paths),
                "succeeded": succeeded,
                "failed": failed,
                "avg_evasion": round(avg_evasion, 1),
                "avg_ssim": round(avg_ssim, 4),
            },
        }
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """Run the MCP server on stdio transport."""
    logger.info("Starting goop-face MCP server")
    mcp_server.run(transport="stdio")


if __name__ == "__main__":
    main()
