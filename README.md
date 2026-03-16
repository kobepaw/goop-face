# goop-face

Facial protection tooling with local detection, on-device protection, and optional server-backed protection.

## Features

- **Local face detection** using InsightFace (buffalo_sc model)
- **Local CPU protection** via ONNX perturbation generator (~30-60ms inference, no GPU required)
- **GPU backend protection** via goop-face-engine (diffusion-based, higher quality, multi-model evasion scoring)
- **MCP server** for AI agent integration (Claude Code, Claude Desktop, etc.)
- **CLI** for direct use from the terminal
- **Batch processing** for protecting multiple images in one call
- **Sync and async Python clients** for programmatic integration

## Installation

```bash
pip install goop-face
```

For MCP server support (adds the `goop-face-mcp` entry point):

```bash
pip install "goop-face[mcp]"
```

If you install the base package only, `goop-face-mcp` exits with a short
install hint instead of a Python traceback. The MCP runtime is optional by
design.

For development:

```bash
pip install "goop-face[dev,mcp]"
```

**Note:** On first run, InsightFace will download the `buffalo_sc` detection model (~300MB). That one-time model download requires network access.

## Quick Start

### CLI

Detect faces in an image:

```bash
goop-face detect photo.jpg
```

Protect using the local ONNX generator (CPU, no backend needed):

```bash
goop-face protect photo.jpg --local
```

Protect with stealth mode (minimal visual change):

```bash
goop-face protect photo.jpg --local --mode stealth
```

Protect using a GPU backend for higher quality:

```bash
goop-face protect photo.jpg --url http://gpu-server:8900
```

Use INT8 quantized model for faster local inference:

```bash
goop-face protect photo.jpg --local --int8
```

Specify output path:

```bash
goop-face protect photo.jpg --local -o protected_output.jpg
```

Analyze facial recognition vulnerability (requires GPU backend):

```bash
goop-face analyze photo.jpg --url http://gpu-server:8900
```

Authenticate with the backend:

```bash
goop-face protect photo.jpg --url http://gpu-server:8900 --api-key your-key
```

### Python API

```python
from goop_face import LocalProtector

protector = LocalProtector()
result = protector.protect("photo.jpg", output_path="photo_protected.jpg", mode="balanced")

print(f"Faces protected: {result.faces_protected}")
print(f"SSIM per face: {result.ssim_per_face}")
print(f"Inference time: {result.inference_ms:.1f}ms")
```

Using the backend client:

```python
from goop_face import GoopFaceClient

with GoopFaceClient(base_url="http://gpu-server:8900", api_key="your-key") as client:
    result = client.protect("photo.jpg", mode="maximum")
    with open("photo_protected.jpg", "wb") as f:
        f.write(result.image_bytes)
    print(f"Evasion score: {result.evasion_score:.1f}%")
    print(f"Models evaded: {result.models_evaded}/{result.models_total}")
    print(f"SSIM: {result.ssim:.4f}")
```

Async client:

```python
from goop_face import AsyncGoopFaceClient

async with AsyncGoopFaceClient(base_url="http://gpu-server:8900") as client:
    result = await client.protect("photo.jpg", mode="balanced")
```

Face detection only:

```python
from goop_face import FaceDetector

detector = FaceDetector()
faces = detector.detect("photo.jpg")
for face in faces:
    print(f"Bounding box: {face.bbox}, confidence: {face.confidence:.3f}")
```

## MCP Server Setup

goop-face exposes tools via [MCP (Model Context Protocol)](https://modelcontextprotocol.io/) for AI agent integration. The `goop-face-mcp` entry point runs a FastMCP server over stdio transport.

The MCP server only exposes stdio transport. Keep it behind the MCP host
process rather than exposing it directly on the network.

### Claude Code

Add to your project (creates `.mcp.json` in the project root):

```json
{
  "mcpServers": {
    "goop-face": {
      "type": "stdio",
      "command": "goop-face-mcp"
    }
  }
}
```

For production backends, prefer an `https://...` URL or a loopback endpoint
that you tunnel separately. `GOOP_FACE_API_KEY` is only forwarded to the
configured backend as an `Authorization: Bearer ...` header and is not used
during local-only operation.

Or add globally to `~/.claude/settings.local.json` with backend configuration:

```json
{
  "mcpServers": {
    "goop-face": {
      "type": "stdio",
      "command": "goop-face-mcp",
      "env": {
        "GOOP_FACE_ENGINE_URL": "http://gpu-server:8900",
        "GOOP_FACE_API_KEY": "your-key"
      }
    }
  }
}
```

### Claude Desktop

Use the same configuration in Claude Desktop's MCP settings.

### Available MCP Tools

| Tool | Description | Requires Backend |
|------|-------------|:---:|
| `protect_face` | Protect a facial image from recognition systems. Accepts `image_path`, `mode` (stealth/balanced/maximum), `tier` (auto/local/server), and optional `output_path`. | No (local tier) |
| `detect_faces` | Detect faces in an image. Returns bounding boxes and confidence scores. Runs entirely locally. | No |
| `analyze_face` | Analyze a face image's vulnerability to facial recognition systems. Returns a per-model vulnerability report. | Yes |
| `batch_protect` | Protect multiple images sequentially. Accepts `image_paths` (list), `mode`, and `tier`. Returns per-image results and aggregate summary. | No (local tier) |

## Architecture

### Protection Tiers

| Tier | Where | Latency | Requirements |
|------|-------|---------|-------------|
| **Local (T1)** | CPU via ONNX Runtime | ~30-60ms inference | Bundled ONNX model |
| **Server (T2)** | GPU backend (goop-face-engine) | ~9-28s | Running backend instance |
| **Auto** | Prefers server if configured, falls back to local | Varies | Either |

### Protection Modes

| Mode | Perturbation Scale | Typical SSIM | Use Case |
|------|:------------------:|:------------:|----------|
| `stealth` | 0.5x | ~0.90 | Subtle changes, minimal visual difference |
| `balanced` | 0.8x | ~0.86 | Default -- good privacy/quality tradeoff |
| `maximum` | 1.0x | ~0.82 | Strongest protection, more visible artifacts |

### Privacy Model

- `detect_faces`: Runs locally in this process. The detector itself does not make network requests after its model is installed.
- **Local tier**: The full image is read locally, faces are detected locally, and the bundled ONNX generator runs on aligned face crops. No inference-time network calls are made.
- **Server tier**: The current Python client and MCP server upload the full input image to `goop-face-engine` over HTTP. The backend returns the protected or analyzed result.
- **Auto tier**: Chooses `server` when `GOOP_FACE_ENGINE_URL` is configured; otherwise it falls back to `local`.

### Processing Pipeline

1. **Local protect path** -- Detect with InsightFace, align to 112x112, run the ONNX generator, then paste protected crops back into the original image.
2. **Server protect/analyze path** -- Base64-encode the full input image, send it to the configured backend, and write the backend response to disk.

## Configuration

Environment variables (used by the MCP server via `MCPConfig`):

| Variable | Description | Default |
|----------|-------------|---------|
| `GOOP_FACE_ENGINE_URL` | GPU backend URL (enables server tier) | Not set (local only) |
| `GOOP_FACE_API_KEY` | API key for backend authentication (sent as `Bearer` token) | Not set |
| `GOOP_FACE_DEFAULT_MODE` | Default protection mode | `balanced` |
| `GOOP_FACE_OUTPUT_DIR` | Default output directory for protected images | `.` |
## Development

```bash
git clone https://github.com/kobepaw/goop-face.git
cd goop-face
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,mcp]"
pytest
```

Run with markers:

```bash
pytest -m "not gpu and not integration"   # CPU tests only
pytest -m gpu                              # GPU tests (requires CUDA)
pytest -m integration                      # Integration tests (requires backend)
```

Lint and type check:

```bash
ruff check src/ tests/
mypy src/
```

## License

Apache-2.0
