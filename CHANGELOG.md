# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-03-15

### Added

- Local face detection using InsightFace (buffalo_sc model, CPU-only)
- Local face protection via bundled ONNX perturbation generator (~30-60ms inference)
- GPU backend client with sync and async APIs
- MCP server with 4 tools: protect_face, detect_faces, analyze_face, batch_protect
- CLI with `detect`, `protect`, and `analyze` commands
- Protection modes: stealth, balanced, maximum
- INT8 quantized model support for faster local inference
- Batch processing support
- Quality validation with SSIM checks
- Retry logic and error hierarchy for backend communication
- Example scripts (protect_photo.py, batch_protect.py)

[Unreleased]: https://github.com/kobepaw/goop-face/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/kobepaw/goop-face/releases/tag/v0.1.0
