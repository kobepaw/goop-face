# Security Policy

## Supported Versions

| Version | Supported          |
|---------|--------------------|
| 0.1.x   | Yes                |

## Reporting a Vulnerability

**Do not file public GitHub issues for security vulnerabilities.**

Email: kobepaw@proton.me

- We will acknowledge your report within 48 hours
- We will provide a fix timeline within 7 days
- We follow coordinated disclosure with a 90-day window

## Scope

- goop-face client library, CLI, and MCP server
- Local ONNX inference pipeline
- Face detection integration

## Privacy and Data Flow Notes

- `detect_faces` and the local protection path run in-process on the local machine.
- The first use of InsightFace downloads its model from upstream.
- Server-backed `protect` and `analyze` requests currently send the full input image to the configured `goop-face-engine` backend.
- `auto` mode prefers the configured backend over local inference.

Out of scope:
- goop-face-engine (separate project)
- InsightFace upstream vulnerabilities (report to their maintainers)
