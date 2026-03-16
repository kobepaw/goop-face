"""goop-face MCP server entrypoints.

The ``goop-face-mcp`` console script is always installed so the base package has
a stable public interface. The actual MCP runtime remains optional and is
loaded lazily so missing extras produce an actionable error instead of a raw
import traceback.
"""

from __future__ import annotations

import importlib
import sys

_MCP_INSTALL_HINT = (
    'goop-face-mcp requires the optional "mcp" dependency. '
    'Install it with: pip install "goop-face[mcp]"'
)


def _load_server_module():
    try:
        return importlib.import_module("goop_face.mcp.server")
    except ModuleNotFoundError as exc:
        missing_root = (exc.name or "").split(".", 1)[0]
        if missing_root == "mcp":
            raise RuntimeError(_MCP_INSTALL_HINT) from exc
        raise


def main() -> int:
    """Run the MCP server or print a dependency hint for base installs."""
    try:
        server_module = _load_server_module()
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    server_module.main()
    return 0


def __getattr__(name: str):
    if name == "mcp_server":
        return _load_server_module().mcp_server
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["main", "mcp_server"]
