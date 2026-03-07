"""Fixtures for MCP server tests.

Resets lazy-init globals between tests so each test starts clean.
"""

import pytest

from goop_face.mcp import server as server_module


@pytest.fixture(autouse=True)
def _reset_globals():
    """Reset all lazy-init singletons before and after each test."""
    server_module._config = None
    server_module._detector = None
    server_module._client = None
    server_module._local_protector = None
    yield
    server_module._config = None
    server_module._detector = None
    server_module._client = None
    server_module._local_protector = None
