#!/usr/bin/env bash

set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3}"

"${PYTHON_BIN}" - <<'PY'
import sys

if sys.version_info < (3, 10):
    raise SystemExit("smoke_wheel_install.sh requires Python 3.10+")
PY

tmpdir="$(mktemp -d)"
trap 'rm -rf "${tmpdir}"' EXIT

"${PYTHON_BIN}" -m venv "${tmpdir}/build-venv"
build_bin="${tmpdir}/build-venv/bin"

"${build_bin}/pip" install --upgrade pip build
rm -rf dist build
"${build_bin}/python" -m build --wheel

wheel_path="$(find dist -maxdepth 1 -name '*.whl' | head -n 1)"
if [[ -z "${wheel_path}" ]]; then
  echo "wheel build did not produce a dist/*.whl artifact" >&2
  exit 1
fi

"${PYTHON_BIN}" -m venv "${tmpdir}/venv"
venv_bin="${tmpdir}/venv/bin"

"${venv_bin}/pip" install --upgrade pip
"${venv_bin}/pip" install "${wheel_path}"
"${venv_bin}/goop-face" --help >/dev/null

set +e
mcp_output="$("${venv_bin}/goop-face-mcp" 2>&1 >/dev/null)"
mcp_status=$?
set -e

if [[ "${mcp_status}" -eq 0 ]]; then
  echo "goop-face-mcp unexpectedly succeeded without optional MCP dependencies" >&2
  exit 1
fi

printf '%s' "${mcp_output}" | grep -F 'pip install "goop-face[mcp]"' >/dev/null

"${venv_bin}/pip" install "mcp>=1.2.0,<2"
"${venv_bin}/python" -c "from goop_face.mcp import mcp_server; print(mcp_server.name)" \
  | grep -Fx "goop-face" >/dev/null
