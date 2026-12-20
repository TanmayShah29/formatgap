#!/bin/sh
set -e
cd "$(dirname "$0")/.."
uv run -q ruff check .
uv run -q pytest -q
