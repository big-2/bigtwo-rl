#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export CASES="$(mktemp -d)/cases.json" PYTHONPATH=.
"${PYTHON:-.venv/bin/python}" guandan_web/tests/make_cases.py "${1:-models/guandan_v6b/best.pt}" "$CASES"
node --test guandan_web/tests/*.test.mjs
