#!/usr/bin/env bash
# Rebuild the engine for the browser. Needs: rustup target add wasm32-unknown-unknown
set -euo pipefail
cd "$(dirname "$0")/engine"
cargo build --release --target wasm32-unknown-unknown
cp target/wasm32-unknown-unknown/release/guandan_web.wasm ../site/engine.wasm
