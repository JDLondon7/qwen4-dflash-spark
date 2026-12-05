#!/usr/bin/env bash
# Snapshot of run01_nospec, 2026-12-05 12:27:30 UTC. Re-run from the repo root: bash results/run01_nospec.serve.sh
export PORT=8000
export SPEC=off
exec "$(dirname "$0")/../serve.sh"
