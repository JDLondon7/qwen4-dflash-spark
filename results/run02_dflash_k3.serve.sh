#!/usr/bin/env bash
# Snapshot of run02_dflash_k3, 2026-12-05 12:30:38 UTC. Re-run from the repo root: bash results/run02_dflash_k3.serve.sh
export PORT=8000
export SPEC_K=3
exec "$(dirname "$0")/../serve.sh"
