#!/usr/bin/env bash
# ab.sh LABEL — boot one variant and measure it, the way every row in results/ was made.
# Env overrides pass straight through to serve.sh, so one change per run is one variable:
#   SPEC_K=4 bench/ab.sh k4
# Writes results/runNN_LABEL.txt (numbers) and results/runNN_LABEL.serve.sh (the exact
# settings, re-runnable on their own).
set -uo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd); R=$HERE/results; mkdir -p "$R"
PORT=${PORT:-8000}; export PORT; C=${CONTAINER:-qwen4-dflash}
N=$(( $(ls "$R" 2>/dev/null | grep -oE "^run[0-9]+" | sort -u | wc -l) + 1 ))
L=$(printf "run%02d_%s" "$N" "${1:?usage: ab.sh LABEL}"); O=$R/$L.txt; echo "$L"
KNOBS="IMAGE MODEL_DIR DRAFT_DIR HOST PORT MAX_LEN MAX_SEQS GPU_UTIL KV_DTYPE ENGRAM SPEC SPEC_K VERIFY EXTRA_DOCKER_ARGS EXTRA_ARGS"
{ echo "#!/usr/bin/env bash"; echo "# Snapshot of $L, $(date -u '+%F %T UTC'). Re-run from the repo root: bash results/$L.serve.sh"
  for v in $KNOBS; do [ -n "${!v+x}" ] && printf 'export %s=%q\n' "$v" "${!v}"; done
  echo 'exec "$(dirname "$0")/../serve.sh"'; } > "$R/$L.serve.sh"
chmod +x "$R/$L.serve.sh"
t0=$(date +%s)
"$R/$L.serve.sh" >/dev/null || { echo "boot failed after $(( $(date +%s) - t0 ))s" > "$O"; docker logs --tail 30 "$C" >> "$O" 2>&1; exit 1; }
{ echo "label=$L boot=$(( $(date +%s) - t0 ))s config=$L.serve.sh"
  docker logs "$C" 2>&1 | grep -oE "GPU KV cache size: [0-9,]+ tokens, Maximum concurrency for [0-9,]+ tokens per request: [0-9.]+x" | tail -1
  echo "--- bench4"
  bash "$HERE/bench/bench4.sh" "$PORT" | grep -E "Run|Total"
  docker logs "$C" 2>&1 | grep "SpecDecoding metrics" | tail -1 | grep -oE "Mean acceptance length: [0-9.]+|Per-position acceptance rate: [0-9., ]+"
  echo "--- greedy by prompt type (second pass; the first warms caches)"
  python3 "$HERE/bench/greedy_probe.py" "$PORT" >/dev/null
  python3 "$HERE/bench/greedy_probe.py" "$PORT" "$R/$L.greedy.json"
  docker logs "$C" 2>&1 | grep "SpecDecoding metrics" | tail -1 | grep -oE "Mean acceptance length: [0-9.]+|Per-position acceptance rate: [0-9., ]+"
  echo "steady: $(free -g | awk '/Mem/{print "MemAvailable "$7" GiB"}')"
} > "$O" 2>&1
echo done >> "$O"; cat "$O"
