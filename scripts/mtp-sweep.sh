#!/usr/bin/env bash
set -euo pipefail

# Speculative decoding sweep for the V100 port.
# Run this only in a planned restart window. Each case loads the model
# again, so six cases take about 20 minutes on our setup.
#
# Required:
#   MODEL=/path/to/model.ninfer scripts/mtp-sweep.sh
# Optional:
#   BIN=./build-v100/apps/ninfer-serve
#   HOST=127.0.0.1 PORT=8090
#   SERVICE=nemochonk-nano.service   user systemd unit to stop and restore
#   SERVICE=none                     skip service handling

BIN="${BIN:-./build-v100/apps/ninfer-serve}"
MODEL="${MODEL:?set MODEL to the .ninfer model file path}"
BENCH="${BENCH:-$(dirname "$0")/ninfer-bench.py}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8090}"
SERVICE="${SERVICE:-nemochonk-nano.service}"
OUTDIR="${OUTDIR:-mtp-sweep-$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$OUTDIR"

BASE_ARGS=(
  "$MODEL"
  --host "$HOST" --port "$PORT" --model-id nemochonk-nano
  --expert-residency host --max-context 262144 --max-concurrency 1
  --structured-output --default-reasoning-effort low --expert-lock
  --dense-bits mixed --lm-head-q6 --expert-host-mib 48000
  --host-cache-mib 2048 --vision --vision-residency overlay
)

CUR_PID=""
cleanup() {
  if [[ -n "$CUR_PID" ]] && kill -0 "$CUR_PID" 2>/dev/null; then
    kill "$CUR_PID" 2>/dev/null || true
    wait "$CUR_PID" 2>/dev/null || true
  fi
  if [[ "$SERVICE" != "none" ]]; then
    echo "Restoring $SERVICE..."
    systemctl --user start "$SERVICE" || true
  fi
}
trap cleanup EXIT

wait_ready() {
  local logfile="$1"
  for _ in $(seq 1 180); do
    if ! kill -0 "$CUR_PID" 2>/dev/null; then
      echo "ERROR: ninfer-serve exited early, see $logfile"
      return 1
    fi
    if grep -q "listening on" "$logfile" 2>/dev/null; then
      return 0
    fi
    sleep 2
  done
  echo "ERROR: timed out waiting for server, see $logfile"
  return 1
}

run_case() {
  local label="$1"; shift
  local slog="$OUTDIR/serve-$label.log"
  local blog="$OUTDIR/bench-$label.log"
  echo "=== [$label] extra flags: $* ==="
  "$BIN" "${BASE_ARGS[@]}" "$@" >"$slog" 2>&1 &
  CUR_PID=$!
  if wait_ready "$slog"; then
    python3 "$BENCH" "http://$HOST:$PORT/v1" "$label" >"$blog" 2>&1 \
      || echo "WARN: bench failed for $label"
    grep -E "^(code512|prefill3000|prefill32000|vision|tool)" "$blog" || true
  fi
  kill "$CUR_PID" 2>/dev/null || true
  wait "$CUR_PID" 2>/dev/null || true
  CUR_PID=""
  sleep 2
}

if [[ "$SERVICE" != "none" ]]; then
  echo "Stopping $SERVICE for the sweep. Logs go to $OUTDIR"
  systemctl --user stop "$SERVICE" || true
  sleep 2
fi

run_case "mtp-default"
run_case "spec-none"    --spec none
run_case "mtp-d1"       --spec mtp --draft-tokens 1
run_case "mtp-d2-p0.3"  --spec mtp --draft-tokens 2 --draft-min-p 0.3
run_case "mtp-d3-p0.5"  --spec mtp --draft-tokens 3 --draft-min-p 0.5
# Lookup drafts are capped at 7 for this model. 8 fails at startup.
run_case "lookup-n4"    --spec none --lookup-ngram 4 --lookup-draft-tokens 7

echo "Sweep complete. Logs in $OUTDIR"
