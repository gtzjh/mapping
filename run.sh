#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   ./run.sh            # default target: 65%
#   ./run.sh 40         # target: 40%
#
# The script keeps CPU usage above the target percentage by launching
# enough busy workers to fully occupy a subset of CPU cores.

TARGET_PERCENT="${1:-65}"

if ! [[ "${TARGET_PERCENT}" =~ ^[0-9]+$ ]]; then
  echo "Error: target percent must be an integer (e.g. 35)." >&2
  exit 1
fi

if (( TARGET_PERCENT < 1 || TARGET_PERCENT > 100 )); then
  echo "Error: target percent must be between 1 and 100." >&2
  exit 1
fi

CPU_CORES="$(nproc)"
# Ceiling division to ensure we stay above target.
WORKERS="$(( (CPU_CORES * TARGET_PERCENT + 99) / 100 ))"

if (( WORKERS < 1 )); then
  WORKERS=1
fi

PIDS=()

cleanup() {
  echo
  echo "Stopping workers..."
  for pid in "${PIDS[@]:-}"; do
    kill "${pid}" 2>/dev/null || true
  done
  wait || true
  echo "All workers stopped."
}

trap cleanup INT TERM EXIT

echo "CPU cores: ${CPU_CORES}"
echo "Target load: >${TARGET_PERCENT}%"
echo "Starting ${WORKERS} busy worker(s). Press Ctrl+C to stop."

for ((i = 1; i <= WORKERS; i++)); do
  yes > /dev/null &
  PIDS+=("$!")
done

wait
