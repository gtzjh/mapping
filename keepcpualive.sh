#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash ./keepcpualive.sh       # use all CPU cores
#   bash ./keepcpualive.sh 50    # fully load 50 CPU cores
#
# The script creates CPU load by launching one busy worker per core
# you want to fully occupy.

REQUESTED_CORES="${1:-}"

CPU_CORES="$(nproc)"

if [[ -n "${REQUESTED_CORES}" ]]; then
  if ! [[ "${REQUESTED_CORES}" =~ ^[0-9]+$ ]]; then
    echo "Error: CPU cores must be an integer (e.g. 4)." >&2
    exit 1
  fi

  if (( REQUESTED_CORES < 1 || REQUESTED_CORES > CPU_CORES )); then
    echo "Error: CPU cores must be between 1 and ${CPU_CORES}." >&2
    exit 1
  fi

  CORES_TO_USE="${REQUESTED_CORES}"
else
  CORES_TO_USE="${CPU_CORES}"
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
echo "Using cores: ${CORES_TO_USE}"
echo "Starting ${CORES_TO_USE} busy worker(s). Press Ctrl+C to stop."

for ((i = 1; i <= CORES_TO_USE; i++)); do
  yes > /dev/null &
  PIDS+=("$!")
done

wait
