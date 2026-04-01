#!/bin/bash
set -u

WORKSPACE="/home/arkajit/ARS_MRS_Fixed"
RESULTS_DIR="$WORKSPACE/results/paper_scale_cpu"
LOG_DIR="$RESULTS_DIR/logs"
STATUS_FILE="$RESULTS_DIR/RUN_STATUS.txt"
DONE_FLAG="$RESULTS_DIR/DONE.flag"
ALERT_FLAG="$RESULTS_DIR/ALERT.flag"
WATCHDOG_LOG="$RESULTS_DIR/watchdog.log"
HEARTBEAT_FILE="$RESULTS_DIR/watchdog_heartbeat.txt"

INTERVAL_SECONDS="${1:-300}"
STALL_MINUTES="${2:-45}"
SESSION_NAME="ars_mrs_paper_cpu"

mkdir -p "$RESULTS_DIR"
rm -f "$ALERT_FLAG"

echo "[$(date)] Watchdog started (interval=${INTERVAL_SECONDS}s, stall=${STALL_MINUTES}m)" | tee -a "$WATCHDOG_LOG"

pick_active_log() {
  local candidates=(
    "$LOG_DIR/train_ars.log"
    "$LOG_DIR/train_mrs.log"
    "$LOG_DIR/sim_ars.log"
    "$LOG_DIR/sim_mrs.log"
    "$LOG_DIR/visualization.log"
  )

  local f
  local newest_file=""
  local newest_mtime=0
  for f in "${candidates[@]}"; do
    if [ -f "$f" ]; then
      mtime=$(stat -c %Y "$f" 2>/dev/null || echo 0)
      if [ "$mtime" -gt "$newest_mtime" ]; then
        newest_mtime="$mtime"
        newest_file="$f"
      fi
    fi
  done

  echo "$newest_file"
}

file_age_seconds() {
  local path="$1"
  if [ -f "$path" ]; then
    local now_epoch
    now_epoch=$(date +%s)
    local file_epoch
    file_epoch=$(stat -c %Y "$path" 2>/dev/null || echo 0)
    echo $((now_epoch - file_epoch))
  else
    echo 999999
  fi
}

raise_alert() {
  local msg="$1"
  echo "[$(date)] ALERT: $msg" | tee -a "$WATCHDOG_LOG"
  printf "ALERT %s\n%s\n" "$(date)" "$msg" > "$ALERT_FLAG"
  printf "ALERT %s %s\n" "$(date)" "$msg" >> "$STATUS_FILE"
}

while true; do
  now="$(date)"
  printf "HEARTBEAT %s\n" "$now" > "$HEARTBEAT_FILE"

  if [ -f "$DONE_FLAG" ]; then
    echo "[$now] DONE flag found, watchdog exiting." | tee -a "$WATCHDOG_LOG"
    exit 0
  fi

  if [ -f "$ALERT_FLAG" ]; then
    echo "[$now] ALERT flag detected, watchdog exiting." | tee -a "$WATCHDOG_LOG"
    exit 1
  fi

  if ! tmux ls 2>/dev/null | grep -q "^${SESSION_NAME}:"; then
    raise_alert "tmux session '${SESSION_NAME}' not running before DONE.flag was created."
    exit 1
  fi

  if [ ! -f "$STATUS_FILE" ]; then
    raise_alert "RUN_STATUS.txt missing."
    exit 1
  fi

  active_log="$(pick_active_log)"
  status_age="$(file_age_seconds "$STATUS_FILE")"
  stall_seconds=$((STALL_MINUTES * 60))

  # RUN_STATUS is the canonical progress stream from the resilient pipeline.
  if [ "$status_age" -le "$stall_seconds" ]; then
    echo "[$now] healthy (status fresh)" >> "$WATCHDOG_LOG"
    sleep "$INTERVAL_SECONDS"
    continue
  fi

  if [ -n "$active_log" ]; then
    # Detect stalled progress by mtime
    if stat_output=$(stat -c %Y "$active_log" 2>/dev/null); then
      now_epoch=$(date +%s)
      age_seconds=$((now_epoch - stat_output))
      if [ "$age_seconds" -gt "$stall_seconds" ]; then
        raise_alert "No updates in RUN_STATUS.txt and $(basename "$active_log") for ${STALL_MINUTES}+ minutes."
        exit 1
      fi
    fi
  fi

  echo "[$now] healthy" >> "$WATCHDOG_LOG"
  sleep "$INTERVAL_SECONDS"
done
