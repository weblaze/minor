#!/usr/bin/env bash
# Watches browser-run Colab jobs through their Drive folders (jobs/<slug>/): every 30 min, prints ENDED when
# exit_code appears or ISSUE when the folder has not been synced for STALE minutes (the tab or runtime died).
# Usage: bash scripts/colab/drivewatch.sh <slug> [<slug> ...]
DRIVE=${COLAB_DRIVE:-"/h/My Drive/abstraction"}
STALE=${STALE:-45}
left=("$@")
while [ ${#left[@]} -gt 0 ]; do
  sleep 1800
  next=()
  for slug in "${left[@]}"; do
    d="$DRIVE/jobs/$slug"
    if [ -f "$d/exit_code" ]; then
      echo "$(date '+%m-%d %H:%M') ENDED $slug exit $(cat "$d/exit_code")"; continue
    fi
    newest=$(find "$d" -type f -mmin -"$STALE" 2>/dev/null | head -1)
    if [ -z "$newest" ]; then
      echo "$(date '+%m-%d %H:%M') ISSUE $slug: no Drive sync for $STALE min"; continue
    fi
    next+=("$slug")
  done
  [ ${#next[@]} -lt ${#left[@]} ] && { echo "still running: ${next[*]}"; exit 0; }
  left=("${next[@]}")
done
