#!/usr/bin/env bash
# Runs on a Colab VM, detached, so that no laptop has to stay connected:
#   nohup bash guard.sh <slug>... &
# Every 10 minutes it copies each job's working folder (without images/) to Drive and writes
# abstraction/status/<vm>.json. When every job has its exit_code it copies the full folders, checks the copies,
# flushes Drive and releases the VM. If a final copy is short it writes state "issue" and keeps the VM.
set -u
DRIVE=/content/drive/MyDrive/abstraction
SLUGS="$*"
vm=$(hostname)
ADDR=$(tr '\0' '\n' < "/proc/$(pgrep -f colab_kernel_launcher | head -1)/environ" | sed -n 's/^TBE_RUNTIME_ADDR=//p')

status() {  # state detail
  mkdir -p "$DRIVE/status"
  {
    printf '{"vm": "%s", "time": "%s", "state": "%s", "detail": "%s", "jobs": {' "$vm" "$(date -u +%FT%TZ)" "$1" "$2"
    sep=""
    for s in $SLUGS; do
      w=/content/work/$s
      code=$(cat "$w/exit_code" 2>/dev/null || echo running)
      steps=$(for f in "$w"/runs/train_*.log; do [ -f "$f" ] && tail -c 3000 "$f" | tr '\r' '\n' | grep -o 'step [0-9]*' | tail -1; done | tr '\n' ',')
      printf '%s"%s": {"exit_code": "%s", "last_steps": "%s"}' "$sep" "$s" "$code" "$steps"
      sep=", "
    done
    printf '}}\n'
  } > "$DRIVE/status/$vm.json.tmp" && mv "$DRIVE/status/$vm.json.tmp" "$DRIVE/status/$vm.json"
}

copy() {  # extra rsync args
  for s in $SLUGS; do
    mkdir -p "$DRIVE/jobs/$s"
    rsync -a "$@" "/content/work/$s/" "$DRIVE/jobs/$s/"
  done
}

reported=""
while true; do
  if [ ! -d "$DRIVE" ]; then sleep 600; continue; fi
  left=0; failed=""
  for s in $SLUGS; do
    if [ ! -f "/content/work/$s/exit_code" ]; then left=1
    elif [ "$(cat "/content/work/$s/exit_code")" != 0 ]; then failed="$failed $s"; fi
  done
  if [ $left = 0 ]; then
    copy
    short=""
    for s in $SLUGS; do
      a=$(du -sb --apparent-size "/content/work/$s" | cut -f1)
      b=$(du -sb --apparent-size "$DRIVE/jobs/$s" | cut -f1)
      [ "$b" -ge "$a" ] || short="$short $s"
    done
    if [ -n "$short" ]; then status issue "final copy to Drive is short for:$short; VM kept"; exit 1; fi
    status ended "all jobs ended; failed:${failed:- none}; releasing the VM"
    sync; sleep 300
    curl -s -m 60 -X POST "http://$ADDR/unassign"
    sleep 600
    status issue "the VM did not release itself; it is still billing"
    exit 1
  fi
  copy --exclude images
  if [ -n "$failed" ] && [ "$failed" != "$reported" ]; then
    status issue "failed:$failed; the other jobs continue"; reported="$failed"
  elif [ -z "$reported" ]; then
    status running ""
  fi
  sleep 600
done
