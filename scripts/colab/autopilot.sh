#!/usr/bin/env bash
# Look after running Colab jobs from the laptop without a live kernel connection:
#   bash scripts/colab/autopilot.sh <job.yaml>:<session> ...
# Every 30 minutes, for each job: if the VM has its exit_code, fetch the output, check it arrived and stop the
# session once none of its jobs is still running; otherwise pull the progress snapshot. It exits (and prints
# ENDED or ISSUE lines) as soon as a job ends or something goes wrong, so whoever started it is woken only then.
# Connection drops are retried; a lost VM is restarted from its last pulled copy (up to 3 times) and an idle
# kernel gets a busy watch cell, since Colab Pro shuts idle runtimes down.
set -u
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD" PYTHONIOENCODING=utf-8
COLAB=${COLAB_CLI:-colab}
L="python scripts/colab/launch.py"
OUT=${COLAB_OUT:-../../minor/runs/colab}
pending="$*"
NOTES=${AUTOPILOT_NOTES:-runs/colab_autopilot_notes.log}
declare -A lost gpus

keep_busy() {  # job session: a Pro runtime whose kernel is idle is shut down after a while
  timeout 60 $L watch "$1" --upload --session "$2" >/dev/null 2>&1
  return 0
}

on_vm() {  # session command -> stdout, retried
  for _ in 1 2 3; do
    r=$(timeout 120 "$COLAB" ssh -s "$1" -- "$2" </dev/null 2>/dev/null) && { echo "$r"; return 0; }
    sleep 60
  done
  return 1
}

while [ -n "$pending" ]; do
  sessions=$("$COLAB" sessions 2>/dev/null)
  next=""; ended=0
  for item in $pending; do
    case "$item" in
      kaggle:*)  # kaggle:<job.yaml>
        job=${item#kaggle:}
        s=$(python scripts/kaggle/launch.py status "$job" 2>&1 | tail -1)
        case "$s" in
          *QUEUED*|*RUNNING*) next="$next $item"; continue ;;
          *COMPLETE*) python scripts/kaggle/launch.py fetch "$job" >/dev/null 2>&1 \
                        && echo "$(date '+%m-%d %H:%M') ENDED Kaggle $job (fetched)" \
                        || echo "$(date '+%m-%d %H:%M') ISSUE Kaggle $job complete but the fetch failed" ;;
          *) echo "$(date '+%m-%d %H:%M') ISSUE Kaggle $job: $s"; python scripts/kaggle/launch.py fetch "$job" >/dev/null 2>&1 ;;
        esac
        ended=1; continue ;;
      log:*)  # log:<file>:<line that marks the end>
        spec=${item#log:}; file=${spec%%:*}; marker=${spec#*:}
        if grep -q "FAILED" "$file" 2>/dev/null && ! grep -q "FAILED" <<< "${seen_failed:-}"; then
          echo "$(date '+%m-%d %H:%M') ISSUE $(grep FAILED "$file" | tail -1)"; seen_failed=FAILED; ended=1
        fi
        if grep -q -- "${marker//_/ }" "$file" 2>/dev/null; then
          echo "$(date '+%m-%d %H:%M') ENDED $file"; ended=1
        else next="$next $item"; fi
        continue ;;
    esac
    IFS=: read -r job session then <<< "$item"  # <job.yaml>:<session>[:<next job.yaml> pushed on that session]
    slug=$(python -c "import sys,yaml; print(yaml.safe_load(open(sys.argv[1]))['name'])" "$job")
    if ! grep -q "^\[$session\]" <<< "$sessions"; then
      # Pro runtimes end after about 12 hours or when Colab reclaims them: restart from the last pulled copy
      n=$(( ${lost[$slug]:-0} + 1 )); lost[$slug]=$n
      gpu=${gpus[$session]:-$(tr a-z A-Z <<< "${session:0:2}")}
      if [ "$n" -le 3 ] && $L push "$job" --gpu "$gpu" --upload --session "$session" >/dev/null 2>&1 && keep_busy "$job" "$session"; then
        echo "$(date '+%m-%d %H:%M') note: $slug lost its VM, restarted on a new $gpu from the last copy (restart $n)" >> "$NOTES"
        next="$next $item"
      else
        echo "$(date '+%m-%d %H:%M') ISSUE $slug: session $session is gone and could not be restarted (try $n)"
        ended=1
      fi
      continue
    fi
    gpus[$session]=$(sed -n "s/^\[$session\].*Hardware: \([A-Z0-9]*\).*/\1/p" <<< "$sessions")
    code=$(on_vm "$session" "cat /content/work/$slug/exit_code 2>/dev/null || echo running") || code=unreachable
    if [ "$code" = running ] || [ "$code" = unreachable ]; then
      "$COLAB" status -s "$session" 2>/dev/null | grep -q "Status: BUSY" || keep_busy "$job" "$session"
      $L pull "$job" --upload --session "$session" >/dev/null 2>&1 || true
      next="$next $item"; continue
    fi
    if timeout 3600 $L fetch "$job" --upload --session "$session" >/dev/null 2>&1 && [ -f "$OUT/$slug/exit_code" ]; then
      echo "$(date '+%m-%d %H:%M') ENDED $slug exit $code; output in runs/colab/$slug"
    else
      echo "$(date '+%m-%d %H:%M') ISSUE $slug ended (exit $code) but the fetch failed; VM $session kept"
      ended=1; continue
    fi
    if [ -n "$then" ]; then
      gpu=$("$COLAB" sessions 2>/dev/null | sed -n "s/^\[$session\].*Hardware: \([A-Z0-9]*\).*/\1/p")
      if $L push "$then" --gpu "${gpu:-T4}" --upload --session "$session" >/dev/null 2>&1 && keep_busy "$then" "$session"; then
        echo "$(date '+%m-%d %H:%M') started $then on $session"; next="$next $then:$session"
      else
        echo "$(date '+%m-%d %H:%M') ISSUE could not start $then on $session"
      fi
      ended=1; continue
    fi
    others=$(on_vm "$session" "for d in /content/work/*/; do [ -f \$d/exit_code ] || echo \$d; done") || others="?"
    if [ -z "$others" ]; then
      $L stop "$job" --session "$session" >/dev/null 2>&1 && echo "$(date '+%m-%d %H:%M') stopped VM $session"
    fi
    ended=1
  done
  pending=$(echo $next)
  [ $ended = 1 ] && { [ -n "$pending" ] && echo "still running: $pending"; exit 0; }
  sleep 1800
done
