#!/usr/bin/env bash
# Run Colab jobs one after another on one session: wait until the job named by --after (on its own session) has
# ended and free that session, then push, watch and fetch each job in turn, and stop the session at the end.
#   bash scripts/colab/queue.sh --after <job.yaml> <after-session> --session <name> --gpu <G4|T4|...> <job.yaml>...
set -u
cd "$(dirname "$0")/../.."
L="python scripts/colab/launch.py"
export PYTHONPATH="$PWD" PYTHONIOENCODING=utf-8
if [ "$1" = "--after" ]; then
  after=$2; after_session=$3; shift 3
  until $L status "$after" --session "$after_session" 2>/dev/null | grep -q "^--- exit_code"; do sleep 300; done
  echo "$(date +%H:%M) $after ended"
  $L fetch "$after" --session "$after_session" --upload && $L stop "$after" --session "$after_session"
fi
[ "$1" = "--session" ] && session=$2 && shift 2
[ "$1" = "--gpu" ] && gpu=$2 && shift 2
for job in "$@"; do
  echo "$(date +%H:%M) pushing $job on $session ($gpu)"
  until $L push "$job" --gpu "$gpu" --upload --session "$session"; do echo "push failed, retry in 10 min"; sleep 600; done
  $L watch "$job" --upload --session "$session"
  $L status "$job" --session "$session" | tail -n 12
  $L fetch "$job" --upload --session "$session"
  echo "$(date +%H:%M) $job done"
done
$L stop "${@: -1}" --session "$session"
