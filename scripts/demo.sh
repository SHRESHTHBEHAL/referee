#!/usr/bin/env bash
# Three-beat demo (about three minutes): the commit, one blind real case, the heatmap.
#
#   bash scripts/demo.sh                       live: beat 2 calls the model (config/models.json "dev")
#   bash scripts/demo.sh --replay [FILE]       fully offline: beat 2 shows a saved result
#   bash scripts/demo.sh --record FILE         live, and save beat 2 for a later --replay
#
# Other options: --model gemini:<id>   --report-dir DIR (default runs/heldout)   --no-open   --no-pause
set -euo pipefail
cd "$(dirname "$0")/.."

REPLAY=""; RECORD=""; MODEL=""; REPORT_DIR="runs/heldout"; NO_OPEN=""; PAUSE=1
DEFAULT_REPLAY="runs/demo/case_a.json"
while [ $# -gt 0 ]; do
  case "$1" in
    --replay)
      if [ $# -gt 1 ] && [ "${2#--}" = "$2" ]; then REPLAY="$2"; shift; else REPLAY="$DEFAULT_REPLAY"; fi ;;
    --record)     RECORD="$2"; shift ;;
    --model)      MODEL="$2"; shift ;;
    --report-dir) REPORT_DIR="$2"; shift ;;
    --no-open)    NO_OPEN="--no-open" ;;
    --no-pause)   PAUSE=0 ;;
    -h|--help)    sed -n '2,9p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done

PY=(uv run python scripts/demo_case_a.py)
pause() { if [ "$PAUSE" = 1 ] && [ -t 0 ]; then read -r -p "  [Enter for the next beat] " _; fi; }

"${PY[@]}" commit
pause

CASE_ARGS=()
if [ -n "$REPLAY" ]; then CASE_ARGS+=(--replay "$REPLAY"); fi
if [ -n "$RECORD" ]; then CASE_ARGS+=(--record "$RECORD"); fi
if [ -n "$MODEL" ];  then CASE_ARGS+=(--model "$MODEL"); fi
"${PY[@]}" case ${CASE_ARGS[@]+"${CASE_ARGS[@]}"}
pause

"${PY[@]}" heatmap --report-dir "$REPORT_DIR" $NO_OPEN
