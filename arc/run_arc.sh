#!/bin/bash
# Play ARC-AGI-3 games with the frozen F1x harness and one locally served model.
# Usage: run_arc.sh <tag> <hf_model_id> <revision> <games(comma-sep)> <n_passes> <max_actions> <run_name> [max_gen_tokens_per_game] [max_concurrent_streams]
# The served model is the only thing that changes between models. Text only (no images).
# Games are played OFFLINE from pre-downloaded environment files; no ARC key reaches this process.
set -euo pipefail
TAG=$1; MODEL_ID=$2; REV=$3; GAMES=$4; NPASS=$5; MAXACT=$6; RUN=$7; MAXTOK=${8:-300000}; MAXCONC=${9:-0}
HERE=$(cd "$(dirname "$0")" && pwd)
set -a; [ -f "$HERE/../.env" ] && . "$HERE/../.env"; set +a   # paths only; credentials are unset below
HARNESS=${HARNESS:-/workspace/fz_harness}
VENV=${ARC3_VENV:?set ARC3_VENV to the ARC3-Inference virtualenv}
ENVS=${ARC_ENVS:-/workspace/arc_envs}
OUT=${ARC_OUT:-/workspace/fz_arc_runs}
PORT=8001
NAME=fzmodel
mkdir -p "$OUT" "$OUT/logs"
NGAMES=$(echo "$GAMES" | tr ',' '\n' | grep -c .)
CONC=$(( NGAMES * NPASS ))
if [ "$MAXCONC" -gt 0 ] && [ "$CONC" -gt "$MAXCONC" ]; then CONC=$MAXCONC; fi

# Strip every credential from this process and its children.
unset ARC_API_KEY ARC_TOKEN HF_TOKEN HT_TOKEN OPENAI_API_KEY OPENROUTER_API_KEY || true
export HF_HOME=${HF_HOME:-/workspace/.hf_home} HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 CUDA_VISIBLE_DEVICES=0

SNAP=$(ls -d $HF_HOME/hub/models--${MODEL_ID/\//--}/snapshots/$REV)
SLOG="$OUT/logs/${RUN}.vllm.log"

start_server() {
  "$VENV/bin/vllm" serve "$SNAP" --host 127.0.0.1 --port $PORT --served-model-name $NAME \
    --tensor-parallel-size 1 --dtype bfloat16 --max-model-len $(( (116+16+8)*1024 )) \
    --gpu-memory-utilization 0.92 --language-model-only --enable-prefix-caching \
    --default-chat-template-kwargs '{"preserve_thinking": true}' \
    --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
    --max-num-seqs "$CONC" --seed 0 > "$SLOG" 2>&1 &
  echo $! > "$OUT/logs/${RUN}.vllm.pid"
  for i in $(seq 1 180); do
    if curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null; then echo "vLLM ready after $((i*10))s"; return 0; fi
    if ! kill -0 "$(cat "$OUT/logs/${RUN}.vllm.pid")" 2>/dev/null; then echo "vLLM died"; tail -40 "$SLOG"; return 1; fi
    sleep 10
  done
  echo "vLLM not ready after 30 min"; return 1
}
stop_server() { local P; P=$(cat "$OUT/logs/${RUN}.vllm.pid" 2>/dev/null) || return 0; pkill -P "$P" 2>/dev/null || true; kill "$P" 2>/dev/null || true; sleep 15; kill -9 "$P" 2>/dev/null || true; }  # only this run's own server
trap stop_server EXIT

start_server

# F1x notebook configuration (cell 5), verbatim except: served model, priority scheduling off
# (single game), and text only (MULTIMODAL_CONTEXT empty, so image options are inert).
export USE_TF=0 TRANSFORMERS_NO_TF=1 TRANSFORMERS_NO_TORCHVISION=1 MPLBACKEND=Agg
export ARC3_WARMUP_ACTION_GAMES=0 ONLY_RESET_LEVELS=true TAAF_RUN_AS_SUBMISSION=0 TAAF_MINIMAL_DIAGNOSTICS=0
export LOCAL_ANALYZER_BASE_URL=http://127.0.0.1:$PORT/v1 OPENAI_BASE_URL=http://127.0.0.1:$PORT/v1
export LOCAL_ANALYZER_PROVIDER=vllm OPENAI_PROVIDER=vllm LOCAL_ANALYZER_MODEL_ID=$NAME INFERENCE_ANALYZER_MODEL=$NAME
export LOCAL_ANALYZER_APP_NAME="ARC3 Agent Harness" LOCAL_ANALYZER_API_KEY=none
export ARC3_REASONING_HISTORY_KEY=reasoning_content LOCAL_ANALYZER_ENABLE_THINKING=true
export LOCAL_ANALYZER_TOOL_STEPS=0 LOCAL_ANALYZER_TOOL_TIMEOUT=60 LOCAL_ANALYZER_YIELD_SECONDS=0 LOCAL_ANALYZER_YIELD_TOKENS=2048
export LOCAL_ANALYZER_TEMPERATURE=0.7 LOCAL_ANALYZER_TOP_P=0.95 LOCAL_ANALYZER_TOP_K=20
export LOCAL_ANALYZER_CONTEXT_WINDOW=$(( (116+16)*1024 )) LOCAL_ANALYZER_MAX_OUTPUT=$(( 16*1024 ))
export ARC3_CONTEXT_DRAIN_TOKENS=$(( 58*1024 )) ARC3_HISTORY_ASSISTANT_TURNS=150 ARC3_HISTORY_TURN_DRAIN=30 ARC3_HISTORY_DRAIN_COALESCE=1
export LOCAL_ANALYZER_TOOL_OUTPUT_TOKENS=3072 ARC3_MIDDLE_TRUNCATION=1 ARC3_ACTION_ECHO=1
export ARC3_EXPLAIN_GAMEPLAY_CHANGED=1 ARC3_NEW_CHANGED_PROMPTS=1 ARC3_LEVEL_TRANSFER_GUIDANCE=1 ARC3_ACTION_INFO=1
export ARC3_DEDUPE_MULTICALL_LINE=1 ARC3_FRAME_DIFF_HINT=1
export MULTIMODAL_CONTEXT="" ARC3_ANIMATION=1
export ARC3_GUARDS_FROM_LEVEL=2 ARC3_BATCH_NOOP_BLOCK=1 ARC3_STALE_STATE_BLOCK=1 ARC3_MEMORY_SECTIONS=off
export ARC3_PERSISTENT_FUNCTIONS=1 ARC3_PERSISTENT_FUNCTIONS_SCOPE=game ARC3_PERSISTENT_FUNCTIONS_IMPORTS=1 EXPOSE_UNDO=on
export RECORDINGS_DIR="$OUT/$RUN/recordings"
export PYTHONPATH="$HARNESS"

cd "$HARNESS"
T0=$(date +%s)
"$VENV/bin/inference-taaf-run" --game "$GAMES" --environments-dir "$ENVS" \
  --experiments-dir "$OUT" --run-name "$RUN" \
  --max-actions "$MAXACT" --max-generated-tokens-per-game "$MAXTOK" --max-runtime-minutes 600 \
  --n-passes "$NPASS" --concurrent-jobs "$CONC" \
  --agent inference --model "$NAME" --analyzer-timeout 900 \
  --deployment-target inline --deployment-wait --save-request-logs 2>&1 | tee "$OUT/logs/${RUN}.run.log"
echo "wallclock_s=$(( $(date +%s) - T0 ))" | tee -a "$OUT/logs/${RUN}.run.log"
