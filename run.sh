#!/usr/bin/env bash
# LogPrune runner

set -e

TARGET="${1:-Apache}"

export WORD_SPLIT=1
export ONLY_WORD=1
export LOOP_SPLIT=1
export MAX_CLUSTERS=2000
export BATCH=400
export BIG_PROMPT_CHAR_BUDGET=500000
export TOP_BIG=20000
export LLM_RETRIES=30
export LLM_TIMEOUT=240
export ONLY_ROUND1=1
export PROMPT_VARIANT=conv
export CONV_SET=clean
export CONV_RULES=1,2,3,4,5,6,8
export SPLIT_IMPURE=1
export NO_LOCAL_MODEL=1
export GATE_MODE=c1
export OPS=C
export PRED_DIR="${PRED_DIR:-_pred}"
export USAGE_OUT="${USAGE_OUT:-_pred_usage}"
export LOGPRUNE_GT="${LOGPRUNE_GT:-dataset}"

if [ "$TARGET" != "all" ]; then
  export ONLY_DS="$TARGET"
fi

python run.py
