#!/bin/bash
set -euo pipefail
BASE=/Users/manthan/Desktop/ai-pawn-race/research-findings/ablations
PY=/Users/manthan/Desktop/ai-pawn-race/.venv/bin/python
SCRIPT=/Users/manthan/Desktop/ai-pawn-race/research-findings/ablations/eval_shipped.py
NUMBA_NUM_THREADS=1 NUMBA_CACHE_DIR=$BASE/cache_eval $PY -u $SCRIPT \
  --a a_softmax $BASE/a_softmax/model.json \
  --a b_ema $BASE/b_ema/model.json \
  --a c_replay_long $BASE/c_replay_long/model.json \
  --a d_d6_polish $BASE/d_d6_polish/model.json \
  --a base_d3l1 /Users/manthan/Desktop/ai-pawn-race/research-findings/scale_2k/d3_1layer/model.json \
  --games 128 --depth 6 --workers 4 --out $BASE/eval_vs_shipped.json
