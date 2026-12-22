#!/bin/bash
set -u
BASE=/Users/manthan/Desktop/ai-pawn-race/research-findings/scale_2k/d3_1layer/model.json
OUT=/Users/manthan/Desktop/ai-pawn-race/research-findings/ablations
PY=/Users/manthan/Desktop/ai-pawn-race/.venv/bin/python
SCRIPT=/Users/manthan/Desktop/ai-pawn-race/research-findings/scale_2k/train_1layer.py
COMMON="--out-dir $OUT --games 40 --learning-rate 0.001 --lr-end 0.0002 --init-model $BASE"

NUMBA_NUM_THREADS=2 NUMBA_CACHE_DIR=$OUT/cache_a $PY -u $SCRIPT --run-name a_softmax --search-depth 3 --generations 1000 --checkpoint-every 250 --exploration softmax --temperature-start 0.10 --temperature-end 0.015 --epsilon-start 0.05 --epsilon-end 0.05 --seed 101 --log-every 100 $COMMON > $OUT/a_softmax.log 2>&1 &
P1=$!
NUMBA_NUM_THREADS=2 NUMBA_CACHE_DIR=$OUT/cache_b $PY -u $SCRIPT --run-name b_ema --search-depth 3 --generations 1000 --checkpoint-every 250 --exploration epsilon --epsilon-start 0.05 --epsilon-end 0.05 --ema-decay 0.995 --seed 102 --log-every 100 $COMMON > $OUT/b_ema.log 2>&1 &
P2=$!
NUMBA_NUM_THREADS=2 NUMBA_CACHE_DIR=$OUT/cache_c $PY -u $SCRIPT --run-name c_replay_long --search-depth 3 --generations 1500 --checkpoint-every 500 --exploration softmax --temperature-start 0.10 --temperature-end 0.015 --epsilon-start 0.05 --epsilon-end 0.05 --ema-decay 0.995 --replay-size 100000 --seed 103 --log-every 250 $COMMON > $OUT/c_replay_long.log 2>&1 &
P3=$!
NUMBA_NUM_THREADS=2 NUMBA_CACHE_DIR=$OUT/cache_d $PY -u $SCRIPT --run-name d_d6_polish --search-depth 6 --generations 50 --checkpoint-every 25 --exploration softmax --temperature-start 0.08 --temperature-end 0.015 --epsilon-start 0.05 --epsilon-end 0.05 --ema-decay 0.99 --learning-rate 0.0005 --lr-end 0.0001 --seed 104 --log-every 5 $COMMON > $OUT/d_d6_polish.log 2>&1 &
P4=$!
wait $P1; R1=$?
wait $P2; R2=$?
wait $P3; R3=$?
wait $P4; R4=$?
echo "exits $R1 $R2 $R3 $R4"
