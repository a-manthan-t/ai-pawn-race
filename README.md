# Pawn Race (Python bitboard rules engine)

A Python port of the bitboard Pawn Race rules and stdin/stdout protocol from
the Kotlin reference. `pawnrace.py` is the rules and protocol layer; move
selection and gameplay search live in `ai.py`, and self-play training lives
in `train.py`. Requires Python 3.12 or newer (tested on Python 3.14).

## Rules

- Pawns only, 7 per side; Black chooses one missing pawn file for each side.
- White moves first.
- Normal pawn moves, double pushes from the starting rank, diagonal captures,
  en passant, and first promotion wins.
- No legal move (including losing all pawns) is a draw.

## Protocol

```bash
python3 pawnrace.py W   # engine plays White
python3 pawnrace.py B   # engine plays Black
```

- If playing Black, the engine prints its gap choice (White's gap first, then
  Black's). `pawnrace.py` on its own is rules-only and uses the placeholder
  `AA`; `ai.py play B` evaluates the 32 canonical mirror-averaged gap pairs
  and announces its best choice.
- Both sides read the confirmed gap line from stdin.
- White moves first. Quiet moves are written as `a4`; captures as `axb4`
  (including en passant). The engine prints each of its moves on its own line.
- `pawnrace.py` has no built-in move chooser; use `ai.py play W|B` to play
  with the AI. Calling `pawnrace.py` directly exits with a message on its turn.

## Engine hooks

`play_game` accepts keyword-only callbacks:

```python
def choose_move(us: int, them: int, ep: int) -> tuple[int, int, int]:
    ...

def gap_chooser() -> str:  # only called when playing Black
    ...
```

The state is `(us, them, ep)`: normalised 64-bit bitboards where `us` is the
side to move moving towards rank 8, and `ep` is the en passant target bit.
Return a move from `generate_moves(us, them, ep)` as
`(from_bit, to_bit, flags)`. `gap_chooser` returns two letters: White's
missing file followed by Black's. `ai.make_gap_chooser(model)` returns a
gap chooser using the 32-pair mirror-averaged fast evaluation (`choose_gaps`
still exposes the full 64-pair API for training and explicit calls). Without
`gap_chooser`, Black announces `DEFAULT_GAPS` (`AA`). The module's default
`choose_move` raises `NotImplementedError`.

## AI (`ai.py`)

Core gameplay in `ai.py` has no required third-party dependencies. When
NumPy + Numba from `requirements.txt` are installed in a virtual environment,
play-time search uses the built-in Numba-accelerated implementation in
`ai.py` (a cached, cancellable iterative search with persistent per-game
tables, enabled by default); without them it falls back to the pure-Python
search. Self-play training in `train.py` uses the same optional NumPy +
Numba stack with a pure-Python fallback.

`ai.py` implements compact AlphaZero-style value networks with no third-party
dependencies. The shipped `version=5` model (`SparseSCReLUNetwork`, 925
sparse binary inputs, 192 effective mirror-symmetric SCReLU hidden units, and
four phase-bucketed output heads) is a 100% sparse NNUE: 96 pawn-square bits
for both sides, 96 passed-pawn square bits, 15 material-difference buckets,
48 blocked/capturable/hanging count buckets, 62 clear/passed race-distance
buckets, and 608 exact two-pawn interaction patterns (horizontal, vertical
and both diagonals). Horizontal-mirror weight sharing is enforced exactly by
storing half-width hidden weights and evaluating both a position and its
mirror; only the active sparse feature ids are scanned at inference. Sparse
inference is int16-quantized on load (hidden weights/bias and bucket output
weights; default scale 255, reduced automatically if weights are too large),
with matching integer math in both the pure-Python and Numba paths; the JSON
model file keeps float master weights. The
archived `version=4` model (`HybridSCReLUNetwork`, `180→256→1` with SCReLU
activation) remains supported and combines 96 binary pawn-square inputs with
84 handcrafted v4 features; `version=3` feeds the 84 v4 features through two
32-unit tanh hidden layers (84→32→32→1); `version=2` supports a single
32-unit tanh hidden layer (84→32→1). All output the probability (0 to 1) that
the side to move wins.

To choose a move, `ai.py` runs iterative-deepening alpha-beta search with
principal-variation search (PVS), aspiration windows (`delta=0.06` from depth
3), a 2-tier depth-independent transposition table (`1<<19` slots:
depth-preferred + always-replace with `stored_depth >= depth`), a separate
`1<<20`-entry leaf cache, a history heuristic with gravity/malus, and
incremental board NNUE accumulators (for `version=4` models and for the
int16 original/horizontal-mirror weight stacks of `version=5`, whose leaves
add only the extra sparse features `>= 96` and accumulate the quantized
SCReLU output in int64). With the
Numba backend, search also enables selective extensions: a capture/promotion
quiescence horizon (up to 4 plies), late-move reductions (LMR) on quiet late
moves, reverse-futility pruning (RFP) at depth 1–2, and shallow futility
pruning (FP), with pruned lines kept out of the transposition table so
early cutoffs do not pollute the stored bounds. Play-time search has no
artificial depth cap: iterative deepening runs until the per-move time limit
expires or the sound `remaining_play_bound` (sum of pawn distances to
promotion) is reached. With the Numba backend, from about ply 5
(`EXACT_GATE_MIN_PLY = 5`) the `make_chooser` exact gate attempts a bounded
(`500,000`-node, time-capped at `min(0.60s, 0.20 * time_limit)`) exact W/L/D
proof using a cached iterative solver with a lean dual-kind DF-PN fallback
seeded from the exact table and bounded child-win checks; on a proven win it
plays the winning move, and on a proven draw it swaps away if the search move
would hand the opponent a proven win. Search uses canonical en passant
handling, immediate-win detection, and a draw-rule-sound multi-ply
unstoppable-passer proof; terminal wins score 1.0 and no-legal-move draws
score 0.5. Values are discounted by `1 - win_delay_penalty` per ply (default
`0.02`) so faster wins score higher than slower ones. `search_depth=1`
reduces this to evaluating every legal successor position and picking the one
giving the mover the highest win probability. When playing Black it also
chooses the starting position from Black's perspective (`1 - P(White wins)`):
`choose_gaps` evaluates all 64 White-gap/Black-gap combinations (with 1-ply
network evaluation by default, used for training), while gameplay gap
selection (`make_gap_chooser` and `_GameChooser.choose_gaps`,
`DEFAULT_GAP_SEARCH_DEPTH = 7`) uses Numba-accelerated iterative deepening
sharing the game's transposition table, mirror averaging over the 32
canonical gap pairs, and `32@d4 → 12@d5 → 6@d6 → 3@target` successive
halving.

`make_chooser` keeps one transposition table, move-hint table and leaf memo
across every move of a game (bounded at 250,000 dict entries each in pure
Python, or fixed-size Numba arrays in `ai.py`) so each search starts
warm instead of rebuilding from scratch. It also bounds every own-turn search
with a per-move time limit (default 3 seconds; iterative deepening returns the
best move from the last completed depth, so a move is always produced
promptly) and ponders in a background thread on the opponent's turn using the
same shared tables (enabled by default; pass `ponder=False` to `make_chooser`
or `--no-ponder` to the CLI to disable it). Pondering has no depth cap and is
cleaned up before each own move and cooperatively cancelled through a
`threading.Event`. The `ai.py play` CLI also accepts `--time-limit SECONDS`
and `--no-numba`:

```bash
python3 ai.py play W --model ai_model.json --time-limit 3
python3 ai.py play B --model ai_model.json --time-limit 3 --no-ponder
python3 ai.py play W --model ai_model.json --no-numba
```

`run.py` is a small referee for two engine processes: it mediates the gap
line, validates moves, and enforces a response timeout (5 seconds by
default). The first cold Numba run compiles and caches both the search and
iterative exact/DF-PN kernels in the background; subsequent warm starts load
the cached search kernels in ~0.1s and the cached exact/DF-PN kernels in
~0.01s.
While a cold compile is in flight, the first move falls back to pure Python
within the normal 3s budget and pondering waits so compilation is not
starved. `run.py` allows a longer startup timeout for Black's gap line and
White's first reply (`--startup-timeout`, default at least 10s); a process
that exits very early during a cold compile may not persist the full kernel
cache for the next run:

```bash
python3 run.py                                  # shipped model plays itself
python3 run.py --white-model a.json --black-model b.json --timeout 5
```

## Training (`train.py`)

Training is self-play reinforcement learning: the same network plays both
sides of games against itself (including Black's start-position choice) with
epsilon-greedy exploration (epsilon annealed from 0.35 to 0.10 by default) and
records every visited position. Positions are labelled with untruncated
lambda-returns (`td_lambda` defaults to `0.9`, blending network bootstraps
from later positions with the final outcome; `1.0` is Monte Carlo and `0.0`
is one-step TD) discounted by `1 - win_delay_penalty` per ply
(`--win-delay-penalty`, default `0.02`). The resulting examples (plus
left-right mirrors) go into a 20,000-position replay buffer; each generation
samples 2,000 positions from it and updates the network with AdamW (decoupled
weight decay) to fit those targets using binary cross-entropy loss. Training
uses 1-ply alpha-beta self-play move selection by default
(`--search-depth`, default `1`); `--max-plies` caps each self-play game
(default `200`). With NumPy and Numba installed, `train.py` runs self-play
through a compiled Numba kernel (parallel across games with a fixed-size
transposition table) and vectorized NumPy batch fits; without them it falls
back to the pure-Python implementation.
Optional training upgrades include cosine learning-rate annealing with
`--lr-end`, round-robin gap scheduling with `--round-robin-gaps`, and
parallel self-play worker processes with `--workers`. Worker processes use
the spawn start method on macOS, so they require running from a script file
(not stdin/REPL) and do not inherit in-process monkeypatches; use `workers=1`
for patched/in-process runs. The training CLI in `train.py` (the training
entry point moved here from `ai.py train`) also exposes `--td-lambda`,
`--epsilon-start`/`--epsilon-end`, and periodic checkpoints via
`--checkpoint-dir` and `--checkpoint-every`.
The shipped `ai_model.json` is a `version=5` sparse-only symmetric SCReLU
network (`925` sparse features, 192 effective hidden units, about 907 KB)
trained from scratch under the no-legal-move=draw rule on a fresh
**10,000-generation-equivalent 400,000-game** self-play dataset (`290,816`
depth-3 + `109,184` depth-4) generated with the archived `version=4`
`7056616` baseline, mixed with the older clean replay pool and Track D
exact/d6/d8 distillation overlays. Training used horizontal-mirror weight
sharing, phase-4 buckets, `3×` loss weighting on plies 0–8, blended
outcome+search targets on plies 0–10, decoupled AdamW (`wd=1e-3`), cosine
learning-rate schedules, and EMA (`0.999`). Under balanced production
selective-search matches against the archived `7056616` model it scored
**82–1–45 (64.5%)** at `d6` and **74–5–49 (59.8%)** at `d7` (128 games at
each depth across canonical + perturbed openings), with fixed-depth-8 sparse
search about 2.5× faster than the dense hybrid in the same check. A separate
pure from-scratch online depth-3/4 self-play trainer with the 200k-position
replay buffer is archived at `research-findings/round3/sparse_only/`. Model
files accept schema `version=5` (`925`-input sparse symmetric SCReLU),
`version=4` (`180`-input hybrid SCReLU), `version=3` (`84`-input two hidden
layers), and `version=2` (`84`-input one hidden layer); other versions or
widths are rejected on load.

(Historical note: the previous shipped `c5_features_v4` `version=2` model
remains archived at `research-findings/ablations/c5_features_v4/model.json`;
its original trainer `research-findings/scale_2k/train_1layer.py` predates
the no-legal-move=draw rule and is kept for historical reproducibility only.)

```bash
# Optional training venv (required for NumPy/Numba acceleration)
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Quick run (default depth 1; ~1.2 seconds in the venv)
python3 train.py --generations 20 --games 30 --model ai_model.json
# Longer run (~31 seconds in the venv at depth 1; depth 3 is ~3 minutes)
python3 train.py --generations 800 --games 40 --seed 123 \
    --learning-rate 0.005 --lr-end 0.0003 --epsilon-end 0.05 \
    --win-delay-penalty 0.0 --round-robin-gaps \
    --checkpoint-dir checkpoints --checkpoint-every 100 --model ai_model.json
python3 ai.py play W --model ai_model.json
python3 ai.py play B --model ai_model.json
```

Training shows an in-place progress bar (in a terminal) with the generation
count, loss, epsilon, elapsed time, and estimated time remaining; when stdout
is redirected it prints one log line per generation instead. It writes a
compact JSON model file (`ai_model.json` is about 907 KB, under 1 MB).
Note that `train.py --model PATH` is an **output** path and trains a fresh
two-hidden-layer (version 3) network; the shipped sparse `version=5` model is
trained with `research-findings/round3/sparse_only/train_sparse.py` (and the
archived pure online depth-3/4 self-play trainer
`research-findings/round3/sparse_only/train_sparse_online_depth.py`). To plug the model
into `pawnrace.play_game` directly:

```python
import sys

import ai
import pawnrace as pr

model = ai.ValueNetwork.load("ai_model.json")
with ai.make_chooser(model) as chooser:  # 3s limit + background pondering
    pr.play_game(
        "B",
        sys.stdin,
        sys.stdout,
        chooser=chooser,
        gap_chooser=ai.make_gap_chooser(model),
    )
```

## Demo

Open `game.html` for a browser replay of a 25-ply production self-play game
from the shipped `version=5` sparse-only symmetric SCReLU model using
Numba-accelerated search (3s/move, 2-tier TT, PVS, history, incremental
quantized board accumulators, selective QS/LMR/RFP/FP, ply-5 exact W/L/D +
DF-PN gate), and the win-delay penalty. The demo uses gaps `AG` (White
missing `a`, Black missing `g`), and White won by promoting on `b8` on ply 25.

## Tests

```bash
python3 -m unittest -v
```

## Round 3 notes

The Numba search gained selective-search pruning (quiescence, LMR, RFP, FP)
plus the speed fixes (branchless float32 SCReLU and sparse v4 feature
updates), while the exact W/L/D gate was tightened with exact-table seeding
and child-win checks. A fresh parallel head-to-head benchmark of the
implementation against commit `7056616` (same model) scored **69.9%** at
`0.05s/move` (128 games), **71.5%** at `0.10s/move` (128 games), and **60.2%**
at fixed depth 6 (64 games), with `d8` search **5.13× faster** and deeper
time-limited search (`9.81` vs `7.59` average completed depth at `0.10s`).
The Track D candidate model (`research-findings/round3/model_v5/`) improved
held-out value BCE but did not replicate its earlier custom-harness match
edge under live production selective search; it remains archived. The
shipped model is now the sparse-only `version=5` network described above,
trained on a fresh 400,000-game self-play dataset with Track D's pairwise
features, exact mirror weight sharing, phase buckets, and distillation
labels; it beat the archived `7056616` model in production matches while
being substantially faster at fixed depth. The at-3s/move comparison of the
improved engine vs `7056616` (same dense model) reached average completed
depth **14.94 vs 11.44** and scored **11–1–4 (71.9%, +163 Elo)** in a
preliminary 16-game match, with a sample 3s game saved under
`research-findings/round3/sparse_only/` and the temporary benchmark output.
