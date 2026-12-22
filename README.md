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

`ai.py` implements a tiny AlphaZero-style value network with no third-party
dependencies. It encodes a normalised position as 84 features: eight per-file
blocks (pawn presence and furthest progress for both sides), aggregates for
material, progress, passed pawns, promotion threats and en passant, tactical
terms such as capturable, hanging, blocked, advanceable and promotion-ready
pawns, available en passant captures, and race distance, plus v3 race and
structure terms (clear-file and passed-pawn race distances, race-winner flag,
defended/double-push/mobility counts, stacked and isolated files) and v4
terms (own/opponent unstoppable-passer flags, best attacked-pawn progress,
second-most-advanced pawns, opponent two-away count, clear-file race win
flag, clean passed pawns, opponent immobile pawns). Model version 3 feeds the
features through two 32-unit tanh hidden layers (84→32→32→1); version 2
supports a single 32-unit hidden layer (84→32→1).
Both output the probability (0 to 1) that the side to move wins. To choose a
move it runs an iterative-deepening alpha-beta search with a transposition
table (the pure-Python path also uses principal-variation search) and no
artificial depth cap at play time: iterative deepening keeps increasing depth
until the per-move time limit expires or the sound `remaining_play_bound`
(sum of pawn distances to promotion) is reached, at which point the game is
exhaustively solved. With the Numba backend, from about ply 8 the
`make_chooser` exact-gate also attempts a bounded (20k-node, persistent-TT)
exact win/draw/loss proof; when the side to move is proven winning it plays the
solver's winning move, otherwise it falls back to search (the exact gate is
enabled by default, controllable via `make_chooser(..., exact_gate=True)`,
and is Numba-only). Search uses the network as the leaf evaluator, inline
capture/promotion-first move generation, canonical en passant handling,
immediate-win detection, and geometric unstoppable-passer features; terminal
wins score 1.0 and no-legal-move draws score 0.5 (only immediate promotion is
treated as a proven unstoppable win). Values are discounted by
`1 - win_delay_penalty` per ply (default
`0.02`) so faster wins score higher than slower ones. `search_depth=1`
reduces this to evaluating every legal successor position and picking the one
giving the mover the highest win probability. When playing Black it also
chooses the starting position from Black's perspective (`1 - P(White wins)`):
`choose_gaps` evaluates all 64 White-gap/Black-gap combinations (with 1-ply
network evaluation by default, used for training), while gameplay gap
selection (`make_gap_chooser`, `DEFAULT_GAP_SEARCH_DEPTH = 2`) evaluates the
32 canonical gap pairs with horizontal-mirror averaging and a shared
transposition table.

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
default). The first cold Numba run compiles and caches the search kernels in
the background (~5s once; cached search kernels load in ~0.1–0.3s); the
uncached recursive exact-gate kernel compiles separately in the background
(~3s once per process) and the exact gate stays disabled until it is ready.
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
The shipped `ai_model.json` is a compact `version=2` one-hidden-layer
network (84→32→1, about 54 KB) using the v4 feature set. It was warm-started
from the previous shipped 77-feature depth-3 lineage weights mapped into the
84-feature layout (unchanged columns copied; replacement/appended columns
zeroed), fine-tuned for 1,500 generations, continued for 2,000 more, then
3,000 more with softmax exploration (temperature 0.10→0.015), EMA decay
0.995, a 100,000-position replay buffer, cosine learning rate 0.001→0.0002,
TD(λ)=0.9, AdamW, round-robin gap scheduling, and `win_delay_penalty=0.0`.
At evaluation settings (6-ply search, `win_delay_penalty=0.02`, exact
endgame solving, balanced 128-game matches covering all 64 gap pairs with
both colours) it beat the exact previous 77-feature checkpoint 74–54
(57.8%), the 2,000-generation continuation beat the prior 84-feature model
77–51 (60.2%, 95% CI [51.5, 68.2]), and the final 3,000-generation
continuation beat that model 70–58 (54.7%); a 256-game confirmation with
seeded 2-ply opening perturbations was 129–127 (50.4%, 95% CI [44.3, 56.5])
and the newer model was kept. Model files accept schema `version=3` (two
hidden layers) and `version=2` (one hidden layer), both with the current
84-feature input; other versions or widths are rejected on load.

Training lineage of the shipped model: the original 77-feature lineage had
2,000 base generations plus 1,500 `c_replay_long` generations (3,500 total);
after switching to the 84-feature v4 set it was trained for 1,500
(`c3_features_v4`) + 2,000 (`c4_features_v4`) + 3,000 (`c5_features_v4`)
generations. That is **6,500 generations of v4-feature training** on top of
the 3,500-generation 77-feature lineage — **10,000 generations total** in the
shipped model's lineage. (The non-promoted `c2_replay_long` run is not part
of this lineage.)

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
compact JSON model file (`ai_model.json` is about 54 KB, well under 1 MB).
Note that `train.py --model PATH` is an **output** path and trains a fresh
two-hidden-layer (version 3) network; the shipped one-hidden-layer
(version 2, 84-feature) model is trained/continued with the Numba 1-layer
trainer in `research-findings/scale_2k/train_1layer.py`. To plug the model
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

Open `game.html` for a browser replay of a 29-ply self-play game from the
shipped v4-feature checkpoint using Numba-accelerated search (3s/move,
remaining-bound cap, exact proof gate), 2-ply gap choice, and the win-delay
penalty. Black chose gaps `DA` (White missing `d`, Black missing `a`), and
White won by promoting on `d8` on ply 29.

## Tests

```bash
python3 -m unittest -v
```
