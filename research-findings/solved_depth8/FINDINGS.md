# Exploiting Solvedness After ~8 Plies in Pawn Race

## Question & Success Metric

How can search and training exploit the observation that Pawn Race positions are
effectively solved after ~8 plies (`NOTE.md`)? Specifically:

1. Should self-play stop at solved/near-solved positions, and how should
   trailing positions be labelled?
2. Can solved positions give exact/hard labels or auxiliary targets that speed
   learning?
3. Should training games be truncated/collapsed, or replay/data budget
   concentrated on unresolved positions?
4. How can solvedness be detected cheaply and **soundly**, and what strength /
   compute trade-offs result?
5. What is the training compute distribution across game phases, and how much
   compute is spent after the game is decided?

**Metric for "better":** equal or higher shipped-settings strength
(`d6`, `win_delay_penalty=0.02`, `exact_endgame=True`, balanced 128-game
matches) with less self-play/training compute and/or better value calibration,
using a feasible pure-Python/Numba implementation.

**Out of scope:** feature engineering for the value network (owned by the
`features_v4` study); changing the rules/protocol; modifying project source or
`ai_model.json`.

---

## Environment & Repository State

- **Python / packages:** Python `3.14.5` (`.venv/bin/python`), NumPy `2.5.5`,
  Numba `0.68.1`.
- **Hardware:** Apple M2, 8 CPUs, 16 GB RAM.
- **Git:** at spawn `master` was at `4296b09` with uncommitted changes in
  `README.md`, `ai.py`, `game.html`, `run.py`, `test_ai.py`, `test_run.py`,
  `train.py`. **During this session another agent committed those changes and
  further promoted a v4 feature model** (`655b8fc`, `205dc0c`; current HEAD
  `205dc0c`, live `ai_model.json` hash `a1af220e…`). `numba_play.py` was
  removed/merged into `ai.py` while experiments ran.
- To keep measurements reproducible against the model/source specified by the
  task, all scripts import a pinned snapshot under
  `research-findings/solved_depth8/snapshot/` (copied before the promotions;
  SHA-256 and working-tree status in `snapshot/PROVENANCE.txt`). Snapshot
  hashes: `ai.py 55195564…`, `train.py 7ed1835d…`, `pawnrace.py dca23391…`,
  `ai_model.json eae07b8d…` (1-layer 77→32→1 shipped model),
  `scale_2k/train_1layer.py eb0154b1…`. All numbers in this report are for
  that snapshot; the algorithm-level findings (remaining-bound cap, exact W/L
  gate, compute distribution) are model-independent, but the size of the
  exact-gate strength gain should be re-measured against the newer v4 shipped
  model/features. No project source file was modified by this research.
- **All paths below refer to the snapshot unless noted:** e.g.
  `snapshot/ai.py:1999` is the pure-Python iterative-deepening loop; the live
  `ai.py` has the same structure at the pinned state.
- **Artifacts:** `research-findings/solved_depth8/{scripts,results,snapshot}/`.
  Randomised/timed measurements ran when another process may have shared the
  machine; deterministic work counts were added specifically to avoid relying
  on noisy wall-clock timings.

---

## Method & Definitions

We prototyped a model-independent exact win/loss solver
(`exact_lib.py`, Numba, state-keyed TT, reuses `train.py` move
generation/canonical EP/immediate-win/unstoppable-passer helpers). It computes
whether the side to move forces a win (1) or loss (0), with a node budget.

Sound facts used:

- **Remaining-play upper bound** (`exact_lib.remaining_bound`): sum over all
  pawns of rank distance to promotion (white `7-rank`, black `rank`). Initial
  position = `84`. Every move reduces the sum by at least 1 (captures reduce it
  by more), so the game ends within this many plies. If a full-window search
  completes at depth `>= remaining_bound`, no network leaf was evaluated and
  the result is exhaustive minimax (exact W/L).
- **"Post-decision"/"exactly solved"** in the tables means the exact solver
  finished within the stated node budget (cold = fresh TT per position;
  warm/persistent = TT retained across positions/games, as a real tablebase
  would). We report budgets because the exact W/L cost falls steeply with ply.
- **Soundness checks:** on 298 sampled late positions (ply>=12), exact solver
  with and without the `_unstoppable_win_plies` proof agreed 298/298 and matched
  the 2M-budget result; over 1,228 strong-game transitions there were zero
  "loss position followed by solved loss" contradictions; exact results
  matched the eventual strong-game winner on 1,289/1,292 solved positions
  (99.77%; the 3 differences are explainable as strong-search blunders at
  ply 5–7, not solver contradictions).

---

## Measured Findings

### 1. Solvedness holds across all balanced openings; exact solve cost collapses

**Strong play (shipped 1-layer model, 0.25 s/move, ~0.5s budget analogy to the
note's 3 s/move; 64 games = 32 canonical openings × both colours; 1,719
positions; cold exact solver with 2M-node budget per position):**
`results/exp1_strong_025_summary.json`, `results/exp1_strong_025.npz`.

| Ply | Mean pawns | Mean remaining bound | Mean completed depth (shipped search) | Mean move time | Exact solved (cold, <=2M) | Exact solved <=20k | Exact solved <=200k | Unstoppable proof |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 14.0 | 84.0 | 6.7 | 255 ms | 0.0% | 0.0% | 0.0% | 0.0% |
| 5 | 13.9 | 74.7 | 10.6 | 256 ms | 14.1% | 0.0% | 3.1% | 0.0% |
| 6 | 13.8 | 73.1 | 13.6 | 255 ms | 39.1% | 0.0% | 6.2% | 0.0% |
| 7 | 13.8 | 71.5 | 17.3 | 255 ms | 82.8% | 0.0% | 18.8% | 0.0% |
| 8 | 13.7 | 69.8 | 27.8 | 255 ms | 96.9% | 4.7% | 46.9% | 0.0% |
| 9 | 13.5 | 68.1 | 77.4 | 254 ms | 100.0% | 18.8% | 78.1% | 0.0% |
| 10 | 13.3 | 66.4 | 141.5 | 255 ms | 100.0% | 48.4% | 90.6% | 0.0% |
| 11 | 13.1 | 64.4 | 339.9 | 256 ms | 100.0% | 62.5% | 100.0% | 0.0% |
| 12 | 12.9 | 62.5 | 574.2 | 255 ms | 100.0% | 84.4% | 100.0% | 0.0% |
| 14 | 12.1 | 57.9 | 1,645 | 256 ms | 100.0% | 100.0% | 100.0% | 0.0% |

Aggregate:

| Exact budget (cold TT) | Plies exactly solved | Mean first ply from which all remaining plies solved | Post-decision ply fraction |
|---:|---:|---:|---:|
| 5,000 | 54.6% | 12.25 | 54.4% |
| 20,000 | 59.7% | 10.89 | 59.5% |
| 50,000 | 62.8% | 10.08 | 62.5% |
| 200,000 | 68.1% | 8.59 | 68.0% |
| 2,000,000 | 75.2% | 6.67 | 75.2% |

- All 64 games had **every** remaining ply exactly solvable from some point
  (mean first ply 6.7 at 2M, 8.6 at 200k, 10.9 at 20k, 12.25 at 5k).
- Mean completed depth races from 17 at ply 7 to 77 at ply 9, 142 at ply 10,
  and up to 678,656 (max) while **move time stays at the full 0.25 s limit**
  after solvedness (mean 245.7 ms over all plies). Depth racing alone is not a
  sound exactness certificate, but it coincides with the exact-solver result.
- Existing sound detectors (`EXACT_ENDGAME_MAX_PAWNS=4`, unstoppable passer)
  fire much later than exact solvability: pawns are still ~10–13 through
  ply 16, and unstoppable proof is 0% until ply 16, 20% at ply 22, 49% at
  ply 25.

**Training-like self-play distribution:** 512 fresh games at depth 3, softmax
temp 0.03, epsilon 0.05, shipped model (`results/exp2_d3_t003_summary.json`).
Here exact-solve analysis used a **persistent/warm TT across the 512 games**
(per-thread TT retained; optimistic relative to cold exp1 but realistic for a
tablebase integrated into training).

| Exact budget | Exact-solved positions | Mean first all-solved ply | Post-decision ply fraction |
|---:|---:|---:|---:|
| 2,000 | 65.0% | 10.06 | 61.8% |
| 5,000 | 65.9% | 9.48 | 64.0% |
| 20,000 | 67.6% | 8.72 | 66.9% |
| 200,000 | 71.1% | 7.64 | 71.0% |

Training-game/strong-game solvedness is similar by count (~60–75% of plies),
but note that "post-decision" positions are **not** 70% of compute — see §2.

### 2. Training compute distribution: tail is cheap; truncation is a net loss

Deterministic instrumented search (`work_lib.py`: counts recursion nodes and
MLP leaf evaluations, clears TT every 40-game generation like
`train_1layer`, depth 3 softmax temp 0.03/0.10; `results/exp3_work_profile.json`):

| Ply band | Leaf-eval share (d3, temp 0.03) | Node share | Leaf share (d3, temp 0.10) | Leaf share (d1, eps 0.10) |
|---|---:|---:|---:|---:|
| 0–7 | **84.4%** | 80.5% | 82.4% | 57.2% |
| 8–11 | 10.1% | 10.8% | 11.3% | 20.5% |
| 12–15 | 4.1% | 5.3% | 4.6% | 12.4% |
| 16–19 | 1.3% | 2.3% | 1.4% | 6.2% |
| 20–23 | 0.2% | 0.8% | 0.3% | 3.0% |
| 24+ | ~0.0% | ~0.3% | ~0.0% | 0.8% |

- Per ply, mean leaf evaluations drop from ~609 (plies 0–7) to ~146 (8–11),
  59 (12–15), 19 (16–19), 3.6 (20–23), 0.2 (24+). The tail is cheap because
  branching collapses and depth-3 search hits terminal/proven/TT states.
- **One-generation split** (`results/exp3_compute.json`,
  `results/exp3_compute_t1.json`): self-play simulation is ~95–98% of training
  time; fitting 2,000 replay examples (1 epoch, batch 32, 1-layer) is only
  ~5.6 ms/generation vs ~100–200 ms self-play. In the 300-gen A/B (§5), totals
  were sim 112.8 s vs fit 2.3 s (97.6% / 2.0%).
- **Truncation cost/benefit** (`exp6_truncation_timing.py`, 512 games, 2
  threads, persistent exact TT across 40-game gens, TT cleared per gen):

| Exact trigger | CPU ms/game | Fresh examples/512 games | Mean solved ply | Exact nodes/game | vs baseline |
|---|---:|---:|---:|---:|---:|
| none (baseline, run 1/run 2) | 8.69 / 9.20 | 13,469 | — | 0 | — |
| budget 500, min ply 10 | 8.19 | 6,619 | 11.93 (100%) | 1,042 | ~-6% |
| budget 2,000, min ply 12 | 8.22 | 6,760 | 12.20 (100%) | 548 | ~-6% |
| budget 2,000, min ply 10 | 9.13 | 6,211 | 11.13 (100%) | 2,663 | +2% |
| budget 5,000, min ply 8 | 10.30 | 5,877 | 10.48 (100%) | 14,091 | +15% |

Best case saves ~6% of self-play wall but **halves fresh examples** (because
the game ends at ply ~12 instead of ~26 while per-game solver overhead offsets
the cheap tail). Since self-play is 95%+ of compute and fit is tiny, there is no
large training-compute win from truncation.

### 3. Search-side wins: depth cap and exact proof gate

Currently shipped time-limited search keeps iterating after solvedness until
`time_limit` expires. Two concrete alternatives were prototype-tested against
the same snapshot model at shipped eval settings (depth 6, discount 0.98,
exact endgame <=4):

**A. Stop iterative deepening at `remaining_bound`** (`exp4_depth_cap.py`;
0.25 s/move, same 8 balanced openings):

| Policy | Wall s / 8 games | s/game | ms/move | Moves |
|---|---:|---:|---:|---:|
| unbounded iterative deepening | 53.99 | 6.75 | 244.3 | 221 |
| max_depth = `remaining_bound` | **20.80** | **2.60** | **96.3** | 216 |

**2.6× faster** at 0.25 s/move, with no new solver kernel — only a cheap bound
formula plus a depth-cap check in the iterative-deepening loop. (This is a
measured 0.25 s result; at 3 s/move the fraction of the budget spent after
solvedness is larger, so the saving should be at least as large — estimated.)

**B. Exact W/L proof gate** (`exp4_search_eval.py`, `exp4_audit.py`,
`exp4_timing.py`): before the search, attempt `exact_win_with_move` from
ply >= 8 with a 20k-node budget and a persistent per-game TT; if the side to
move is exactly winning, play the solver's winning move (else fall back to
depth-6 search; `win_only` mode).

- **Baseline d6 audit (64 games, `results/exp4_audit_d6_64.json`):** at 496
  exactly-solved winning positions, baseline d6 kept the win 468 times and
  **blundered 28 times (5.65%)**. This is the direct mechanism for a gain.
- **Balanced 128-game match at shipped d6 settings** (`exp4_search_eval.py`;
  `results/exp4_solved20k_winonly_vs_base_128.json`):
  - solved win-only vs baseline: **73–55 (57.0%, 95% CI [48.4, 65.3])**, 86.0%
    of attempts solved; baseline self-play symmetric match is 64–64.
  - solved both-sides (also play solver's first move when losing): 69–59
    (53.9%, CI [45.3, 62.3]); arbitrary losing move choice gives up ~3pp
    versus falling back to search on lost positions.
  - The 128-game CI includes 50%, so the match alone is suggestive, not
    conclusive; the audit (28/496 blunders fixed), exact-solver soundness
    checks, and paired timing below corroborate the mechanism. Recommend a
    256+ game / stochastic-tiebreak confirmation before promotion.
- **Steady-state timing** (`results/exp4_timing.json`, warm compile):
  - Fixed d6: baseline 0.2035 s/game; solved win-only 0.1971 s/game (-3%);
    solved both 0.1824 s/game (-10%).
  - Time-limited 0.25 s/move: baseline 6.99 s/game; win-only 5.36 s/game
    (1.31× faster); both 2.80 s/game (2.50× faster). Exact solver itself used
    only ~0.01 s total over 8 games; saved time comes from skipping search on
    solved moves.
  - Numba compile cost of the recursive exact kernel is ~2.0 s once per fresh
    process (not cached, following the existing Numba 0.68.1 recursive-cache
    caveat); iterative implementation could reduce this.

### 4. Detector quality: cheap heuristics vs exact proof

On 13,469 training-like positions, labels = exact solvable within 20k nodes
(warm TT, `results/exp2_d3_t003_summary.json`, detector section; all positions):

| Cheap detector | Precision | Recall | Accuracy |
|---|---:|---:|---:|
| depth-3 root score >= 0.99 | 99.7% | 35.4% | 56.3% |
| root score >= nextafter(1) | 99.9% | 30.0% | 52.7% |
| static value \|v-0.5\| >= 0.4 | 99.3% | 63.3% | 74.9% |
| pawn count <= 8 | 100% | 4.7% | 35.6% |
| pawn count <= 6 | 100% | 0.5% | 32.7% |
| **ply >= 10** | **99.1%** | **90.9%** | **93.3%** |
| ply >= 12 | 99.9% | 80.4% | 86.7% |

- Cheap high-precision signals exist (`root_score>=0.99`, `|v-0.5|>=0.4`,
  `ply>=10`), but none is a sound proof; only exact W/L solve or
  `completed_depth >= remaining_bound` is sound. Existing unstoppable and
  <=4-pawn exact endgame detectors are sound but too late for the ply 8–15
  solved zone.
- Exact W/L with budget 20k from ply 8 solved 932/1,090 attempts in d6 audit
  games (85.5%) and the 128-game gate solved 86.0%; 500-node budget from ply 10
  solved 100% of training games by mean ply 11.9.

### 5. Label distillation / replay filtering

**Value errors on solved positions** (`results/exp2_d3_t003.npz`): static model
sign error vs exact result is 10.7% overall (peak ~21–28% at ply 8–10), while
TD-lambda targets still disagree with exact on 4.0% of solved positions.
Errors concentrate where `|v-0.5|` is small (46% sign error for `|v-0.5|<0.1`)
and with 14 pawns (22.8%).

**Offline fine-tune ablation** (`exp5_label_finetune.py`, 384 train / 128
validation games from exp2, 20 generations, LR 3e-4→1e-4; held-out calibration
on solved positions):

| Model | BCE exact (solved) | MSE exact | Sign error | BCE exact (ply 8–12) | Sign error (8–12) |
|---|---:|---:|---:|---:|---:|
| shipped | 0.2259 | 0.0733 | 11.08% | 0.4731 | 24.25% |
| TD fine-tune | 0.2288 | 0.0745 | 11.08% | 0.4797 | 24.09% |
| exact labels for solved | **0.2245** | **0.0731** | **10.47%** | **0.4686** | **22.92%** |
| exact only ply>=12 | 0.2269 | 0.0739 | 10.99% | 0.4757 | 23.75% |
| pre-decision only filter | 0.2330 | 0.0762 | 11.24% | 0.4908 | 23.09% |

Exact relabelling improved calibration over identical TD fine-tuning, but did
**not** improve match strength: `exact_all` vs `td_all` was 56–72 (43.8%,
CI [35.5, 52.4]) and `exact_all` vs shipped was 64–64 (50.0%) in 128-game d6
matches (`results/exp5_match_*.json`). With only 20 offline generations on a
single dataset, this is not evidence of a strength gain; online/eval-on-policy
testing is still open. Filtering to pre-decision examples clearly hurt
calibration.

**Online self-play truncation A/B** (`exp7_train_variants.py`, 300 generations
continuation from shipped model, shipped 1-layer c-replay recipe seed 201,
softmax temp 0.10→0.015, EMA .995, replay 100k):

| Variant | Wall | Sim / fit | Fresh examples | Final loss | Mean solved ply | d6 match vs shipped | d6 match vs baseline |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline (no truncation) | 115.6 s | 112.8 / 2.3 s | 315,176 | 0.366 | — | **74–54 (57.8%)** | — |
| truncate budget 500, min ply 10 | 115.3 s | 112.7 / 2.2 s | 168,918 | 0.583 | 11.9 (100%) | 62–66 (48.4%) | **54–74 (42.2%)** |

Truncation did not save wall time in the real A/B run and reduced fresh
examples ~46%; it also lost 42.2% against the identical baseline continuation
(CI [34.0, 50.8]). This is a clear negative result for truncating self-play.

---

## Concrete Gaps (with `file:line`)

All line references are in the pinned snapshot; live files may have shifted by
the concurrent edits noted above.

1. **Iterative deepening has no solved/exhausted stop** —
   `snapshot/ai.py:1999` (`while search_depth is None or depth < search_depth`)
   keeps deepening after the position is exhaustive until `time_limit`;
   `snapshot/ai.py:2677` (`NumbaPlayBackend`, `_run_kernel` /
   `last_completed_depth`) has the same behaviour. Measured 245.7 ms/move at
   0.25 s limit even on post-solved plies (mean depth up to 678k).
   A cheap `remaining_bound(us, them)` cap would stop at exhaustive depth and
   measured 2.6× faster play.
2. **Sound exact solving only applies to <=4 pawns** —
   `snapshot/ai.py:1228` `EXACT_ENDGAME_MAX_PAWNS = 4`,
   `snapshot/ai.py:1307` `_exact_endgame_plies` (Python), and
   `snapshot/ai.py:1439` `_unstoppable_win_plies` (fires only late). In strong
   play pawns are still ~13.5 at ply 9 when 100% of positions are already
   exactly solvable with a general solver; in fixed-d6 audit, 496 solved
   winning positions remained and 28 (5.6%) were mishandled by baseline.
3. **Training self-play labels all trailing plies with TD-lambda returns**
   — `snapshot/train.py:1195` `_simulate_one`, `:1916` `self_play_game`,
   `:2817` `train`; and `snapshot/train_1layer.py:518` `_simulate_one_1l`,
   `:863` `train_1layer`. Replay sampling is uniform over all positions; with
   a solvedness detector, the exact-solved suffix is ~64–71% of examples but
   only ~4–6% of self-play leaf work (plies>=12), so truncation saves little
   and discards ~46% of examples (proven negative in §5 A/B).
4. **No exact-target/auxiliary target path** — `snapshot/train_1layer.py`
   computes only scalar TD-lambda outcome targets (`:690-700` equivalent in
   snapshot) and has no auxiliary solvedness head/flag. Offline exact-label
   relabelling gives small calibration gains (§5) but no measured strength gain
   and would need online integration/overhead accounting.

---

## Ruled Out / Do Not Change

- **Truncating self-play for training compute:** best trigger saved only ~6%
  self-play time and halved fresh examples; 300-gen A/B lost 54–74 (42.2%) to
  baseline continuation at equal wall. Do not replace the training loop with
  truncation.
- **Filtering replay to pre-decision examples:** hurt calibration (held-out
  BCE 0.2330 vs 0.2259 shipped, sign error 11.24% vs 11.08%) and removes ~half
  the gradient mass; not recommended.
- **Learned solvedness/terminal-value head:** unnecessary given the exact
  W/L solver is cheap after ply ~9–11 and model-independent; no evidence a
  learned head beats the exact detector, and it complicates model schema.
- **Exact distance-to-terminal solver for move ordering:** prototype
  `exact_dist` was far slower than W/L (e.g., 156k nodes vs 71 W/L nodes at a
  late solved position) because it must explore all winning/losing moves;
  using arbitrary first moves in losing positions also cost ~3pp in the
  128-game d6 match (57.0% win-only vs 53.9% both-sides). Keep W/L move only
  for winning positions, or implement a bounded distance solver in a later
  tier if exact win-delay ordering is needed.
- **Using shallow value stability / depth racing as a sound solvedness
  proof:** values near 0.5 oscillate with depth early (initial position
  `v6≈0.55–0.65`; depth 7–10 moves differ), and depth counters can race to
  hundreds of thousands without proving exactness. Use
  `depth >= remaining_bound` or exact solver proof.

---

## Recommendations (Tiered; I would start with Tier 1)

### Tier 1 — Quick, low-risk, high confidence: cap play search at `remaining_bound`

- Add a cheap `remaining_play_bound(us, them)` (sum of pawn promotion rank
  distances; 84 initially, decreases monotonically) and stop iterative
  deepening after completing depth `>= bound` (in both pure-Python
  `choose_move` and Numba backend). This is sound for W/L / exhaustive minimax;
  it preserves the existing move-selection policy up to exact exhaustion and
  requires no new compiled solver or model change.
- **Measured payoff:** 2.6× faster time-limited play at 0.25 s/move
  (6.75→2.60 s/game; 244→96 ms/move). Since shipped play uses 3 s/move and
  currently burns the full limit after solvedness, the shipped saving should
  be at least as large (estimated).
- **Risk:** low; verify move agreement and existing tests; exact value/move
  ordering under `win_delay_penalty=0.02` should be checked at depth-bound
  positions (the `_unstoppable_win_plies` floor is a valid lower bound; if any
  move-ordering difference appears, use exact W/L solver gate instead/alongside).

### Tier 2 — Low risk, larger strength gain: exact W/L proof gate in search

- Add a Numba exact W/L solver (our `exact_lib.py` prototype; state-keyed TT,
  immediate-win/unstoppable proofs, node budget ~20k, persistent per-game TT,
  attempted from ply >= 8). When the side to move is exactly winning, play the
  solver's winning move; otherwise fall back to capped iterative deepening
  (Tier 1). Keep search fallback on losing positions initially.
- **Measured payoff at shipped d6 eval settings:** 57.0% (73–55, CI
  [48.4, 65.3]) vs baseline; fixes 28/496 (5.6%) observed solved-winning
  blunders; 3% faster in fixed d6 steady state; at 0.25 s/move 1.31× faster
  win-only (2.50× if also using solver moves on losing positions, but that
  mode scored 53.9%). Numba compile cost ~2 s once per process; can later be
  made iterative for caching.
- **Risk:** medium-low; match CI is wide (confirmation with 256+ games /
  stochastic tie-breaks recommended), exact solver correctness is central
  (our soundness checks passed), and `win_delay_penalty` ordering needs care
  on losing positions (we kept baseline search there). Integrate with
  `make_chooser`/pondering cleanup carefully.

### Tier 3 — Optional / further research: label quality & calibration

- If value calibration is the goal, relabel exact-solved positions with exact
  W/L targets during generation (offline showed small held-out gains over
  identical TD fine-tuning) — but strength was not improved in our 20-gen
  offline test, so run a proper online continuation with equal example count
  and cost accounting before touching the training recipe.
- Investigate a bounded exact-distance solver or a cheap "slowest loss" move
  policy for losing positions if faster both-sides play is wanted; do not use
  the current W/L first-move fallback for losing positions.

### Open Questions

- Can openings themselves be solved exactly? One opening exhausted 30M nodes
  with a 4M-entry direct-mapped TT without finishing; midgame exactness is
  cheap but full-game tablebase solving likely needs symmetry/reduction/better
  TT; not needed for the measured search/training wins.
- Exact gate + depth cap interaction, optimal node budget/TT size, and
  behaviour with 2-layer/v3 models; interactions with pondering and per-game
  TT eviction.
- Whether online exact-label relabelling with equal example throughput and
  persistent tablebase (rather than offline fine-tune/truncation) yields a
  strength gain; currently unproven.

---

## Reproduce

All commands run from `/Users/manthan/Desktop/ai-pawn-race` using
`.venv/bin/python`; scripts import the pinned snapshot under
`research-findings/solved_depth8/snapshot/` and write only under
`research-findings/solved_depth8/results/`.

```bash
# Exp1: strong-play (0.25 s/move) 64-game exact-solvability analysis (cold TT)
NUMBA_NUM_THREADS=1 .venv/bin/python research-findings/solved_depth8/exp1_strong_games.py \
  --time-limit 0.25 --games 64 --workers 8 \
  --out research-findings/solved_depth8/results/exp1_strong_025

# Exp2: training-like (d3, temp 0.03) 512-game exact-solvability + detector analysis
NUMBA_NUM_THREADS=8 .venv/bin/python research-findings/solved_depth8/exp2_training_games.py \
  --games 512 --depth 3 --temperature 0.03 --epsilon 0.05 --threads 8 --budget 200000 \
  --out research-findings/solved_depth8/results/exp2_d3_t003

# Exp3: deterministic search-work profile (leaf/node distribution by ply)
NUMBA_NUM_THREADS=4 .venv/bin/python research-findings/solved_depth8/exp3_work_profile.py
# Exp3 timing split (self-play vs fit; noisy wall-clock, see JSON/log)
NUMBA_NUM_THREADS=4 .venv/bin/python research-findings/solved_depth8/exp3_compute.py \
  --games 4096 --depth 3 --temperature 0.03 --epsilon 0.05 --threads 4 \
  --out research-findings/solved_depth8/results/exp3_compute

# Exp4: fixed-d6 exact-gate match / audit / timing / depth cap
NUMBA_NUM_THREADS=1 .venv/bin/python research-findings/solved_depth8/exp4_search_eval.py \
  --games 128 --a-mode solved --b-mode baseline --ex-budget 20000 --min-ply 8 \
  --workers 8 --out research-findings/solved_depth8/results/exp4_solved20k_winonly_vs_base_128
NUMBA_NUM_THREADS=1 .venv/bin/python research-findings/solved_depth8/exp4_audit.py \
  --games 64 --workers 8 --out research-findings/solved_depth8/results/exp4_audit_d6_64
NUMBA_NUM_THREADS=1 .venv/bin/python research-findings/solved_depth8/exp4_timing.py
NUMBA_NUM_THREADS=1 .venv/bin/python research-findings/solved_depth8/exp4_depth_cap.py

# Exp5 / Exp7 / Exp6: training interpretation experiments
NUMBA_NUM_THREADS=1 .venv/bin/python research-findings/solved_depth8/exp5_label_finetune.py \
  --generations 20 --lr 0.0003 --lr-end 0.0001 \
  --out-dir research-findings/solved_depth8/results/exp5_models20
NUMBA_NUM_THREADS=2 .venv/bin/python research-findings/solved_depth8/exp6_truncation_timing.py
NUMBA_NUM_THREADS=2 .venv/bin/python research-findings/solved_depth8/exp7_train_variants.py \
  --variant baseline --gens 300 --seed 201 --threads 2 \
  --out-dir research-findings/solved_depth8/results/exp7_baseline
NUMBA_NUM_THREADS=2 .venv/bin/python research-findings/solved_depth8/exp7_train_variants.py \
  --variant trunc --solve-budget 500 --min-ply 10 --gens 300 --seed 201 --threads 2 \
  --out-dir research-findings/solved_depth8/results/exp7_trunc
```

Key raw outputs:
`results/exp1_strong_025_summary.json` (+ `.npz`, `.log`),
`results/exp2_d3_t003_summary.json` (+ `.npz`, `.log`),
`results/exp3_work_profile.json`, `results/exp3_compute.json`,
`results/exp4_audit_d6_64.json`, `results/exp4_solved20k_winonly_vs_base_128.json`
(+ both-sides and baseline matches), `results/exp4_timing.json`,
`results/exp4_depth_cap.json`, `results/exp5_models20/summary.json` (+ match
JSONs), `results/exp6_truncation_timing.json`,
`results/exp7_{baseline,trunc}/summary.json` (+ history, model, match JSONs).
All deterministic solver outputs are in the JSON/NPZ files; scripts under
`research-findings/solved_depth8/` regenerate them from the pinned snapshot.
