# Feature Improvement Research for the Pawn Race Value Network (v4 candidates)

## Question, scope and metric

**Question:** Find and prioritise improvements to the 77 hand-crafted features of the
shipped `ai_model.json` (schema `version=2`, 1 hidden layer, `77→32→1`), using
model-vs-model self-play positions, feature-importance / error analysis, and small
offline feature probes.

**Metric:** Lower held-out value error (binary cross-entropy / Brier, evaluated
both left-right orientations) on held-out games and on a held-out d6 self-play
position set, with pure-Python + Numba feature extraction that remains small and
fast. Head-to-head gameplay strength was **not** measured in this read-only study;
see caveats and recommended next step.

**Out of scope:** Editing any project source/test/config/model file, retraining
RL or head-to-head play comparisons, architectural changes, model deployment.

---

## Environment and state

- Repo `/Users/manthan/Desktop/ai-pawn-race`, branch `master`, HEAD `4296b09`
  ("Raise play search cap to 10 and keep pondering unbounded"), working tree
  clean before this study. During the study a parallel session modified
  `ai.py`, `train.py`, `README.md`, `run.py`, `test_ai.py`, `test_run.py` and
  added `numba_play.py`/`research-findings/solved_depth8/` (not by this study;
  line references below may shift by a few lines as that migration continues).
- Python `3.14.5` via `.venv/bin/python`; NumPy `2.5.5`, Numba `0.68.1`;
  PyTorch / scikit-learn **not installed**; 8 CPUs, 16 GB RAM.
- Shipped `ai_model.json`: `version=2`, `layers=1`, `input_dim=77`,
  `hidden_dim=32` (`ai.OneLayerValueNetwork`), 32×77 hidden weights.
- **Pre-existing compatibility issue found en route:** `train.self_play_game`
  with the shipped 1-layer model takes the Numba fast path
  (`train._fast_model_ok` checks only `input_dim == 77` and packed inference)
  and then `_prepare_model` accesses `model.hidden2_weights`
  (`train.py:1598-1611`), raising `AttributeError` for
  `OneLayerValueNetwork`. This study avoided it using the existing 1-layer
  Numba kernels in `research-findings/scale_2k/train_1layer.py` and a local
  capture kernel. Worth knowing before RL retraining with the shipped model.
- All study artifacts live under `research-findings/features_v4/`; no project
  source/test/model was modified.

---

## Existing 77-feature map (ai.py:119-326, mirrored in train.py:332-555)

Indices `0..31` are eight 4-wide per-file blocks (files a..h):

| Base | Meaning |
|---:|---|
| `4f+0` | own pawn present on file (0/1) |
| `4f+1` | opponent pawn present on file (0/1) |
| `4f+2` | own furthest progress on file / 6 (`max(rank-1)`, start rank 2 = 0) |
| `4f+3` | opponent furthest progress on file / 6 (`max(6-rank)`, start rank 7 = 0) |

Remaining aggregates (`ai.py:280-325`):

| idx | Feature (code definition, normalised) | idx | Feature |
|---:|---|---:|---|
| 32 | own count /7 | 55 | **ep_flag (exact duplicate of 44)** |
| 33 | opponent count /7 | 56 | `own_race` = `(own_max + 1 if own_max==0 and own_double>0)/6` |
| 34 | material difference /7 | 57 | `opp_race` (same for opp) |
| 35 | own progress sum /42 | 58 | own pawns attacked by opp **and defended** by own /7 (`opp_capturable & own_attacks`) |
| 36 | opp progress sum /42 | 59 | enemy pawns attacked by us **and defended** by opp /7 |
| 37 | progress difference /42 | 60 | own defended pawns /7 (`us & own_attacks`) |
| 38 | own max individual progress /6 | 61 | opp defended pawns /7 |
| 39 | opp max individual progress /6 | 62 | own double-push count /7 |
| 40 | own passed-pawn count /7 | 63 | opp double-push count /7 |
| 41 | opp passed-pawn count /7 | 64 | own clear-file race distance /7 (sentinel 8; starts count double push) |
| 42 | own pawns on rank 7 (one move from promotion) /7 | 65 | opp clear-file race distance /7 |
| 43 | opp pawns on rank 2 (one move from promotion) /7 | 66 | `(opp_race_min - own_race_min)/7` |
| 44 | canonical en-passant available (0/1) | 67 | `own_wins_race` flag: own_passed_min ≤ opp_passed_min and own_passed_min < 8 |
| 45 | enemy pawns attacked by own (`own_capturable`) /7 | 68 | own passed-min distance /7 (sentinel 8) |
| 46 | own pawns attacked by opponent (`opp_capturable`) /7 | 69 | opp passed-min distance /7 |
| 47 | own pawns attacked by opponent and **undefended** /7 | 70 | `(opp_passed_min - own_passed_min)/7` |
| 48 | enemy pawns attacked by us and **undefended** /7 | 71 | own mobility (advance+double+captures+EP) /15 |
| 49 | own blocked pawns (square ahead occupied) /7 | 72 | opp mobility (advance+double+captures) /15 |
| 50 | opp blocked pawns /7 | 73 | own stacked files /8 |
| 51 | own advanceable pawns /7 | 74 | opp stacked files /8 |
| 52 | opp advanceable pawns /7 | 75 | own isolated files /8 |
| 53 | **own promotion-ready = exact duplicate of 42** | 76 | opp isolated files /8 |
| 54 | **opp promotion-ready = exact duplicate of 43** | | |

### Exact duplicates and dead/weak base features (measured)

- On every sampled legal non-terminal position (`0.0` max abs diff over
  d6/d3 datasets), **`feature 53 == 42`, `54 == 43`, `55 == 44`**. Reason: the
  promotion ranks (rank index 7 for the side to move, rank index 0 for the
  opponent) are always empty in non-terminal positions because occupying them
  ends the game; therefore the `~occ_down` / `~occ_up` guards are always true,
  and EP is emitted twice. **Three indices are free to repurpose.**
- `own_race` (56) vs `own_max` (38) correlation `0.983`; `opp_race` (57) vs
  `opp_max` (39) `0.989` — near-duplicates (small double-push adjustment only).
- Permutation importance of the shipped model on d3_rand4 self-play positions
  (223,689 rows / 202,218 unique states) and d6 (29,580 rows / 12,297 unique
  states): top drivers are
  `own_wins_race_flag` (67), `passed_min_diff` (70), `opp_double` (63),
  `own_rank7_count`/duplicate 53, `opp_rank2_count`/duplicate 54,
  `own_hanging_enemy` (48), `opp_passed_min` (69), `race_min_diff` (66),
  `own_double` (62), `own_defended` (60), `opp_isolated` (76).
- Lowest marginal base features in permutation tests: `ep_flag` 44/55
  (ΔNLL ~0.0001–0.0007), `opp_count` 33 / `own_count` 32 (~0.000),
  `own_progress_sum`/`opp_progress_sum` 35/36 (sometimes negative ΔNLL in d6),
  several file-presence columns. Do not blindly drop them (per-file block is
  needed for symmetry/layout), but there is little room for *more* coarse
  counts; missing value is in nuanced interactions (below).

### Baseline error analysis from self-play games (measured)

Generated with `capture_selfplay.py` (shipped model, balanced canonical gap
openings, greedy search):
- `games_d6_1024.npz`: 1,024 games, 6-ply search, 29,580 positions
  (12,297 unique states): static-model logloss `0.4501`, Brier `0.1598`,
  accuracy@0.5 `72.4%`.
- `games_d3_4096.npz`: 4,096 games, 3-ply search, 110,957 positions
  (32,601 unique): logloss `0.3304`, Brier `0.1126`, accuracy `82.0%`.
- `games_d3_8192_rand4.npz` (4 random plies then greedy depth 3): 8,192 games,
  223,689 positions (202,218 unique states): logloss `0.3634`, Brier `0.1253`,
  accuracy `79.6%`; used for probe training/validation because it is diverse
  while later moves remain greedy.
- Exploratory ε=0.15 dataset (`games_d3_8192_eps15.npz`): random blunders cause
  "own promotion-ready" states to be lost **3.9%** of the time (`own_ready_only`
  win rate 96.1%), breaking the clean forced-result structure; **not** used for
  value training. This confirms exploration labels are poor value supervision
  near tactical terminals.

Key measured motif/error results (d6 / d3_rand4):

| Motif | Frequency d6 / d3r4 | Outcome (side-to-move win) | Shipped model logloss | Notes |
|---|---:|---:|---:|---|
| own promotion-ready (42>0) | 8.1% / 11.1% | 100% | 0.000 | exact; both-ready also 100% (side to move promotes first) |
| opp promotion-ready only (43>0, 42=0) | 8.1% / 11.1% | 0% | 0.000 / 0.00001 | exact loss; opponent pawn on rank 2 is uncatchable by our upward pawns |
| no passed pawn either side (40=41=0) | 69.4% / 63.1% | 50.6% / 51.4% | 0.6335 / 0.5673 | **dominant error regime**: 96.9% / 97.9% of top-5%-loss positions |
| any own passed pawn | 21.4% / 25.0% | 71.1% / 73.9% | 0.0196 / 0.0090 | model very confident/accurate here |
| any opp passed pawn | 23.0% / 26.6% | 35.9% / 31.7% | 0.0319 / 0.0138 | |
| passed race flag 67=1 | 15.4% / 18.6% | 98.4% / 99.6% | 0.0239 / 0.0112 | flag when 0 still 40–42% wins (mostly no passers) |
| EP available 44>0 | 1.7% / 2.1% | 73.8% / 61.9% | 0.2825 / 0.2095 | rare; logloss already *lower* than overall |
| own unstoppable (candidate 96) | 13.2% / 16.7% | 100% / 100% | 0.0014 / 0.0012 | sound proof; current model not using it explicitly |
| opp unstoppable (candidate 97) | 14.9% / 18.1% | 15.1% / 10.3% | 0.0153 / 0.0044 | static opponent threat (sides flipped; ignores our move) |
| head-on lock >0 | 62.0% / 61.7% | 51.5% / 51.3% | 0.365 / 0.267 | common, outcome-neutral alone |
| any immobile pawn | 60–61% | ~51% | — | common, outcome-neutral alone |

**High-loss state example (d6, `analysis_d6_1024.json`):** repeated state in
games 613/517/293 at ply 26 was predicted `0.001` but the side to move won:
own pawns `g2,a4` vs opp `h4,b5,g5,c6`; `own_passed=0`, `opp_passed=1` (the far
c6 pawn, progress 1/6, passed-min 5), clear-file race-min own 4 vs opp 3. The
static model over-trusts a distant "passed" flag / clear-race min and misses
multiple tactical interactions. At d6, high-loss states concentrate in
blockade-heavy no-passer middlegames where second threats, attacked advanced
pawns, captures/trades, and double pushes decide the game.

---

## Candidate features and hypotheses (ranked)

24 candidates were implemented in `candidates.py` (pure Python + Numba, all
left-right mirror-invariant) with indices `77..100` used in the prototype.
Single-candidate logistic-probe deltas (base 77 + 1 candidate; 35 epochs, seed 0;
val/test = held-out games from d3_rand4, `ext_d6` = unseen canonical d6 states):

| Prototype idx | Candidate | Δval | Δtest | Δext_d6 | Verdict |
|---:|---|---:|---:|---:|---|
| 96 | `own_unstoppable` | -0.00282 | -0.00428 | -0.01388 | **Tier 1 (strongest)** |
| 97 | `opp_unstoppable` | -0.00127 | -0.00179 | -0.00045 | **Tier 1** |
| 93 | `own_best_attacked_progress` | -0.00106 | -0.00087 | -0.00235 | **Tier 1** |
| 77 | `own_second_max` | -0.00097 | -0.00087 | -0.00112 | **Tier 2** |
| 78 | `opp_second_max` | -0.00065 | -0.00035 | -0.00103 | **Tier 2** |
| 80 | `opp_two_away` | -0.00027 | -0.00031 | -0.00010 | **Tier 2** |
| 86 | `opp_immobile` | -0.00012 | -0.00011 | -0.00015 | Tier 2 optional |
| 91 | `own_passed_clean` | -0.00011 | -0.00010 | -0.00013 | Tier 2 optional |
| 95 | `own_clear_race_wins` | +0.00000 | -0.00005 | -0.00048 | Tier 2 optional (helps d6 transfer) |
| 94 | `opp_best_attacked_progress` | +0.00002 | -0.00011 | -0.00032 | low / optional |
| 100 | `opp_adjacent_pairs` | -0.00010 | -0.00014 | +0.00005 | ruled out |
| 90 | `opp_passed_progress_sum` | -0.00003 | -0.00001 | +0.00006 | ruled out |
| 79 | `own_two_away` | -0.00001 | -0.00009 | +0.00004 | ruled out |
| 84 | `opp_blocked_by_own` | -0.00001 | -0.00000 | -0.00003 | ruled out |
| 88,89,87 | `opp/own_passed_supported`, `own_passed_progress_sum` | ~0 | ~0 | ~0 | ruled out |
| 81,82 | `own/opp_headon_locks` | 0 | +0.00001 | 0 | **exact duplicates of each other (1.0)**; ruled out |
| 83 | `own_blocked_by_own` | ~0 | 0 | +0.00002 | ruled out |
| 85 | `own_immobile` | +0.00002 | +0.00002 | +0.00017 | ruled out |
| 92 | `opp_passed_clean` | +0.00002 | +0.00003 | +0.00003 | ruled out |
| 98 | `ep_moves` | ~0 | ~0 | ~0 | ruled out (EP features add nothing) |
| 99 | `own_adjacent_pairs` | +0.00004 | +0.00004 | +0.00014 | ruled out |

### Recommended concrete definitions and final index placement

**Tier 1 — repurpose the 3 duplicate slots, keep input dim 77 (no model-size growth):**

| New idx | Replaces | Definition (pure Python / Numba) |
|---:|---|---|
| **53** | duplicate of 42 | `own_unstoppable = 1.0 if ai._unstoppable_win_plies(us, them) > 0 else 0.0` (Numba: `train._unstoppable_win_plies_nb(us, them) > 0`; sound proof: clear file, no enemy in capture/intercept cone, own min move distance ≤ opponent geometric min distance). **Search already computes this helper at every node** — reuse/pass it into the leaf feature fill to avoid recomputation. |
| **54** | duplicate of 43 | `opp_unstoppable = 1.0 if ai._unstoppable_win_plies(flip(them), flip(us)) > 0 else 0.0` (Numba: same with `_flip64`; static opponent-threat flag, ignores our immediate move). |
| **55** | duplicate of 44 | `own_best_attacked_progress = max(OWN_PROGRESS[sq] for own pawn sq in us & opp_attacks) / 6` (0 if none). Opponent attacking our most advanced pawn; existing 45/46 only count attacked pawns, not how advanced. |

**Tier 2 — append 7 more after idx 76 (dim 77→84):**

| idx | Definition (normalised as noted) |
|---:|---|
| **77** | `own_second_max` = second-largest `OWN_PROGRESS` among own pawns / 6 (0 if <2 pawns) |
| **78** | `opp_second_max` = second-largest `OPP_PROGRESS` among opponent pawns / 6 |
| **79** | `opp_two_away` = count of opponent pawns on rank index 2 (bit mask `0xFF << 16`, two moves from promotion) / 7 |
| **80** | `own_clear_race_wins` = `1.0 if own_race_min <= opp_race_min and own_race_min < 8 else 0.0` (threshold flag for features 64/65) |
| **81** | `own_passed_clean` = count of own passed pawns with no occupied square above same file / 7 (excludes stacked-own blockers) |
| **82** | `opp_immobile` = count of opponent pawns whose forward square is occupied and that have no capture move / 7 |
| **83** | `opp_best_attacked_progress` = max `OPP_PROGRESS` among enemy pawns in `them & own_attacks` / 6 |

All new features are left-right mirror-invariant, so `_MIRROR_IDX`
(`train.py:230-237`) only needs `list(range(32, 77)) → list(range(32, dim))`;
`train._mirror_features` (`train.py:1859-1866`) already mirrors only 0..31 and
copies `features[32:]` unchanged. Use existing helpers (`PASSED_AHEAD`,
`ABOVE_SAME_FILE`, `OWN_PROGRESS`, `_flip64`, `_unstoppable_win_plies_nb`) so
pure-Python and Numba stay simple and bit-exact.

**Expected value × effort ranking:**
1. **Tier 1 (highest value/effort):** 3 aggregate features, no dimension
   increase, reuses existing helpers, measured probe gain largest.
2. **Tier 2 (moderate value, small extra code):** 7 features, dim 84; adds
   second-threat / two-away / clean-passer / immobility nuance; incremental gain
   after Tier 1 is real but smaller (see table).
3. **Tier 3 (not recommended):** 18-selected or all 24 (dim 92–101) gives
   essentially no further probe gain over top-8/top-10; adds code/extraction
   cost and model parameters.
4. **Untested higher-effort ideas (open):** capture-safety / recapture-aware
   features (e.g. max progress of *undefended* attacked pawns), exact
   race-winner considering captures/blockers beyond sound unstoppable proof,
   passed-pawn connectivity. Probe before committing.

---

## Offline experiments (measured)

### Protocol

- Data: `flat_d3_rand4.npz` canonicalised by left-right mirror; 8,192 games
  split by **game** 80/10/10, yielding canonical unique rows:
  **160,821 train / 19,466 val / 19,403 test**. Val/test rows whose canonical
  state key appeared in training games were removed (no exact overlap).
  Left-right mirror augmentation applied to train (2× rows). External check:
  **11,908** canonical unique states from `flat_d6_1024.npz` unseen in train
  (`ext_d6`). Validation/test loss uses both orientations of each state; game
  cluster SE accounts for within-game correlation.
- Probes:
  - **Logistic regression** (Adam, lr 0.02, L2 1e-4, 35–40 epochs, batch 4096).
  - **Small 1-layer MLP 32 hidden**, two variants:
    - *from scratch* (random init, 25 epochs, lr 0.01, 3 seeds): high seed
      variance, no consistent val/test gain (see caveats);
    - **warm-start** from shipped 77→32→1 weights, extra input columns
      zero-initialised, fine-tuned 10 epochs, lr 0.001, 3–4 seeds. This is the
      most relevant probe to a writer who fine-tunes/continues training rather
      than reinitialising.
- Same-output/parity checks: Numba candidates vs pure Python max abs diff
  **0.0** (500 positions); combined direct kernel vs `ai.position_features +
  candidate_features` max abs diff **0.0**; candidate mirror invariance checked
  on 50 sampled states (max diff 0). All candidates are pure bit operations
  reusing existing tables.

### Minimal subset results (mean logloss; lower is better)

| Feature set | dim | logistic val | logistic test | logistic ext_d6 | warm-start MLP val | MLP test | MLP ext_d6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline 77 | 77 | 0.34144 | 0.35051 | 0.21828 | 0.30599 | 0.31582 | 0.16344 |
| baseline minus 3 duplicates | 74 | 0.34173 | 0.35091 | 0.21949 | 0.30619 | 0.31597 | 0.16342 |
| **Tier 1: 74 + top3 (dim 77)** | 77 | 0.33612 | 0.34332 | 0.20130 | 0.30503 | 0.31504 | 0.16236 |
| Tier 2a: 74 + top6 | 80 | 0.33376 | 0.34153 | 0.19841 | 0.30431 | 0.31433 | 0.16112 |
| Tier 2b: 74 + top8 | 82 | 0.33371 | 0.34148 | 0.19799 | 0.30408 | 0.31404 | 0.16011 |
| **Tier 2c: 74 + top10** | 84 | 0.33372 | 0.34141 | 0.19747 | 0.30369 | 0.31375 | 0.15990 |
| 74 + selected18 | 92 | 0.33370 | 0.34137 | 0.19776 | 0.30353 | 0.31349 | 0.15973 |
| 77 + all 24 candidates | 101 | 0.33365 | 0.34127 | 0.19756 | 0.30329 | 0.31332 | 0.15956 |

- **Tier 1 (dim 77)** warm-start MLP: val −0.00096 (−0.31%), test −0.00078
  (−0.25%), ext_d6 −0.00108 (−0.66%); logistic: val −0.00532 (−1.56%),
  test −0.00719 (−2.05%), ext −0.01698 (−7.78%).
- **Tier 2c (dim 84)** vs baseline: warm-start MLP val −0.00230 (−0.75%),
  test −0.00207 (−0.66%), ext_d6 −0.00354 (−2.17%); logistic val −0.00772
  (−2.26%), test −0.00910 (−2.60%), ext −0.02081 (−9.53%).
- Paired game-clustered 95% CIs (`significance.json`, single seed, base vs
  base74+top10): MLP warm-start val `[-0.00298, -0.00161]`, test
  `[-0.00268, -0.00137]`, ext `[-0.00471, -0.00230]`; logistic val
  `[-0.00970, -0.00573]`, test `[-0.01200, -0.00619]`, ext `[-0.02633, -0.01527]`.
  All exclude zero; deltas are modest for MLP (calibrated probe), larger for
  logistic (linear model benefits more from explicit thresholds/flags).
- Removing the 3 duplicates alone costs ~0.0002–0.0012 logloss; repurposing
  them is essentially free in dimension, but **do not silently change their
  meaning without bumping model schema/version/tests** (old 77-dim weights
  would silently mispredict).

### Extraction / inference cost (measured, single-thread Numba unless noted)

From `bench_features.json` (100,000 positions):

| Measurement | Base 77 | Tier 1 top3 (dim 77) | Full 24 prototype (dim 101) |
|---|---:|---:|---:|
| Numba feature extraction ms | 13.7 | 21.4 (+56.7%) | 34.3 (+150.8%) |
| Pure-Python feature extraction ms | 826 | 1134 (+37.3%) | 1815 (+119.6%) |
| Numba full leaf (extract+32-hidden MLP) ms | 84.5 | 89.2 (**+5.6%**) | 117.1 (+38.6%) |

- The full-24 kernel recomputes base loops separately, so it is an upper bound;
  integrating Tier 1/2 into the existing `_fill_features_nb` loops (which
  already iterate pawns for progress/passed/race_min) should be cheaper.
- Tier 1 full-leaf Numba overhead is **5.6%** because MLP inference dominates;
  pure-Python full-leaf implied overhead (using scale_2k 1537 ms/100k network
  + feature time) is ~13% (estimated: `(1537+1134)/(1537+826)`).

### From-scratch MLP caveat

An independent from-scratch 32-hidden MLP (25 epochs, 3 seeds, lr 0.01) gave
noisy val/test results (seed std up to 0.014): baseline val `0.31366 ± 0.00667`,
test `0.32106 ± 0.00697`, ext `0.18350 ± 0.00788`; base74_all val `0.31296 ±
0.00694`, test `0.32163 ± 0.00746`, ext `0.17078 ± 0.01159`; base_sel val
`0.31439 ± 0.01445`, test `0.32225 ± 0.01337`, ext `0.16707 ± 0.00547`. Thus
extra features consistently helped the shifted d6 set but not clearly val/test
in this short random-init probe. The warm-start comparison (same shipped
weights, paired seeds) and logistic probe are the reliable evidence here.

---

## Ruled out / do not spend time on

- **Extra en-passant features** (`ep_moves`, EP capturer info): EP occurs in only
  1.7–2.3% of positions; model logloss on EP positions is already *lower* than
  overall; logistic Δ ≈ 0; feature 44/55 duplicate is wasted but replace 55
  with a Tier-1 feature rather than adding more EP signal.
- **Head-on lock counts**: `own_headon_locks == opp_headon_locks` exactly (both
  count the same lock pairs); despite 62–77% occurrence, single-feature Δ ≈ 0
  and the no-passed subset ΔNLL is already covered by blocked/capturable/per-file
  features. Same for blocked-by-own (`≈0`).
- **Adjacent-file pairs / connected structure counts**: single-feature Δ
  positive (worse) or ~0; ruled out.
- **Passed progress sum / passed-supported / own-two-away / opp-passed-clean**:
  near-zero marginal gains (`|Δ| ≤ 0.0001`); passed information already saturated
  by features 40/41/67/68-70 and progress sums. Keep `own_passed_clean` only as
  optional Tier 2 because it was part of top8 with small ext gain.
- **Using all 24 candidates**: dim 92–101 gives no material improvement over
  top-8/10 (val/test differences ≤0.0003; ext ~same) at ~2–3× extra feature
  extraction cost. Do not grow the input unnecessarily.
- **Exploratory ε-greedy self-play as value labels**: random blunders destroy
  forced-result consistency near promotion (own-ready win rate drops to 96.1%);
  use greedy/depth policies or label de-noising for value probes.
- **Keeping duplicates untouched**: they don't hurt linear/logistic much, but
  three exact copies waste indices/weights and prevent adding signals at no
  dimension cost. Repurpose them (with schema/version handling).
- **Do not add capture-promotion features**: in this game the enemy promotion
  rank is never occupied in a legal non-terminal position, so diagonal
  promotion captures cannot occur; features 42/43 and 53/54 already encode the
  complete immediate-promotion signal.

**Say what not to change:** retain the existing race/passed block
(64–70), double-push counts (62/63), hanging/trade/defended capture counts
(45–48, 58–61), per-file blocks, and mirroring convention — they dominate
importance and already encode most structure. Retain compact JSON / pure
Python dependency-free feature style; keep one copy of EP flag; keep extraction
mirror-invariant. The strongest single addition is reusing the existing search
`unstoppable` proof in the leaf value, not inventing a new tactical solver.

---

## Recommended order of work (tiers)

1. **Tier 1 (quick, lowest risk, no dim change):** Replace duplicate indices
   53/54/55 with `own_unstoppable`, `opp_unstoppable`,
   `own_best_attacked_progress` in `ai.py:position_features` and
   `train.py:_fill_features_nb` (also update `train_1layer.py` copies for
   research/training); extend tests; bump model schema/version (or clearly
   invalidate old v2 feature meaning); retrain/fine-tune (warm-start or RL) and
   verify parity + head-to-head d6 shipments. Measured probe: logistic −1.6% to
   −7.8% logloss, warm-start MLP −0.25% to −0.66%, Numba full-leaf overhead
   +5.6%. Effort: small (3 aggregates, helpers already exist; reuse search
   `win_plies` for the own flag).
2. **Tier 2 (small dim increase 77→84):** Append the 7 features in indices
   77–83; update `FEATURE_DIM`, hardcoded `77` occurrences, `_MIRROR_IDX`
   range, loader dim checks, tests, and all scratch arrays:
   - `train.py:235` (`_MIRROR_IDX` range), `train.py:344` reset loop,
     `train.py:1119,1158,1233` scratch arrays;
   - `research-findings/scale_2k/train_1layer.py:508,553` and experiment
     runners if used;
   - `research-findings/ablations/eval_shipped.py` uses `ai.FEATURE_DIM` but
     `_choose_move_shipped_nb` search kernel hardcodes feature buffers; update
     if evaluating enlarged dims.
   Also update `ai_model.json` / tests input_dim expectations. Measured probe:
   MLP val −0.75%, test −0.66%, ext −2.17%; logistic val −2.26%, test −2.60%,
   ext −9.53%; Tier 2 incremental over Tier 1 is smaller (~0.0006 MLP val);
   implement as one optional follow-up after Tier 1 head-to-head validation.
3. **Tier 3 (only if Tier 1/2 fail head-to-head or need more signal):** Test
   untested tactical candidates (undefended-attacked progress, capture-safety,
   connected passers) via probes; avoid all-24 bloat.

### Caveats / open questions

- **No gameplay head-to-head was run.** Probe improvements are value-loss
  proxies; search depth 6/10 and exact endgame can hide leaf-eval errors (as
  seen in d3-trained models compressing at d6 in prior findings). Next step
  after implementation: retrain/fine-tune and run balanced 128-game shipped-
  settings matches vs current `ai_model.json` (plus deterministic parity check
  of new `_fill_features_nb` vs pure Python on >=300 positions, including EP).
- Probe labels are outcomes of greedy self-play games, not exact game-theoretic
  values; early/midgame labels have outcome noise; val/test are canonical
  unique states from 8192 d3_rand4 games (not independent games per position),
  and `ext_d6` is 11,908 unseen canonical states from 1,024 d6 games. Game-
  clustered CIs are reported; effect sizes are modest for the 32-hidden MLP
  warm-start (~0.002 logloss) and clear for linear probe (~0.008–0.021).
- Model/policy selection bias: positions come from the shipped model's own
  trajectories; feature rankings may differ under deeper d10/play settings or
  after RL continuation.
- `opp_unstoppable` as defined is a geometric flag with sides flipped; it is a
  static threat indication (actual side-to-move win rate when true is ~10–15%),
  not a proof for the actual tempo. `own_unstoppable` is a sound proof.
- Replacing indices 53/54/55 keeps dimension 77 but changes semantics; old
  `ai_model.json` weights would silently produce wrong values if loaded against
  new features. Bump schema/version or append all new features; update
  `test_ai.py` assertions (current tests assert old 53/54/55 meaning at
  lines 73-75, 102-107, 136-142).
- Pure-Python full-leaf cost estimate for Tier 1 is calculated, not directly
  timed end-to-end; Numba full-leaf cost is directly measured.

---

## Reproduce

All paths relative to repo root; run with `.venv/bin/python` (Python 3.14.5,
NumPy 2.5.5, Numba 0.68.1) and a writable Numba cache directory.

```bash
export PY=/Users/manthan/Desktop/ai-pawn-race/.venv/bin/python
export NUMBA_CACHE_DIR=/Users/manthan/Desktop/ai-pawn-race/research-findings/features_v4/cache
export NUMBA_NUM_THREADS=4

# 1. Capture model-vs-model datasets (shipped ai_model.json, balanced gaps)
$PY research-findings/features_v4/capture_selfplay.py --games 1024 --depth 6 --threads 4 --seed 7  --out research-findings/features_v4/games_d6_1024.npz
$PY research-findings/features_v4/capture_selfplay.py --games 4096 --depth 3 --threads 4 --seed 11 --out research-findings/features_v4/games_d3_4096.npz
$PY research-findings/features_v4/capture_selfplay.py --games 8192 --depth 3 --random-plies 4 --threads 4 --seed 31 --out research-findings/features_v4/games_d3_8192_rand4.npz
$PY research-findings/features_v4/capture_selfplay.py --games 8192 --depth 3 --epsilon 0.15 --threads 4 --seed 21 --out research-findings/features_v4/games_d3_8192_eps15.npz

# 2. Feature diagnostics / error analysis (saves flat arrays for probes)
$PY research-findings/features_v4/analyze.py --data research-findings/features_v4/games_d6_1024.npz --out research-findings/features_v4/analysis_d6_1024.json --save-flat research-findings/features_v4/flat_d6_1024.npz
$PY research-findings/features_v4/analyze.py --data research-findings/features_v4/games_d3_8192_rand4.npz --out research-findings/features_v4/analysis_d3_rand4.json --save-flat research-findings/features_v4/flat_d3_rand4.npz

# 3. Logistic / warm-start MLP probes and minimal subsets
$PY research-findings/features_v4/probe.py --mode logistic --sets base,base74,base_all,base74_all,base_sel --epochs 40 --seeds 2 --out research-findings/features_v4/probe_logistic.json
$PY research-findings/features_v4/probe.py --mode mlp --warm-start --sets base,base74,base_all,base74_all,base_sel --epochs 10 --seeds 4 --lr 0.001 --out research-findings/features_v4/probe_mlp_warmstart.json
$PY research-findings/features_v4/rank_candidates.py
$PY research-findings/features_v4/probe_minimal.py
$PY research-findings/features_v4/significance.py
$PY research-findings/features_v4/bench_features.py
```

Artifacts: scripts `capture_selfplay.py`, `analyze.py`, `candidates.py`,
`probe.py`, `rank_candidates.py`, `probe_minimal.py`, `significance.py`,
`bench_features.py`; raw results/JSON `analysis_d6_1024.json`,
`analysis_d3_rand4.json`, `analysis_d3_4096.json`, `analysis_d3_eps15.json`,
`probe_logistic.json`, `probe_mlp.json`, `probe_mlp_warmstart.json`,
`probe_minimal.json`, `logistic_candidate_ranking.json`, `significance.json`,
`bench_features.json`; captured datasets/flat arrays under the same directory.
