# Round 2 Research: Gap Choice & Opening Theory

All scripts, caches, and JSON results live under `research-findings/round2/gap_opening/`. No existing project source files were edited. Every experiment respected the current working-tree draw rule (`no legal move` / `0 pawns` = `0.5` draw) and used `ai_model.json` (version 2, 1-hidden-layer 32×84 MLP), `DEFAULT_WIN_DELAY_PENALTY = 0.02` (`discount = 0.98`), `NUMBA_NUM_THREADS=2`, and `.venv/bin/python`.

---

## Executive Summary

1. **`_choose_gaps_fast` currently uses pure Python, not Numba** ([ai.py:3805-3895](file:///Users/manthan/Desktop/ai-pawn-race/ai.py#L3805-L3895)), and `main()` ([ai.py:3967-3973](file:///Users/manthan/Desktop/ai-pawn-race/ai.py#L3967-L3973)) never passes `chooser.numba_backend` to `make_gap_chooser`. Moving gap search to the Numba backend gives a **50–57× speedup** with exact parity (`max |Py d2 - Numba d2| = 4.44e-16`), letting Black search **depth 4–7 in 0.13–2.0s** (vs `0.32s` for depth 2 in pure Python), well inside `run.py`'s default `startup_timeout = max(timeout, 10.0)` ([run.py:316-318](file:///Users/manthan/Desktop/ai-pawn-race/run.py#L316-L318)).
2. **Current `DEFAULT_GAP_SEARCH_DEPTH = 2` is essentially noise** for predicting real game outcomes across the 32 canonical gap pairs: **Spearman ρ = +0.071** (`r = +0.104`) against 10-game empirical Black scores! Correlation rises **monotonically** with search depth, jumping **~9×** to **ρ = +0.625** (`r = +0.600`) at depth 8.
3. **Large real-world strength gain (~+26 to +33 pp Black score across 42-game pooled suites)**:
   - Current d2 choice **`da`**: **0.333** (14.0/42) — lost both timed exact-gate games (`t0.15`, `t0.30`) and ranked **#15** at d8 (0.445).
   - Deeper-search picks: **`bf` = 0.667** (28.0/42, **+33.3 pp**), **`cc` = 0.619** (26.0/42, **+28.6 pp**), **`aa` = 0.607** (25.5/42, **+27.4 pp**), **`bd` = 0.595** (25.0/42, **+26.2 pp**).
4. **Current successive halving (`32@d2 → 10@d4 → 4@target`, [ai.py:3871-3876](file:///Users/manthan/Desktop/ai-pawn-race/ai.py#L3871-L3876)) drops winners too early**: screening at d2 kills `cc` (#12), `dd` (#13), `aa` (#15), `af` (#24), and `ag` (#30) before d4 ever runs. Starting the screen at **d4 → top 12** (`0.13s` in Numba!) keeps `bd` (#1), `bf` (#3), `cc` (#8), `aa` (#11), and `dd` (#12).
5. **Mirror averaging is worth keeping**: `max |single - mirror_avg|` at d6 is **`0.0457`** due to value-network MLP asymmetry.

---

## 1. Backend Bottleneck & Measured Wall-Clock Times

All times are for **all 32 canonical gap pairs, mirror-averaged (64 root evaluations)**, `ai_model.json` (`discount=0.98`):

| Method | Time (s) | Notes |
|---|---:|---|
| Pure Python `_choose_gaps_fast(depth=2)` | **0.318s** | Current shipped path (`da`) |
| Pure Python `_choose_gaps_fast(depth=4, halve 32→10)` | **1.312s** | Drops `cc`, `aa`, `dd`, `af`, `ag` at d2 |
| Pure Python all-32 d4 (estimated from 1 pair = `0.225s`) | **~7.2s** | Too slow for tight startup budgets |
| **Numba d1** (ID shared TT) | **0.0013s** | Cum `0.0013s` |
| **Numba d2** (ID shared TT) | **0.0064s** | **50× faster** than pure Python (`0.3216s`) |
| **Numba d3** (ID shared TT) | **0.0309s** | Cum `0.0385s` |
| **Numba d4** (ID shared TT) | **0.1268s** | **~57× faster** than pure Python; cum `0.1653s` |
| **Numba d5** (ID shared TT) | **0.6457s** | Cum `0.8110s` |
| **Numba d6** (ID shared TT) | **5.5538s** | Cum `6.3649s` |
| **Numba d7** (ID shared TT) | **28.3033s** | Cum `34.6682s` |
| **Numba d8** (ID shared TT) | **98.5639s** | Cum `133.2320s` |
| **Numba `wide_halve_d6`** (`32@d4→12@d5→6@d6`) | **0.966s** | Picks **`cc`** (pooled `0.619`) |
| **Numba `wide_halve_d7`** (`32@d4→12@d5→6@d6→3@d7`) | **1.993s** | Picks **`bd`** (pooled `0.595`) |
| **Numba `wide_halve_d8`** (`32@d4→16@d5→6@d6→3@d8`) | **6.517s** | Picks **`bd`** (pooled `0.595`) |
| **Numba `cur_halve_d6`** (`32@d2→10@d4→4@d6`) | **0.403s** | Picks **`da`** (pooled `0.333` — d2/d6 trap!) |
| **Numba `cur_halve_d7`** (`32@d2→10@d4→4@d7`) | **2.008s** | Picks **`bd`** (pooled `0.595`) |

- `NumbaPlayBackend` warmup (incl. exact kernel): **`6.456s` cold** (first compile), **`~0.8s/backend` warm** (`1.62s` for two backends in `exp2` initial run; `9.93s` under sibling CPU contention).
- Parity check: `|Py d2 - Numba d2|` max diff = **`4.44e-16`**.
- `discount=1.0` vs `discount=0.98` produced identical top-3 pairs at d2 (`da, dh, bh`), d4 (`bd, dh, bf`), d6 (`da, cc, dd`), and d7 (`bd, bf, cc`).

---

## 2. Rank Correlation: Depth Eval vs Empirical Win Rate & d8

Comparing all 32 canonical gap pairs against **d8 eval** (`exp1`) and **10-game empirical Black score** (`emp10` = 6 games Part A [d5–d8] + 4 games Part B [White top-4 first moves, d6]):

| Depth | ρ vs `d8` | Top-3 overlap vs `d8` | ρ vs `empA` (6g) | ρ vs `empB` (4g) | ρ vs `emp10` | r vs `emp10` | Top-1 | Top-1 `emp10` |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| d1 | +0.438 | 0/3 | +0.175 | −0.054 | **+0.065** | +0.033 | `da` | 0.400 |
| **d2 (cur)** | **+0.503** | **0/3** | +0.118 | +0.011 | **+0.071** | +0.104 | **`da`** | **0.400** |
| d3 | +0.518 | 0/3 | +0.265 | +0.198 | +0.290 | +0.279 | `da` | 0.400 |
| d4 | +0.654 | 1/3 | +0.250 | +0.277 | +0.314 | +0.357 | **`bd`** | **0.700** |
| d5 | +0.655 | 1/3 | +0.255 | +0.256 | +0.319 | +0.337 | **`bd`** | **0.700** |
| d6 | +0.743 | 0/3 | +0.356 | +0.416 | +0.470 | +0.498 | `da` | 0.400 |
| d7 | +0.609 | 1/3 | +0.449 | +0.394 | +0.535 | +0.486 | **`bd`** | **0.700** |
| **d8** | **+1.000** | **3/3** | **+0.471** | **+0.537** | **+0.625** | **+0.600** | **`bd`** | **0.700** |

Notice the **even-depth bias on `da`**: d1/d2/d3/d6 all put `da` #1, whereas d4/d5/d7/d8 all put **`bd`** #1. That is why `cur_halve_d6` still traps on `da`, while `wide_halve_d6` (via `d5` filtering!) picks **`cc`** and `wide_halve_d7/d8` pick **`bd`**.

---

## 3. Full 32 Canonical Gap Pair Table

Sorted by empirical 10-game Black score (`emp10` = `0.6*empA6 + 0.4*empB4`). `partC` is 8 strong-White games (`d7_d7, d8_d8, d9_d9, d9_d7, d7_d9, d10_d8, t0.15_exact, t0.30_exact`).

| Pair | d2 | d4 | d6 | d7 | d8 | r_d2 | r_d8 | empA6 | empB4 | B4min | emp10 | partC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ag` | 0.289 | 0.366 | 0.400 | 0.374 | 0.480 | 30 | 7 | 0.667 | 1.000 | 1.000 | **0.800** | 0.250 |
| `dd` | 0.426 | 0.466 | 0.520 | 0.451 | 0.443 | 13 | 16 | 0.667 | 1.000 | 1.000 | **0.800** | 0.250 |
| **`bd`** | 0.494 | **0.522** | 0.517 | **0.490** | **0.532** | 8 | **1** | 0.500 | **1.000** | **1.000** | **0.700** | **0.500** |
| `af` | 0.332 | 0.374 | 0.417 | 0.407 | 0.503 | 24 | 3 | 0.667 | 0.750 | 0.000 | **0.700** | **0.625** |
| `aa` | 0.422 | 0.472 | 0.491 | 0.438 | 0.482 | 15 | 6 | 0.667 | 0.750 | 0.000 | **0.700** | **0.750** |
| **`bf`** | 0.500 | 0.514 | 0.462 | 0.464 | 0.474 | 4 | 9 | 0.667 | 0.750 | 0.000 | **0.700** | **0.500** |
| `ae` | 0.297 | 0.362 | 0.409 | 0.391 | 0.458 | 28 | 10 | 0.500 | 0.750 | 0.000 | 0.600 | — |
| `ce` | 0.415 | 0.425 | 0.441 | 0.445 | 0.455 | 17 | 11 | 0.500 | 0.750 | 0.000 | 0.600 | — |
| **`cc`** | 0.436 | 0.476 | 0.529 | 0.461 | 0.489 | 12 | 5 | 0.333 | **1.000** | **1.000** | **0.600** | **0.500** |
| `dh` | 0.563 | 0.518 | 0.491 | 0.287 | 0.452 | 2 | 13 | 0.333 | 1.000 | 1.000 | 0.600 | 0.625 |
| `bb` | 0.451 | 0.476 | 0.490 | 0.456 | 0.479 | 11 | 8 | 0.417 | 0.750 | 0.000 | 0.550 | — |
| `be` | 0.492 | 0.460 | 0.454 | 0.459 | 0.507 | 9 | 2 | 0.500 | 0.500 | 0.000 | 0.500 | 0.375 |
| `bg` | 0.410 | 0.412 | 0.406 | 0.400 | 0.418 | 18 | 19 | 0.333 | 0.750 | 0.000 | 0.500 | — |
| `dc` | 0.386 | 0.326 | 0.359 | 0.322 | 0.407 | 20 | 20 | 0.500 | 0.500 | 0.000 | 0.500 | — |
| `cf` | 0.425 | 0.424 | 0.412 | 0.362 | 0.405 | 14 | 21 | 0.333 | 0.750 | 0.000 | 0.500 | — |
| `ab` | 0.285 | 0.387 | 0.380 | 0.349 | 0.386 | 31 | 27 | 0.500 | 0.500 | 0.000 | 0.500 | — |
| `de` | 0.356 | 0.348 | 0.324 | 0.310 | 0.366 | 21 | 28 | 0.583 | 0.250 | 0.000 | 0.450 | — |
| `ba` | 0.497 | 0.483 | 0.466 | 0.440 | 0.454 | 6 | 12 | 0.500 | 0.250 | 0.000 | 0.400 | — |
| **`da`** | **0.564** | 0.509 | **0.553** | 0.410 | 0.445 | **1** | 15 | 0.500 | 0.250 | 0.000 | **0.400** | **0.375** |
| `ad` | 0.292 | 0.352 | 0.380 | 0.299 | 0.400 | 29 | 22 | 0.167 | 0.750 | 0.000 | 0.400 | — |
| `df` | 0.422 | 0.416 | 0.360 | 0.383 | 0.398 | 16 | 23 | 0.167 | 0.750 | 0.000 | 0.400 | — |
| `cd` | 0.316 | 0.342 | 0.299 | 0.284 | 0.338 | 27 | 31 | 0.500 | 0.250 | 0.000 | 0.400 | — |
| `ah` | 0.464 | 0.463 | 0.413 | 0.305 | 0.501 | 10 | 4 | 0.167 | 0.500 | 0.000 | 0.300 | 0.250 |
| `bh` | 0.513 | 0.478 | 0.448 | 0.242 | 0.452 | 3 | 14 | 0.333 | 0.250 | 0.000 | 0.300 | 0.250 |
| `ch` | 0.498 | 0.480 | 0.448 | 0.277 | 0.430 | 5 | 18 | 0.333 | 0.250 | 0.000 | 0.300 | — |
| `ac` | 0.324 | 0.423 | 0.432 | 0.352 | 0.389 | 26 | 25 | 0.167 | 0.500 | 0.000 | 0.300 | — |
| `db` | 0.334 | 0.322 | 0.337 | 0.321 | 0.362 | 23 | 29 | 0.333 | 0.250 | 0.000 | 0.300 | — |
| `dg` | 0.327 | 0.317 | 0.332 | 0.319 | 0.339 | 25 | 30 | 0.167 | 0.500 | 0.000 | 0.300 | — |
| `cg` | 0.348 | 0.363 | 0.374 | 0.399 | 0.388 | 22 | 26 | 0.167 | 0.250 | 0.000 | 0.200 | — |
| `ca` | 0.496 | 0.472 | 0.438 | 0.427 | 0.439 | 7 | 17 | 0.333 | 0.000 | 0.000 | 0.200 | — |
| `cb` | 0.252 | 0.271 | 0.271 | 0.269 | 0.311 | 32 | 32 | 0.000 | 0.250 | 0.000 | 0.100 | 0.125 |
| `bc` | 0.400 | 0.357 | 0.372 | 0.384 | 0.397 | 19 | 24 | 0.000 | 0.000 | 0.000 | 0.000 | 0.250 |

---

## 4. Pooled Empirical Strength (Up to 42 Games/Pair)

Combining Part A (6g, d5–d8), Part B (4g, W top-4 d6), Part C (8g, strong W incl. timed exact-gate), `s6` (16g, 2 mirrors × W top-4 × B top-2, d6v6), and `s7` (8g, 2 mirrors × W top-2 × B top-2, d7v7):

| Pair | Role | Pooled Black Score | A (6g) | B (4g) | C (8g) | s6 (16g) | s7 (8g) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`bf`** | d4 #3, d7 #2 | **0.667 (28.0/42)** | 0.667 | 0.750 | 0.500 | **0.812** | 0.500 |
| **`cc`** | `wide_halve_d6` winner | **0.619 (26.0/42)** | 0.333 | **1.000** | 0.500 | **0.688** | **0.625** |
| **`aa`** | Kept by d4→12, dropped by d2→10 | **0.607 (25.5/42)** | 0.667 | 0.750 | **0.750** | 0.469 | **0.625** |
| **`bd`** | **d4/d5/d7/d8 #1**, `wide_halve_d7/d8` winner | **0.595 (25.0/42)** | 0.500 | **1.000** | 0.500 | **0.688** | 0.375 |
| `af` | d8 #3 | 0.548 (23.0/42) | 0.667 | 0.750 | 0.625 | 0.625 | 0.125 |
| `be` | d8 #2 | 0.500 (17.0/34) | 0.500 | 0.500 | 0.375 | 0.562 | — |
| `dd` | d6 #3 | 0.471 (16.0/34) | 0.667 | 1.000 | 0.250 | 0.375 | — |
| `ag` | d8 #7 | 0.429 (18.0/42) | 0.667 | 1.000 | 0.250 | 0.438 | 0.125 |
| `bh` | d2 #3 | 0.412 (14.0/34) | 0.333 | 0.250 | 0.250 | 0.562 | — |
| `dh` | d2 #2 | 0.357 (15.0/42) | 0.333 | 1.000 | 0.625 | 0.125 | 0.250 |
| **`da`** | **Current `d2` pick** | **0.333 (14.0/42)** | 0.500 | 0.250 | 0.375 | 0.312 | 0.250 |
| `cb` | Worst at every depth | **0.143 (6.0/42)** | 0.000 | 0.250 | 0.125 | 0.188 | 0.125 |

### Game-Theoretic Skew & Opening Theory
- Across all 32 canonical pairs, **mean Black score in Part A (192g, strong best-move White) = `0.391`** (White wins ~61%). Across A+B (320g, incl. suboptimal White ply-1 moves), mean Black score = `0.456`.
- Empirical 10g Black score by **White gap**: `a: 0.537`, `d: 0.469`, `b: 0.456`, **`c: 0.362`** (White is strongest with a `c`/`f` gap; Black wants White to have an edge `a`/`h` or `b`/`g` gap).
- Empirical 10g Black score by **Black gap**: **`d: 0.575`**, **`f: 0.575`**, **`e: 0.538`**, `g: 0.450`, `a: 0.425`, `h: 0.375`, `b: 0.362`, **`c: 0.350`** (Black wants a center/offset gap `d`/`e`/`f`, NOT `b`/`c`, and NOT the edge files `a`/`h` that d1/d2 falsely overrate!).
- Note on White-strong timed games (`partC`): **`aa`, `bd`, `cc`, and `af`** all went **2-0** in `t0.15_t0.15_exact` and `t0.30_t0.15_exact`, while **`da` went 0-2**!

---

## 5. Ranked Recommendations (Highest ROI First)

1. **[HIGHEST ROI] Route `_choose_gaps_fast` through `NumbaPlayBackend` and share its TT with `chooser.start_pondering`**
   - Locations: [ai.py:3805-3895](file:///Users/manthan/Desktop/ai-pawn-race/ai.py#L3805-L3895) (`_choose_gaps_fast`), [ai.py:3898-3928](file:///Users/manthan/Desktop/ai-pawn-race/ai.py#L3898-L3928) (`make_gap_chooser`), [ai.py:3967-3984](file:///Users/manthan/Desktop/ai-pawn-race/ai.py#L3967-L3984) (`main`).
   - Add an optional `numba_backend` parameter (and small `_NB_SEARCH_ITER` root-score helper method on `NumbaPlayBackend`) so gap selection runs **50–57× faster** than pure Python AND leaves the transposition table warm for `chooser.start_pondering(state)` right after Black prints its gap choice.
   - Startup safety: wait briefly for `chooser._backend_ready` (warm init is ~0.8s; cold compile is ~6.5s) only when `startup_timeout` permits, with automatic pure-Python fallback if Numba is unavailable or `--no-numba` is set.

2. **[HIGH ROI] Replace the `d2 → top 10` halving screen with `d4 → top 12 → d5 → top 6 → d6/d7` and bump `DEFAULT_GAP_SEARCH_DEPTH`**
   - Locations: [ai.py:48](file:///Users/manthan/Desktop/ai-pawn-race/ai.py#L48) (`DEFAULT_GAP_SEARCH_DEPTH`), [ai.py:3871-3876](file:///Users/manthan/Desktop/ai-pawn-race/ai.py#L3871-L3876) (successive halving schedule).
   - Once on Numba, `wide_halve_d7` (`32@d4 → 12@d5 → 6@d6 → 3@d7`) takes only **1.99s** and selects **`bd`** (pooled **`0.595`**, **+26.2 pp** vs `da`), while `wide_halve_d6` takes **0.97s** and selects **`cc`** (pooled **`0.619`**, **+28.6 pp** vs `da`).
   - Note: `test_ai.py:2394,2400` asserts `DEFAULT_GAP_SEARCH_DEPTH == 2` and `make_gap_chooser` default == 2, and `test_ai.py:2316-2359` tests the halving schedule, so update those tests when bumping the default.

3. **[MEDIUM ROI] Add a time-budgeted option (`gap_time_limit`) or adaptive depth for Black startup**
   - Under cold Numba compilation (~6.5s) inside `run.py`'s default `10s` `startup_timeout`, a time-budgeted iterative-deepening gap search (e.g. `min(2.0s, 0.35 * startup_timeout)`) smoothly degrades from d7/d8 (warm) to d5/d6 (cold) without ever risking a startup timeout.

4. **[LOW-MEDIUM ROI] Keep mirror averaging — consider training-time mirror symmetry later**
   - Mirror averaging costs <2× with shared TT (and is already exact in `_choose_gaps_fast`) while eliminating up to **`0.0457`** MLP asymmetry error at d6. Long-term, enforcing mirror symmetry via data augmentation / canonicalized features during training would eliminate that noise in gameplay search too.

5. **[OPTIONAL / CAVEAT] Avoid hard-coding a static opening book as the primary fix**
   - Top gaps (`bd`, `bf`, `cc`, `aa`) depend somewhat on the trained `ai_model.json` weights (even-odd depth flips, horizon tactics). Live Numba `wide_halve_d7` (1.99s) generalizes automatically to any future retrained model (e.g. v3/v4 checkpoints) without risking staleness.

---

## Artifacts
- [exp1_gap_analysis.py](file:///Users/manthan/Desktop/ai-pawn-race/research-findings/round2/gap_opening/exp1_gap_analysis.py) → [exp1_results.json](file:///Users/manthan/Desktop/ai-pawn-race/research-findings/round2/gap_opening/exp1_results.json) (Pure Python vs Numba timings, d1–d8 shared-TT & fresh-TT scores, discount parity, mirror asymmetry, Spearman correlations)
- [exp2_empirical_games.py](file:///Users/manthan/Desktop/ai-pawn-race/research-findings/round2/gap_opening/exp2_empirical_games.py) → [exp2_results.json](file:///Users/manthan/Desktop/ai-pawn-race/research-findings/round2/gap_opening/exp2_results.json) (Part A 192g depth matrix, Part B 128g White top-4 first moves, Part C 112g strong-White incl. timed exact-gate)
- [exp3_correlation_and_halving.py](file:///Users/manthan/Desktop/ai-pawn-race/research-findings/round2/gap_opening/exp3_correlation_and_halving.py) → [exp3_results.json](file:///Users/manthan/Desktop/ai-pawn-race/research-findings/round2/gap_opening/exp3_results.json) (Correlations, halving recall & timings, 224g d6 branching suite, 72g d7 branching suite)
