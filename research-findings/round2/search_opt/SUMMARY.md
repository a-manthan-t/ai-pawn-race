# Round 2 Research: Search Engine & Algorithm Optimizations (`ai.py`)

**Scope & Constraints:** All prototypes, caches, and results live under `research-findings/round2/search_opt/` using `.venv/bin/python`, `NUMBA_NUM_THREADS=2`, and `ai_model.json` (`OneLayerValueNetwork`, 84→32→1). No existing project source files were modified. All prototypes preserve the current working-tree rule: **no legal move (including losing all pawns) = draw (`0.5`)**.

---

## Executive Summary

Combining **2-tier depth-independent TT + separate leaf cache**, **PVS**, **history heuristic with gravity/malus**, **aspiration windows (`delta=0.06`)**, **per-node overhead cleanup**, **sound multi-ply unstoppable-passer bounds (draw-rule safe)**, and **sparse-transposed MLP1 inference** produces:

- **Fixed-depth speedup (48 diverse positions, `discount=0.98`):**
  - **Depth 8:** `6,609,126 → 1,196,128` nodes (**5.52× fewer**) and `4,934 → 609 ms` (**8.10× faster**, exact `ValErr=4.44e-16, MvDiff=0`) with `full_exact`; `1,166,038` nodes / `605 ms` (**8.15× faster**) with `full_combo` (`+ tt_ge + unstop`).
  - **Depth 9 (16 positions, `discount=0.98`):** `8,888,918 → 1,217,395` nodes (**7.30× fewer**) and `5,677 → 601 ms` (**9.44× faster**, exact `ValErr=4.44e-16, MvDiff=0`) with `full_exact`; `1,164,881` nodes / `593 ms` (**9.58× faster**) with `full_combo`.
  - **Pure search only (no fast MLP, no unstop, exact match):** `exact_hm` achieves **5.52× fewer nodes** at d8 and **7.25× fewer nodes / 7.85× faster** at d9 (`ValErr=0.00e+00, MvDiff=0`).
- **Time-limited depth & EBF (`discount=0.98`):**
  - **0.10 s/move (48 pos, per-bucket):** opening depth jumps **`6.25 → 8.17` (+1.92 plies, min `6 → 8`)**; `early_mid` depth jumps **`33.42 → 39.25` (+5.83 plies, min `9 → 10`)**; EBF drops **`2.88 → 2.17`**; MNPS rises **`2.32 → 2.83`**.
  - **0.25 s/move (24 pos):** mean depth **`31.88 → 34.42` (+2.54 plies)**, median **`34 → 38` (+4 plies)**, min **`7 → 9` (+2 plies)**, EBF **`2.68 → 2.03`**, MNPS **`2.19 → 2.92`**.
- **Balanced head-to-head vs baseline (canonical gap pairs × both colors, same `ai_model.json`, same time budget, exact draw rule, no exact endgame gate):**
  - **All matches with `sound_multi_win_plies_nb` + search opts (160 games combined):** **`+98 =1 -61` (`98.5/160 = 61.6%`, Wilson 95% CI `[53.8%, 68.7%]`, `Elo ≈ +82`, two-sided sign test `p = 0.00416`)**.
    - `opt_unstop` vs `baseline` (64g, 0.05s, **same MLP**): `+39 =0 -25` (`60.9%`, CI `[48.7%, 71.9%]`, `+77 Elo`), early depth `12.77 vs 11.15` (+1.62 plies).
    - `full_combo` vs `baseline` (64g, 0.05s): `+39 =1 -24` (`61.7%`, CI `[49.5%, 72.6%]`, `+83 Elo`), avg depth `29.78 vs 28.06` (+1.72 plies).
    - `full_combo` vs `baseline` (32g, 0.10s): `+20 =0 -12` (`62.5%`, CI `[45.3%, 77.1%]`, `+89 Elo`), early depth `16.82 vs 13.80` (+3.02 plies).
  - **Important nuance — search speedups *without* `sound_multi_win_plies_nb` (128 games combined):** `+57 =2 -69` (`45.3%`, CI `[37.0%, 53.9%]`, `Elo ≈ -33`).
    - `pure_opt` (`tt_ge=True`, no unstop, 64g, 0.05s): `+26 =1 -37` (`41.4%`, CI `[30.2%, 53.6%]`, `-60 Elo`).
    - `pure_opt_exact_tt` (`tt_ge=False`, no unstop, 64g, 0.05s): `+31 =1 -32` (`49.2%`, CI `[37.4%, 61.2%]`, `-5 Elo`).
    - Why? At 0.05 s/move, `ai_model.json` already solves midgame/endgame positions fast, so without `sound_multi_win_plies_nb` the biggest extra ply gains occur in opening positions (+1.92 plies) while `early_mid` stays flat (`33.42 vs 33.33`). Adding `sound_multi_win_plies_nb` collapses unstoppable-passer subtrees (`early_mid` `33.42 → 39.25`, +5.83 plies) and accounts for the decisive H2H win rate swing.

---

## Component Profiling (240,000 calls over `suite_48.json`)

| Component | ns/call | Notes |
|---|---:|---|
| `_NB_MLP1_PREDICT` (baseline, real feats) | **754.9** | 81% of leaf eval time (`ai.py:2366-2378`). |
| `_mlp1_fast_buf` (transposed `W_hT`, skip zeros) | **457.8** | **1.65× faster**, exact (`sum` matches, `max err ~4e-16`). Mean nonzero feats = `44.9/84`. |
| `_fill_features_nb` | **165.6** | Calls `_unstoppable_win_plies_nb` twice (~30 ns). |
| `_gen_ordered_nb` | **22.5** | Very cheap. |
| `_unstoppable_win_plies_nb` | **15.3** | Called on **every** interior node in baseline for dead code `if win_plies == 1:`. |
| `_tt_key_nb` (with `math.frexp(discount)`) | **5.6** | Called **twice** per node in baseline (TT + hint = 11.2 ns). |
| `_NB_STATE_HASH` (no `frexp`) | **1.2** | **4.7× faster**; `discount` is constant across a backend. |
| `_has_legal_move_nb` | **0.6** | Negligible, but still safe to skip redundant checks on return. |

**Model horizontal symmetry check (`suite_48.json`):** `ai_model.json` is **NOT** mirror-symmetric (`|v(s) - v(mirror(s))|`: min `1.93e-11`, median `2.47e-3`, mean `1.30e-2`, max `1.04e-1`). Do **not** mirror-canonicalize heuristic TT/leaf values for exact search.

---

## Fixed-Depth Ablation (`suite_48.json`, 48 pos; d9 = 16 pos)

Baseline verification against actual `ai.NumbaPlayBackend`: **0 mismatches** on 12 positions at d6, `discount=0.98`.

### Main Search Progression (`discount=0.98`)

| Variant | d8 Nodes | Ratio | d8 ms | SpdUp | d9 Nodes | Ratio | d9 ms | SpdUp | ValErr / MvDiff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `baseline` | 6,609,126 | 1.000 | 5259.4 | 1.00× | 8,888,918 | 1.000 | 6010.6 | 1.00× | 0 / 0 |
| `v1_clean` (overhead cleanup) | 7,189,540 | 1.088 | 4381.1 | 1.20× | 9,619,803 | 1.082 | 6272.2 | 0.96× | 0 / 0 (NPS `1.26→1.64`) |
| `v2_tt1_leaf` (1-tier deep + leaf) | 7,300,481 | 1.105 | 4211.5 | 1.25× | 9,543,146 | 1.074 | 5330.3 | 1.13× | 0 / 0 |
| `v3_tt2_leaf` (2-tier same `1<<19` + leaf) | 5,251,492 | 0.795 | 3302.7 | 1.59× | 4,284,141 | 0.482 | 2598.3 | 2.31× | 0 / 0 |
| `v3b_tt2_ge` (`stored_depth >= depth`) | 5,203,155 | 0.787 | 3364.2 | 1.56× | 3,987,176 | 0.449 | 2382.2 | 2.52× | `6.9e-3` / 1* |
| `v4_pvs` (`v3` + PVS) | 4,620,389 | 0.699 | 2975.3 | 1.77× | 4,368,729 | 0.491 | 2437.8 | 2.47× | 0 / 0 |
| `v5_pvs_asp` (`v4` + asp `0.03`) | 3,895,870 | 0.589 | 2398.6 | 2.19× | — | — | — | — | 0 / 0 |
| `v6_pvs_kh` (`v4` + 2 killers + hist) | 1,422,734 | 0.215 | 902.3 | 5.83× | 1,569,493 | 0.177 | 931.2 | 6.46× | 0 / 0 |
| `v7_pvs_kh_asp` (`v6` + asp `0.03`) | 1,322,482 | 0.200 | 813.2 | 6.47× | 1,406,476 | 0.158 | 791.4 | 7.59× | 0 / 0 |
| `v8_passer_ord` | 1,322,476 | 0.200 | 838.1 | 6.28× | — | — | — | — | 0 / 1 (tie) |
| `v9_mirror_hint` | 1,324,116 | 0.200 | 863.1 | 6.09× | 1,406,253 | 0.158 | 826.2 | 7.27× | 0 / 0 |
| `v10_mirror_tt` | 1,329,995 | 0.201 | 831.4 | 6.33× | — | — | — | — | 0 / 0 |
| `v11_unstop_d2` | 1,289,739 | 0.195 | 784.8 | 6.70× | — | — | — | — | `1.54e-2` / 3* |
| `v12_unstop_mul` | 1,288,901 | 0.195 | 838.9 | 6.27× | 1,363,905 | 0.153 | 833.1 | 7.21× | `1.54e-2` / 3* |
| `v13_fast_mlp` | 1,319,779 | 0.200 | 704.6 | 7.46× | 1,440,520 | 0.162 | 717.6 | 8.38× | `4.4e-16` / 0 |
| `exact_hm` (`final_eval.py`, `hm + asp 0.06`) | 1,197,784 | 0.181 | 929.8 | 5.31× | 1,226,937 | 0.138 | 723.2 | 7.85× | 0 / 0 |
| **`full_exact`** (`exact_hm + fast_mlp`) | **1,196,128** | **0.181** | **609.0** | **8.10×** | **1,217,395** | **0.137** | **601.1** | **9.44×** | `4.4e-16` / 0 |
| **`full_combo`** (`+ tt_ge + unstop_mul`) | **1,166,038** | **0.176** | **605.4** | **8.15×** | **1,164,881** | **0.131** | **592.5** | **9.58×** | `1.54e-2` / 4* |

*\*`tt_ge` and `unstop` intentionally improve values over fixed-depth baseline by reusing deeper double-push transpositions or resolving forced unstoppable-passer wins early.*

`discount=1.0` shows the exact same hierarchy (e.g., d8: `baseline=6,197,063 / 4020ms` → `v7=1,306,189 / 782ms (5.14×)` → `v13_fast_mlp=662ms (6.07×)`; d9: `baseline=8,051,322 / 5462ms` → `v13_fast_mlp=1,475,838 / 767ms (7.12×)`, `ValErr=5.55e-16, MvDiff=0`). Full tables in `ablation_results.json`.

### Focused Move-Ordering Ablation (48 pos, d8, `discount=0.98`, `tt2 1<<19`, `leaf 1<<20`, `fast_mlp`)

| Config | Nodes | Ratio vs `none_nopvs` | TimeMs | MNPS | ValErr / MvDiff |
|---|---:|---:|---:|---:|---|
| `none_nopvs` | 5,335,364 | 1.000 | 2622.0 | 2.03 | 0 / 0 |
| `none_pvs` | 4,774,093 | 0.895 | 2332.3 | 2.05 | 0 / 0 |
| `cm_only_pvs` (countermove only) | 3,220,135 | 0.604 | 1630.4 | 1.98 | 0 / 0 |
| `k1_pvs` (1 killer) | 2,049,441 | 0.384 | 974.2 | 2.10 | 0 / 0 |
| `k2_pvs` (2 killers) | 1,665,047 | 0.312 | 780.9 | 2.13 | 0 / 0 |
| `hist_only_pvs` (`depth^2` history) | 1,429,485 | 0.268 | 750.1 | 1.91 | 0 / 0 |
| **`hist_malus_pvs`** (history + gravity/malus) | **1,342,476** | **0.252** | **692.3** | **1.94** | **0 / 0** |
| `k2_hist_nopvs` | 1,502,231 | 0.282 | 788.0 | 1.91 | 0 / 0 |
| `k2_hist_pvs` (PVS saves -4.1% on top of `k2_hist`) | 1,440,671 | 0.270 | 751.6 | 1.92 | 0 / 0 |
| `k2_cm_h_asp015` / `asp03` / **`asp06`** | 1,335k / 1,318k / **1,269k** | 0.250 / 0.247 / **0.238** | 746 / 740 / **682** | 1.79 / 1.78 / **1.86** | **0 / 0** |
| `k2_bcaps_h_pvs` (killers **before** captures) | **2,891,856** | **0.542** | 1716.3 | 1.68 | 0 / 0 (**2.0× WORSE**) |

---

## Ranked List of Highest-ROI Changes

1. **History heuristic with gravity/malus (quiet/double moves *after* captures/promos)** — **3.56× node reduction alone** vs `none_pvs` (`4.77M → 1.34M`), even **beating** killers + history (`1.44M`) and countermove + killers + history (`1.43M`). Only `4096 × int32` (16 KB), decayed via `history >>= 1` each move.
2. **Sound multi-ply unstoppable-passer proof under the draw rule (`_sound_multi_win_plies_nb`)** — **biggest H2H playing strength win** (`45.3% → 61.6%`, `+82 Elo` combined over 160 games, `p = 0.00416`), collapsing unstoppable-passer subtrees (`early_mid` depth **`+5.83 plies`** at 0.10 s). Verified **0 failures across 11,203 fuzz + crafted trap positions** (10,480 ≤5-pawn + 723 6-pawn + stalemate/EP/promotion traps; 4,472 cutoffs).
3. **2-tier depth-independent TT (same `1<<19` total entries: slot 0 depth-preferred, slot 1 always-replace) + separate leaf cache (`1<<20`)** — **2.23× fewer nodes than 1-tier** at d9 (`9.54M → 4.28M`). Reusing `stored_depth >= depth` (`tt_ge`) trims another 3–7% inside a single search via double-push transpositions.
4. **Sparse-transposed MLP1 inference (`W_hT`, skip zero features, preallocated `acc`)** — **1.65× faster leaf eval** (`755 → 458 ns/call`), ~**+15–20% overall NPS** (`1.69 → 1.96+ MNPS` at d8–d9; `2.40 → 2.92 MNPS` at 0.25s).
5. **Aspiration windows (`delta=0.06`, widen `2.5×` on fail)** — **-5% to -10% nodes** with exact agreement (`0 / 0`), strictly better than `0.03` and `0.015` on `[0, 1]` win probabilities.
6. **Principal Variation Search (PVS)** — **-10.5% nodes** without history, **-4.1% nodes** on top of strong ordering, exact (`0 / 0`).
7. **Per-node overhead cleanups** — `+30% MNPS` (`1.26 → 1.64` at d8): remove dead `win_plies == 1` call, drop `math.frexp(discount)` from per-node TT/hint hashes, eliminate second `_NB_APPLY_MOVE` + redundant `_NB_HAS_LEGAL_MOVE` + redundant `_NB_CANONICAL_EP` on child return, check `control[0]` every 1024 nodes.

### What Did NOT Help (or Should Be Avoided)
- **Killers / history placed *before* captures (`k2_bcaps_*`):** **2.0× more nodes** (`1.44M → 2.89M`). Always keep captures & promotions first.
- **2 killers + countermove on top of `hist_malus`:** slightly worse (`1.34M → 1.43M`) and more bookkeeping than `hist_malus` alone.
- **Passed-pawn push ordering (`v8_passer_ord`):** 6 nodes saved out of 1.32M, 3–6% slower wall time.
- **Mirror-canonicalized move hints (`v9_mirror_hint`):** no node reduction (+0.1%), 3–6% slower.
- **Mirror-canonicalized TT/leaf cache (`v10_mirror_tt`):** no node reduction, and **unsound** for exact matching on non-symmetric `ai_model.json` (max error `0.104`).
- **1-tier direct-mapped depth-preferred TT (`v2_tt1_leaf`):** barely beats baseline at d9 (`9.54M` vs `8.89M`); 2-tier bucket is critical when table fills.

---

## Exact `ai.py` / `train.py` Implementation Notes

- **`ai.py:2656-2669` (also `ai.py:1703-1720`, `train.py:972-982`):** Dead `if win_plies == 1:` check — `_NB_HAS_IMMEDIATE_WIN(us, them)` at `ai.py:2615` already returned `1.0`. Replace with draw-rule-sound `_sound_multi_win_plies_nb`:
  - **`d=2` (exact 3-ply win):** rank-6 pawn with empty rank-7 & rank-8 squares; after single push (no EP created), check `_has_legal_move_nb(c_us, c_them, 0)` and `not _has_immediate_win_nb(c_us, c_them)`. Because `_has_immediate_win` was False, 3 plies is exact (`0.5 * (1 + discount**2)`), allowing immediate exact cutoff even when `discount < 1.0`.
  - **`d>=3` (sound lower bound `2*d - 1` plies):** unstoppable passer (`not (occupied & _ABOVE[sq]) and not (them & _CONE[sq])`), `opp_lb >= own_best`, AND `them` has a guaranteed safe non-stalemate pawn `Q` (`not (occupied & _BELOW[qsq]) and not (us & _PASSED_BEHIND[qsq])`). Note: `Q` cannot be captured, cannot capture any `us` pawn, cannot be blocked by another `them` pawn capturing onto `Q`'s file, and still has `>= 1` move after `d - 1` plies even if it double-steps from rank 7.
- **`ai.py:2592-2593`:** Check `control[0] != 0.0` every 1024 nodes instead of every node.
- **`ai.py:2628-2654`:** Replace dual `_NB_TT_KEY(..., discount)` calls (`math.frexp` every node) with a single `_NB_STATE_HASH(us, them, ep)` (constant `discount` is already guaranteed per `NumbaPlayBackend`).
- **`ai.py:2755-2785`:** Remove second `_NB_APPLY_MOVE`, redundant `_NB_CANONICAL_EP(f_ep[sp], us)`, and redundant `_NB_HAS_LEGAL_MOVE(c_us, c_them, c_ep)` on return (child entry `ai.py:2606` already returns `0.5` on stalemate, and `0.5*(1-d) + d*(1-0.5) == 0.5` identically). Same redundant check at `ai.py:2671` and `ai.py:2955`.
- **`ai.py:2991-3043` (`NumbaPlayBackend.__init__`):**
  - Replace `hint_keys`/`hint_moves` with `tt_depths = np.zeros(_NB_TT_SIZE, dtype=np.int8)` (2-tier bucket: `slot 0` depth-preferred with demotion to `slot 1` always-replace; `tt_depths[idx] >= depth` for reuse).
  - Add separate `leaf_keys`/`leaf_vals` (`1 << 20`, 16 MB).
  - Add `history = np.zeros(4096, dtype=np.int32)` (16 KB); index `(from_sq << 6) | to_sq`, decay `history >>= 1` per move, update on quiet/double beta cutoffs with gravity/malus `bonus = depth * depth; h += bonus - (h * bonus) // 16384` (negate `bonus` for tried-and-failed quiet moves before `k`).
  - Precompute `self.W_hT = np.ascontiguousarray(self.W_h.T)` and `self.scratch_acc = np.empty(h_dim, dtype=np.float64)` for sparse-transposed `_NB_MLP1_PREDICT` (`ai.py:2366-2378`).
- **`ai.py:2758, 2852, 2923-2940`:** Add root & interior PVS (zero-window `edge = min(alpha + 1e-12, 1.0)` after move 0, re-search if `alpha < value < beta`) and iterative-deepening aspiration windows (`depth >= 3`, `delta = 0.06`, widen `2.5×`, fall back to `0.0`/`1.0` when `delta > 0.4`).

## Artifacts
- `suite_48.json` — 48 deterministic benchmark positions (12 each: opening, early_mid, midgame, endgame).
- `profile_and_suite.py` — mirror symmetry check + component microbenchmarks.
- `test_soundness.py` — crafted trap + random endgame soundness fuzzer (10,480 tested, 0 failures; extra 6-pawn check: 723 fired, 0 failures).
- `bench_search.py` / `ablation_results.json` — full d6/d7/d8/d9 ablations (`discount=0.98` and `1.0`).
- `bench_ordering.py` / `ordering_ablation.json` — isolated killer / history / malus / countermove / PVS / aspiration ablation.
- `final_eval.py` / `final_eval.json` — final d8/d9 verification, 0.10s/0.25s timed benchmarks, and 64-game H2H matches.
- `diagnose_h2h.py` — per-bucket 0.10s depths, history range check, and extra 64g/32g H2H diagnostics.
