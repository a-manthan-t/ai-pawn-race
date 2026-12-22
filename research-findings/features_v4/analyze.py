"""Build flat position datasets, run feature diagnostics and error analysis."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[1]
for p in (str(_ROOT), str(_HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import ai
import candidates as cand
import train

BASE_NAMES = [
    *[f"file{f}_own_present" for f in "abcdefgh"],
]
# Explicit layout 0..76
BASE_NAMES = []
for f in "abcdefgh":
    BASE_NAMES += [
        f"{f}_own_present", f"{f}_opp_present",
        f"{f}_own_max_prog", f"{f}_opp_max_prog",
    ]
BASE_NAMES += [
    "own_count", "opp_count", "material_diff",
    "own_progress_sum", "opp_progress_sum", "progress_diff",
    "own_max", "opp_max", "own_passed", "opp_passed",
    "own_rank7_count", "opp_rank2_count",
    "ep_flag_44", "own_capturable", "opp_capturable",
    "opp_hanging_own", "own_hanging_enemy",
    "own_blocked", "opp_blocked",
    "own_advanceable", "opp_advanceable",
    "own_promo_ready", "opp_promo_ready",
    "ep_flag_55", "own_race", "opp_race",
    "own_trade_capturable", "opp_trade_capturable",
    "own_defended", "opp_defended",
    "own_double", "opp_double",
    "own_race_min", "opp_race_min", "race_min_diff",
    "own_wins_race_flag", "own_passed_min", "opp_passed_min",
    "passed_min_diff", "own_mobility", "opp_mobility",
    "own_stacked", "opp_stacked", "own_isolated", "opp_isolated",
]
assert len(BASE_NAMES) == 77


def load_flat(path: Path) -> dict[str, np.ndarray]:
    d = np.load(path)
    counts = d["counts"]
    winners = d["winners"]
    maxp = int(counts.max())
    mask = np.arange(maxp)[None, :] < counts[:, None]
    us = d["us"][:, :maxp][mask]
    them = d["them"][:, :maxp][mask]
    ep = d["ep"][:, :maxp][mask]
    feats = d["features"][:, :maxp, :][mask]
    values = d["values"][:, :maxp][mask]
    game_ids = np.repeat(np.arange(len(counts)), counts)
    plies = np.concatenate([np.arange(int(c)) for c in counts])
    # side to move wins: ply even -> White to move; winner_code 1 White, 0 Black
    white_to_move = (plies % 2) == 0
    winner_white = winners[game_ids] == 1
    y = (white_to_move == winner_white).astype(np.float64)
    cand_arr = np.empty((len(us), cand.N_CANDIDATES), dtype=np.float64)
    tmp = np.empty(cand.N_CANDIDATES, dtype=np.float64)
    for i in range(len(us)):
        cand._fill_candidates_nb(us[i], them[i], ep[i], tmp)
        cand_arr[i] = tmp
    return {
        "us": us, "them": them, "ep": ep,
        "base": feats, "cand": cand_arr,
        "values": values, "y": y,
        "game_ids": game_ids, "plies": plies,
        "winners": winners[game_ids],
        "white_to_move": white_to_move,
        "meta": d["meta"],
    }


def model_pred_from_base(base: np.ndarray, model) -> np.ndarray:
    W_h = np.asarray(model.hidden_weights, dtype=np.float64)
    b_h = np.asarray(model.hidden_bias, dtype=np.float64)
    W_o = np.asarray(model.output_weights, dtype=np.float64)
    b_o = float(model.output_bias)
    logits = np.tanh(base @ W_h.T + b_h) @ W_o + b_o
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -50, 50)))


def logloss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-12, 1.0 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def permutation_importance(base: np.ndarray, y: np.ndarray, model, repeats: int = 2, seed: int = 0):
    rng = np.random.default_rng(seed)
    W_h = np.asarray(model.hidden_weights, dtype=np.float64)
    b_h = np.asarray(model.hidden_bias, dtype=np.float64)
    W_o = np.asarray(model.output_weights, dtype=np.float64)
    b_o = float(model.output_bias)
    Z = base @ W_h.T + b_h
    base_nll = logloss(y, 1.0 / (1.0 + np.exp(-np.clip(np.tanh(Z) @ W_o + b_o, -50, 50))))
    deltas = np.zeros(base.shape[1], dtype=np.float64)
    for _ in range(repeats):
        for i in range(base.shape[1]):
            perm = rng.permutation(len(base))
            diff = base[perm, i] - base[:, i]
            Z2 = Z + diff[:, None] * W_h[:, i][None, :]
            logits = np.tanh(Z2) @ W_o + b_o
            p2 = 1.0 / (1.0 + np.exp(-np.clip(logits, -50, 50)))
            deltas[i] += (logloss(y, p2) - base_nll) / repeats
    return base_nll, deltas


def local_gradient_attribution(base: np.ndarray, model):
    W_h = np.asarray(model.hidden_weights, dtype=np.float64)
    b_h = np.asarray(model.hidden_bias, dtype=np.float64)
    W_o = np.asarray(model.output_weights, dtype=np.float64)
    hidden = np.tanh(base @ W_h.T + b_h)
    # d logit / d feature_i = sum_j W_o[j]*(1-h_j^2)*W_h[j,i]
    dlogit = ((1.0 - hidden * hidden) * W_o[None, :]) @ W_h  # N x 77
    contrib = dlogit * base
    return contrib


def summarize_motif(name, mask, y, p, extra=None):
    n = int(mask.sum())
    if n == 0:
        return {"name": name, "n": 0}
    py = p[mask]
    yy = y[mask]
    rec = {
        "name": name,
        "n": n,
        "frac": round(n / len(y), 4),
        "own_win_rate": round(float(yy.mean()), 4),
        "model_mean_pred": round(float(py.mean()), 4),
        "logloss": round(logloss(yy, py), 4),
        "brier": round(brier(yy, py), 4),
    }
    if extra:
        rec.update(extra)
    return rec


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--save-flat", type=Path, default=None)
    args = parser.parse_args()

    model = ai.ValueNetwork.load(_ROOT / "ai_model.json")
    t0 = time.time()
    flat = load_flat(args.data)
    base, cand_arr, y = flat["base"], flat["cand"], flat["y"]
    p = flat["values"]
    # verify stored values vs recompute on subset
    p_re = model_pred_from_base(base, model)
    max_pred_diff = float(np.max(np.abs(p - p_re)))
    print(f"loaded {len(y)} positions in {time.time()-t0:.2f}s; pred diff {max_pred_diff:.2e}")

    # duplicate / variance diagnostics
    pair_dups = {}
    for i, j in [(42, 53), (43, 54), (44, 55)]:
        pair_dups[f"{i}=={j}"] = float(np.max(np.abs(base[:, i] - base[:, j])))
    variances = base.var(axis=0)
    cand_var = cand_arr.var(axis=0)
    diag = {
        "n_positions": int(len(y)),
        "n_games": int(len(np.unique(flat["game_ids"]))),
        "meta": flat["meta"].tolist(),
        "duplicate_pairs_max_abs_diff": pair_dups,
        "base_zero_variance_features": [BASE_NAMES[i] for i in range(77) if variances[i] < 1e-12],
        "base_constant_features": [
            {"idx": i, "name": BASE_NAMES[i], "mean": round(float(base[:, i].mean()), 4)}
            for i in range(77) if variances[i] < 1e-12
        ],
        "base_low_variance": sorted(
            [{"idx": i, "name": BASE_NAMES[i], "var": round(float(variances[i]), 6),
              "mean": round(float(base[:, i].mean()), 4), "max": round(float(base[:, i].max()), 4)}
             for i in range(77)], key=lambda r: r["var"]
        )[:20],
        "candidate_stats": [
            {"idx": 77 + i, "name": cand.CANDIDATE_NAMES[i],
             "mean": round(float(cand_arr[:, i].mean()), 4),
             "var": round(float(cand_arr[:, i].var()), 6),
             "max": round(float(cand_arr[:, i].max()), 4),
             "nonzero_frac": round(float((cand_arr[:, i] != 0).mean()), 4)}
            for i in range(cand.N_CANDIDATES)
        ],
        "model_metrics": {
            "logloss": round(logloss(y, p), 5),
            "brier": round(brier(y, p), 5),
            "accuracy@0.5": round(float(((p >= 0.5) == (y >= 0.5)).mean()), 4),
            "mean_pred": round(float(p.mean()), 4),
            "mean_y": round(float(y.mean()), 4),
        },
    }

    # calibration bins
    bins = np.linspace(0, 1, 11)
    cal = []
    for b in range(10):
        m = (p >= bins[b]) & (p < (bins[b + 1] if b < 9 else 1.0000001))
        if m.sum():
            cal.append({"bin": f"{bins[b]:.1f}-{bins[b+1]:.1f}", "n": int(m.sum()),
                        "pred": round(float(p[m].mean()), 4),
                        "outcome": round(float(y[m].mean()), 4)})
    diag["calibration"] = cal

    # permutation importance
    t1 = time.time()
    base_nll, pimp = permutation_importance(base, y, model, repeats=2)
    print(f"perm importance {time.time()-t1:.2f}s baseline nll {base_nll:.4f}")
    order = np.argsort(-pimp)
    diag["permutation_importance"] = {
        "baseline_logloss": round(base_nll, 5),
        "top": [{"idx": int(i), "name": BASE_NAMES[i], "delta_nll": round(float(pimp[i]), 5),
                 "mean": round(float(base[:, i].mean()), 4)} for i in order[:25]],
        "bottom_zero_or_negative": [{"idx": int(i), "name": BASE_NAMES[i], "delta_nll": round(float(pimp[i]), 6),
                                     "mean": round(float(base[:, i].mean()), 4)}
                                    for i in order[-15:]],
    }

    contrib = local_gradient_attribution(base, model)
    mabs = np.mean(np.abs(contrib), axis=0)
    # signed mean contribution to logit, and correlation with residual
    resid = y - p
    corr = np.array([
        float(np.corrcoef(base[:, i], resid)[0, 1]) if base[:, i].var() > 0 else 0.0
        for i in range(77)
    ])
    diag["attribution"] = {
        "top_abs_contrib": [
            {"idx": int(i), "name": BASE_NAMES[i], "mean_abs_contrib": round(float(mabs[i]), 6)}
            for i in np.argsort(-mabs)[:25]
        ],
        "top_residual_corr": [
            {"idx": int(i), "name": BASE_NAMES[i], "corr_with_residual": round(float(corr[i]), 4)}
            for i in np.argsort(-np.abs(corr))[:20]
        ],
    }

    # motif analysis
    own_ready = base[:, 42] > 0
    opp_ready = base[:, 43] > 0
    ep_flag = base[:, 44] > 0
    own_passed = base[:, 40] > 0
    opp_passed = base[:, 41] > 0
    own_wins_race = base[:, 67] > 0.5
    own_clear_wins = cand_arr[:, 18] > 0.5
    own_unstop = cand_arr[:, 19] > 0.5
    opp_unstop = cand_arr[:, 20] > 0.5
    masks = {
        "own_promo_ready (f42>0)": own_ready,
        "opp_promo_ready (f43>0)": opp_ready,
        "both_ready": own_ready & opp_ready,
        "opp_ready_only": opp_ready & ~own_ready,
        "own_ready_only": own_ready & ~opp_ready,
        "ep_available (f44>0)": ep_flag,
        "own_passed_any (f40>0)": own_passed,
        "opp_passed_any (f41>0)": opp_passed,
        "no_passed_either": ~own_passed & ~opp_passed,
        "passed_race_flag (f67=1)": own_wins_race,
        "clear_race_wins": own_clear_wins,
        "own_unstoppable": own_unstop,
        "opp_unstoppable": opp_unstop,
        "headon_lock>0": cand_arr[:, 4] > 0,
        "own_immobile>0": cand_arr[:, 8] > 0,
        "opp_immobile>0": cand_arr[:, 9] > 0,
        "own_passed_supported>0": cand_arr[:, 10] > 0,
        "own_two_away>0": cand_arr[:, 2] > 0,
        "opp_two_away>0": cand_arr[:, 3] > 0,
        "own_second_max>0": cand_arr[:, 0] > 0,
    }
    diag["motif_metrics"] = [summarize_motif(k, v, y, p) for k, v in masks.items()]

    # exact forced result checks from ready flags
    forced_win = own_ready & ~opp_ready
    forced_loss = opp_ready & ~own_ready
    diag["forced_result_checks"] = {
        "own_ready_only_n": int(forced_win.sum()),
        "own_ready_only_outcome_win_frac": round(float(y[forced_win].mean()), 5) if forced_win.any() else None,
        "own_ready_only_model_logloss": round(logloss(y[forced_win], p[forced_win]), 5) if forced_win.any() else None,
        "own_ready_only_model_mean_pred": round(float(p[forced_win].mean()), 5) if forced_win.any() else None,
        "opp_ready_only_n": int(forced_loss.sum()),
        "opp_ready_only_outcome_win_frac": round(float(y[forced_loss].mean()), 5) if forced_loss.any() else None,
        "opp_ready_only_model_logloss": round(logloss(y[forced_loss], p[forced_loss]), 5) if forced_loss.any() else None,
        "opp_ready_only_model_mean_pred": round(float(p[forced_loss].mean()), 5) if forced_loss.any() else None,
        "both_ready_n": int((own_ready & opp_ready).sum()),
        "both_ready_outcome_win_frac": round(float(y[own_ready & opp_ready].mean()), 5) if (own_ready & opp_ready).any() else None,
        "both_ready_model_mean_pred": round(float(p[own_ready & opp_ready].mean()), 5) if (own_ready & opp_ready).any() else None,
    }

    # race rule consistency
    diag["race_rule_checks"] = {
        "passed_race_flag_acc": round(float(((own_wins_race) == (y >= 0.5)).mean()), 4),
        "passed_race_flag_when_own_win_n": int(own_wins_race.sum()),
        "passed_race_flag_when_own_win_actual_win": round(float(y[own_wins_race].mean()), 4) if own_wins_race.any() else None,
        "passed_race_flag_when_not_actual_win": round(float(y[~own_wins_race].mean()), 4),
        "clear_race_flag_acc": round(float(((own_clear_wins) == (y >= 0.5)).mean()), 4),
        "opp_unstoppable_n": int(opp_unstop.sum()),
        "opp_unstoppable_actual_own_win": round(float(y[opp_unstop].mean()), 4) if opp_unstop.any() else None,
        "own_unstoppable_actual_own_win": round(float(y[own_unstop].mean()), 4) if own_unstop.any() else None,
        "own_unstoppable_n": int(own_unstop.sum()),
    }

    # high-loss states
    eps = 1e-12
    loss = -(y * np.log(np.clip(p, eps, 1 - eps)) + (1 - y) * np.log(np.clip(1 - p, eps, 1 - eps)))
    thresh = float(np.quantile(loss, 0.95))
    high = loss >= thresh
    diag["high_loss"] = {
        "top5pct_loss_threshold": round(thresh, 4),
        "mean_loss_all": round(float(loss.mean()), 4),
        "mean_loss_high": round(float(loss[high].mean()), 4),
        "high_motif_rates": {
            k: round(float(v[high].mean()), 4) for k, v in masks.items()
        },
        "all_motif_rates": {
            k: round(float(v.mean()), 4) for k, v in masks.items()
        },
        "top20_high_loss_positions": [
            {
                "loss": round(float(loss[i]), 3),
                "y": int(y[i]), "pred": round(float(p[i]), 3),
                "ply": int(flat["plies"][i]),
                "game": int(flat["game_ids"][i]),
                "us": int(flat["us"][i]), "them": int(flat["them"][i]), "ep": int(flat["ep"][i]),
                "own_ready": bool(own_ready[i]), "opp_ready": bool(opp_ready[i]),
                "own_passed": round(float(base[i, 40] * 7), 1),
                "opp_passed": round(float(base[i, 41] * 7), 1),
                "race_flag": bool(own_wins_race[i]),
                "cands": {cand.CANDIDATE_NAMES[j]: round(float(cand_arr[i, j]), 3)
                          for j in range(cand.N_CANDIDATES) if cand_arr[i, j] != 0},
            }
            for i in np.argsort(-loss)[:20]
        ],
    }

    # residual correlation for candidates (which missing signals correlate with errors)
    cand_corr = []
    for j in range(cand.N_CANDIDATES):
        col = cand_arr[:, j]
        if col.var() > 1e-12:
            c = float(np.corrcoef(col, resid)[0, 1])
            # also partial: does candidate predict outcome beyond base? simple corr with residual
            cand_corr.append({"idx": 77 + j, "name": cand.CANDIDATE_NAMES[j],
                              "corr_with_residual": round(c, 4),
                              "mean": round(float(col.mean()), 4),
                              "nonzero_frac": round(float((col != 0).mean()), 4)})
        else:
            cand_corr.append({"idx": 77 + j, "name": cand.CANDIDATE_NAMES[j],
                              "corr_with_residual": 0.0, "mean": 0.0, "nonzero_frac": 0.0})
    diag["candidate_residual_corr"] = sorted(cand_corr, key=lambda r: -abs(r["corr_with_residual"]))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(diag, indent=2))
    if args.save_flat is not None:
        np.savez_compressed(
            args.save_flat,
            us=flat["us"], them=flat["them"], ep=flat["ep"],
            base=base, cand=cand_arr, y=y, values=p,
            game_ids=flat["game_ids"], plies=flat["plies"],
        )
    print(json.dumps({
        "positions": len(y),
        "logloss": diag["model_metrics"]["logloss"],
        "accuracy": diag["model_metrics"]["accuracy@0.5"],
        "duplicate_checks": pair_dups,
        "out": str(args.out),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
