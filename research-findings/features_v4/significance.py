"""Paired loss-difference confidence intervals for base vs base74+top10."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[1]
for p in (str(_ROOT), str(_HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import ai
import candidates as cand
import probe

MIRROR_74 = np.asarray(
    [(7 - (i // 4)) * 4 + (i % 4) for i in range(32)] + list(range(32, 74)),
    dtype=np.int64,
)
TOP10 = [
    "own_unstoppable", "opp_unstoppable", "own_best_attacked_progress",
    "own_second_max", "opp_second_max", "opp_two_away",
    "own_clear_race_wins", "own_passed_clean",
    "opp_immobile", "opp_best_attacked_progress",
]


def per_sample_loss(y, p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def main():
    src = _HERE / "flat_d3_rand4.npz"
    dmeta = np.load(src)
    n_games = int(dmeta["game_ids"].max()) + 1
    rng = np.random.default_rng(123)
    perm = rng.permutation(n_games)
    n_val = int(0.1 * n_games)
    n_test = int(0.1 * n_games)
    val_games = set(int(x) for x in perm[:n_val])
    test_games = set(int(x) for x in perm[n_val:n_val + n_test])
    train_games = set(int(x) for x in perm[n_val + n_test:])
    train = probe.build_canonical_dataset(src, train_games)
    val = probe.filter_unseen(probe.build_canonical_dataset(src, val_games), train["keys"])
    test = probe.filter_unseen(probe.build_canonical_dataset(src, test_games), train["keys"])
    ext = probe.filter_unseen(
        probe.build_canonical_dataset(_HERE / "flat_d6_1024.npz"), train["keys"]
    )
    unique_idx = np.asarray([i for i in range(77) if i not in (53, 54, 55)])
    top_idx = np.asarray([cand.CANDIDATE_NAMES.index(n) for n in TOP10])
    model = ai.ValueNetwork.load(_ROOT / "ai_model.json")
    W0 = np.asarray(model.hidden_weights, dtype=np.float64)
    b0 = np.asarray(model.hidden_bias, dtype=np.float64)
    Wo0 = np.asarray(model.output_weights, dtype=np.float64)
    bo0 = float(model.output_bias)

    def mat(ds, extra):
        base = ds["base"]
        if extra:
            base = base[:, unique_idx]
            c = ds["cand"][:, top_idx]
            mir = MIRROR_74
        else:
            c = None
            mir = probe.MIRROR_IDX
        return base, c, ds["y"], mir

    base, c, y, mir = mat(train, False)
    Xb, yb = probe.augment_mirror(base, None, y, mir)
    wb, bb = probe.fit_logistic(Xb, yb, epochs=35, batch_size=4096, lr=0.02, l2=1e-4, seed=0)
    base, c, y, mir = mat(train, True)
    Xe, ye = probe.augment_mirror(base, c, y, mir)
    we, be = probe.fit_logistic(Xe, ye, epochs=35, batch_size=4096, lr=0.02, l2=1e-4, seed=0)

    # warm-start MLP seed 0
    Wb = np.zeros((W0.shape[0], 77))
    Wb[:, :77] = W0
    Wbe = np.zeros((W0.shape[0], 74 + len(TOP10)))
    Wbe[:, :74] = W0[:, unique_idx]
    pb = probe.fit_mlp(Xb, yb, hidden=32, epochs=10, batch_size=1024, lr=0.001,
                       l2=1e-4, seed=0, init_params=(Wb, b0, Wo0, bo0))
    pe = probe.fit_mlp(Xe, ye, hidden=32, epochs=10, batch_size=1024, lr=0.001,
                       l2=1e-4, seed=0, init_params=(Wbe, b0, Wo0, bo0))

    res = {}
    for nm, ds in [("val", val), ("test", test), ("ext_d6", ext)]:
        out = {}
        base, c, y, mir = mat(ds, False)
        X1b, X2b, _ = probe.eval_matrix({"base": base, "y": y}, None, mir)
        base_e, ce, ye, mire = mat(ds, True)
        X1e, X2e, _ = probe.eval_matrix({"base": base_e, "y": ye}, ce, mire)
        for model_name, pred_b, pred_e in [
            ("logistic", lambda M: probe.predict_logistic(wb, bb, M),
             lambda M: probe.predict_logistic(we, be, M)),
            ("mlp_warmstart", lambda M: probe.predict_mlp(pb, M),
             lambda M: probe.predict_mlp(pe, M)),
        ]:
            lb = np.concatenate([per_sample_loss(y, pred_b(X1b)),
                                 per_sample_loss(y, pred_b(X2b))])
            le = np.concatenate([per_sample_loss(ye, pred_e(X1e)),
                                 per_sample_loss(ye, pred_e(X2e))])
            d = le - lb
            # naive SE across mirrored rows /2 (pairs)
            d_pair = 0.5 * (d[:len(y)] + d[len(y):])
            se = float(np.std(d_pair, ddof=1) / np.sqrt(len(d_pair)))
            # cluster by game id if available
            games = ds["games"]
            uniq_g = np.unique(games)
            cluster_means = np.asarray([
                float(np.mean(d_pair[games == g])) for g in uniq_g
            ])
            se_cluster = float(np.std(cluster_means, ddof=1) / np.sqrt(len(cluster_means)))
            out[model_name] = {
                "base_logloss": round(float(lb.mean()), 5),
                "extra_logloss": round(float(le.mean()), 5),
                "delta_logloss": round(float(d.mean()), 5),
                "delta_pct": round(100 * float(d.mean()) / float(lb.mean()), 2),
                "se_naive": round(se, 6),
                "se_game_cluster": round(se_cluster, 6),
                "ci95_game_cluster": [round(float(d.mean() - 1.96 * se_cluster), 5),
                                      round(float(d.mean() + 1.96 * se_cluster), 5)],
                "n_states": int(len(y)),
            }
        res[nm] = out
    (_HERE / "significance.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
