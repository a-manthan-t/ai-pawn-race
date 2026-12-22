"""Linear / small-MLP probes comparing 77 baseline features with candidates.

Uses game-level train/val/test splits, canonicalises left-right symmetry,
removes cross-split duplicate states, and evaluates also on a held-out d6
self-play position set.
"""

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

import candidates as cand
import train

MIRROR_IDX = np.asarray(train._MIRROR_IDX, dtype=np.int64)
_REV_BYTE = np.asarray(
    [int(f"{i:08b}"[::-1], 2) for i in range(256)], dtype=np.uint8
)


def mirror_u64(arr: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(arr, dtype=np.uint64)
    b = a.view(np.uint8).reshape(-1, 8)
    out = _REV_BYTE[b].copy()
    return out.view(np.uint64).reshape(-1)


def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def logloss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-12, 1.0 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def build_canonical_dataset(
    path: Path,
    keep_games: set[int] | None = None,
):
    """Return canonical unique rows with averaged outcomes and base features."""
    d = np.load(path)
    us_all = d["us"]
    them_all = d["them"]
    ep_all = d["ep"]
    base_all = d["base"]
    cand_all = d["cand"]
    y_all = d["y"]
    games_all = d["game_ids"]
    if keep_games is not None:
        mask = np.asarray([int(g) in keep_games for g in games_all], dtype=bool)
        us_all, them_all, ep_all = us_all[mask], them_all[mask], ep_all[mask]
        base_all, cand_all, y_all = base_all[mask], cand_all[mask], y_all[mask]
        games_all = games_all[mask]
    us, them, ep = us_all, them_all, ep_all
    base, cand_arr, y, games = base_all, cand_all, y_all, games_all

    mus = mirror_u64(us)
    mthem = mirror_u64(them)
    mep = mirror_u64(ep)
    rows: dict[tuple[int, int, int], dict] = {}
    n = len(us)
    for i in range(n):
        ka = (int(us[i]), int(them[i]), int(ep[i]))
        kb = (int(mus[i]), int(mthem[i]), int(mep[i]))
        if kb < ka:
            key = kb
            flipped = True
        else:
            key = ka
            flipped = False
        rec = rows.get(key)
        if rec is None:
            rec = {"sum_y": 0.0, "count": 0, "games": [], "base": None,
                   "cand": cand_arr[i].copy()}
            rows[key] = rec
        rec["sum_y"] += float(y[i])
        rec["count"] += 1
        rec["games"].append(int(games[i]))
        if rec["base"] is None:
            rec["base"] = (
                base[i][MIRROR_IDX].copy() if flipped else base[i].copy()
            )
    keys = list(rows.keys())
    n = len(keys)
    out_us = np.empty((n, 3), dtype=np.uint64)
    out_base = np.empty((n, 77), dtype=np.float32)
    out_cand = np.empty((n, cand.N_CANDIDATES), dtype=np.float32)
    out_y = np.empty(n, dtype=np.float32)
    out_games = np.empty(n, dtype=np.int32)
    out_counts = np.empty(n, dtype=np.int32)
    for i, k in enumerate(keys):
        rec = rows[k]
        out_us[i] = (np.uint64(k[0]), np.uint64(k[1]), np.uint64(k[2]))
        out_base[i] = rec["base"].astype(np.float32)
        out_cand[i] = rec["cand"].astype(np.float32)
        out_y[i] = rec["sum_y"] / rec["count"]
        out_games[i] = rec["games"][0]
        out_counts[i] = rec["count"]
    return {
        "us": out_us, "base": out_base, "cand": out_cand,
        "y": out_y, "games": out_games, "counts": out_counts,
        "keys": set(keys),
    }


def filter_unseen(ds: dict, train_keys: set[tuple[int, int, int]]) -> dict:
    keep = np.asarray([
        i for i in range(len(ds["y"]))
        if tuple(int(x) for x in ds["us"][i]) not in train_keys
    ], dtype=np.int64)
    out = {}
    for k, v in ds.items():
        if k == "keys":
            continue
        if isinstance(v, np.ndarray) and len(v) == len(ds["y"]):
            out[k] = v[keep]
    return out


def augment_mirror(base: np.ndarray, cand_arr: np.ndarray | None, y: np.ndarray,
                   mirror_idx: np.ndarray = MIRROR_IDX):
    base_m = base[:, mirror_idx]
    if cand_arr is None:
        X = np.concatenate([base, base_m], axis=0)
    else:
        X = np.concatenate(
            [np.concatenate([base, cand_arr], axis=1),
             np.concatenate([base_m, cand_arr], axis=1)], axis=0
        )
    yy = np.concatenate([y, y], axis=0)
    return X, yy


def eval_matrix(ds: dict, cand_arr: np.ndarray | None,
                mirror_idx: np.ndarray = MIRROR_IDX):
    base = ds["base"]
    base_m = base[:, mirror_idx]
    y = ds["y"]
    if cand_arr is None:
        return base, base_m, y
    c = cand_arr
    return (
        np.concatenate([base, c], axis=1),
        np.concatenate([base_m, c], axis=1),
        y,
    )


def fit_logistic(
    X: np.ndarray, y: np.ndarray, *,
    epochs: int = 30, batch_size: int = 4096,
    lr: float = 0.02, l2: float = 1e-4, seed: int = 0,
):
    rng = np.random.default_rng(seed)
    n, d = X.shape
    w = np.zeros(d, dtype=np.float64)
    b = 0.0
    mw = np.zeros(d, dtype=np.float64)
    vw = np.zeros(d, dtype=np.float64)
    mb = vb = 0.0
    b1, b2 = 0.9, 0.999
    eps = 1e-8
    step = 0
    order = np.arange(n)
    for ep in range(epochs):
        rng.shuffle(order)
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            Xb = X[idx].astype(np.float64)
            yb = y[idx].astype(np.float64)
            p = sigmoid(Xb @ w + b)
            diff = p - yb
            inv = 1.0 / len(idx)
            gw = (Xb.T @ diff) * inv + l2 * w
            gb = float(diff.mean())
            step += 1
            mw = b1 * mw + (1 - b1) * gw
            vw = b2 * vw + (1 - b2) * gw * gw
            mb = b1 * mb + (1 - b1) * gb
            vb = b2 * vb + (1 - b2) * gb * gb
            lr_t = lr * math.sqrt(1 - b2 ** step) / (1 - b1 ** step)
            w -= lr_t * mw / (np.sqrt(vw) + eps)
            w *= (1.0 - lr * l2)
            b -= lr_t * mb / (math.sqrt(vb) + eps)
    return w, b


def predict_logistic(w, b, X):
    return sigmoid(X.astype(np.float64) @ w + b)


def fit_mlp(
    X: np.ndarray, y: np.ndarray, *, hidden: int = 32,
    epochs: int = 12, batch_size: int = 1024,
    lr: float = 0.01, l2: float = 1e-4, seed: int = 0,
    init_params=None,
):
    rng = np.random.default_rng(seed)
    n, d = X.shape
    if init_params is not None:
        W_h0, b_h0, W_o0, b_o_arr = init_params
        params = [
            np.array(W_h0, dtype=np.float64, copy=True),
            np.array(b_h0, dtype=np.float64, copy=True),
            np.array(W_o0, dtype=np.float64, copy=True),
            np.asarray([float(np.asarray(b_o_arr).reshape(-1)[0])], dtype=np.float64),
        ]
        W_h, b_h, W_o = params[0], params[1], params[2]
    else:
        W_h = rng.normal(0, math.sqrt(6.0 / (d + hidden)), size=(hidden, d))
        b_h = np.zeros(hidden)
        W_o = rng.normal(0, math.sqrt(6.0 / (hidden + 1)), size=(hidden,))
        b_o = 0.0
        params = [W_h, b_h, W_o, np.asarray([b_o])]
    ms = [np.zeros_like(p) for p in params]
    vs = [np.zeros_like(p) for p in params]
    b1, b2, eps = 0.9, 0.999, 1e-8
    step = 0
    order = np.arange(n)
    for ep in range(epochs):
        rng.shuffle(order)
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            Xb = X[idx].astype(np.float64)
            yb = y[idx].astype(np.float64)
            zh = Xb @ W_h.T + b_h
            h = np.tanh(zh)
            logits = h @ W_o + params[3][0]
            p = sigmoid(logits)
            diff = p - yb
            inv = 1.0 / len(idx)
            grad_bo = diff.mean()
            grad_Wo = (h.T @ diff) * inv
            d1 = diff[:, None] * W_o[None, :] * (1.0 - h * h)
            grad_bh = d1.mean(axis=0)
            grad_Wh = (d1.T @ Xb) * inv
            grads = [grad_Wh, grad_bh, grad_Wo, np.asarray([grad_bo])]
            step += 1
            for k in range(4):
                g = grads[k]
                if k in (0, 2):
                    g = g + l2 * params[k]
                ms[k] = b1 * ms[k] + (1 - b1) * g
                vs[k] = b2 * vs[k] + (1 - b2) * g * g
                lr_t = lr * math.sqrt(1 - b2 ** step) / (1 - b1 ** step)
                params[k] -= lr_t * ms[k] / (np.sqrt(vs[k]) + eps)
                if k in (0, 2):
                    params[k] *= (1.0 - lr * l2)
    return params


def predict_mlp(params, X):
    W_h, b_h, W_o, b_o = params
    h = np.tanh(X.astype(np.float64) @ W_h.T + b_h)
    return sigmoid(h @ W_o + b_o[0])


def evaluate(predict_fn, ds, cand_arr=None, mirror_idx=MIRROR_IDX):
    X1, X2, y = eval_matrix(ds, cand_arr, mirror_idx)
    p1 = predict_fn(X1)
    p2 = predict_fn(X2)
    # concatenate both orientations for symmetric evaluation
    p = np.concatenate([p1, p2])
    yy = np.concatenate([y, y])
    ll = logloss(yy, p)
    br = brier(yy, p)
    # paired delta later
    return ll, br, p, yy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["logistic", "mlp"], required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=0.02)
    parser.add_argument("--l2", type=float, default=1e-4)
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sets", type=str, default="base,base74,base_all,base74_all")
    parser.add_argument("--warm-start", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    src = _HERE / "flat_d3_rand4.npz"
    dmeta = np.load(src)
    n_games = int(dmeta["game_ids"].max()) + 1
    rng = np.random.default_rng(123)
    perm = rng.permutation(n_games)
    n_val = max(1, int(0.1 * n_games))
    n_test = max(1, int(0.1 * n_games))
    val_games = set(int(x) for x in perm[:n_val])
    test_games = set(int(x) for x in perm[n_val:n_val + n_test])
    train_games = set(int(x) for x in perm[n_val + n_test:])
    train = build_canonical_dataset(src, train_games)
    val = build_canonical_dataset(src, val_games)
    test = build_canonical_dataset(src, test_games)
    train_keys = train["keys"]
    val = filter_unseen(val, train_keys)
    test = filter_unseen(test, train_keys)
    ext_all = build_canonical_dataset(_HERE / "flat_d6_1024.npz")
    ext = filter_unseen(ext_all, train_keys)
    print(
        f"canonical rows train {len(train['y'])} val {len(val['y'])} "
        f"test {len(test['y'])} ext_d6 {len(ext['y'])} ({time.time()-t0:.1f}s)",
        flush=True,
    )

    unique_idx = np.asarray([i for i in range(77) if i not in (53, 54, 55)])
    MIRROR_74 = np.asarray(
        [(7 - (i // 4)) * 4 + (i % 4) for i in range(32)] + list(range(32, 74)),
        dtype=np.int64,
    )
    selected_names = [
        "own_second_max", "opp_second_max",
        "own_two_away", "opp_two_away",
        "own_blocked_by_own", "opp_blocked_by_own",
        "own_passed_progress_sum", "opp_passed_progress_sum",
        "own_passed_clean", "opp_passed_clean",
        "own_best_attacked_progress", "opp_best_attacked_progress",
        "own_clear_race_wins", "own_unstoppable", "opp_unstoppable",
        "own_immobile", "opp_immobile",
        "own_headon_locks",
    ]
    selected_idx = np.asarray(
        [cand.CANDIDATE_NAMES.index(n) for n in selected_names]
    )

    def make_inputs(kind: str, ds: dict):
        base = ds["base"]
        c = ds["cand"]
        y = ds["y"]
        if kind == "base":
            return base, None, y, MIRROR_IDX
        if kind == "base74":
            return base[:, unique_idx], None, y, MIRROR_74
        if kind == "base_all":
            return base, c, y, MIRROR_IDX
        if kind == "base74_all":
            return base[:, unique_idx], c, y, MIRROR_74
        if kind == "base_sel":
            return base, c[:, selected_idx], y, MIRROR_IDX
        raise ValueError(kind)

    shipped_model = None
    shipped_init = None
    if args.warm_start:
        import ai
        shipped_model = ai.ValueNetwork.load(_ROOT / "ai_model.json")
        shipped_init = (
            np.asarray(shipped_model.hidden_weights, dtype=np.float64),
            np.asarray(shipped_model.hidden_bias, dtype=np.float64),
            np.asarray(shipped_model.output_weights, dtype=np.float64),
            float(shipped_model.output_bias),
        )

    def make_init_params(kind: str, d: int):
        if shipped_init is None:
            return None
        W0, b0, Wo0, bo0 = shipped_init
        W = np.zeros((W0.shape[0], d), dtype=np.float64)
        if kind in ("base", "base_all", "base_sel"):
            W[:, :77] = W0
        elif kind in ("base74", "base74_all"):
            W[:, :74] = W0[:, unique_idx]
        return W, b0, Wo0, bo0

    sets = args.sets.split(",")
    results = {}
    for kind in sets:
        t1 = time.time()
        base_t, cand_t, y_t, mir_idx = make_inputs(kind, train)
        X, yy = augment_mirror(base_t, cand_t, y_t, mir_idx)
        del base_t, cand_t, y_t
        seed_metrics = []
        for s in range(args.seeds):
            if args.mode == "logistic":
                w, b = fit_logistic(
                    X, yy, epochs=args.epochs, batch_size=4096,
                    lr=args.lr, l2=args.l2, seed=s,
                )
                pred = lambda M, w=w, b=b: predict_logistic(w, b, M)
            else:
                params = fit_mlp(
                    X, yy, hidden=args.hidden, epochs=args.epochs,
                    batch_size=args.batch, lr=args.lr, l2=args.l2, seed=s,
                    init_params=make_init_params(kind, X.shape[1]),
                )
                pred = lambda M, params=params: predict_mlp(params, M)
            m = {}
            for nm, ds in [("train", train), ("val", val), ("test", test), ("ext_d6", ext)]:
                base_d, cand_d, y_d, mir_d = make_inputs(kind, ds)
                ds2 = {"base": base_d, "y": y_d}
                ll, br, p, yt = evaluate(pred, ds2, cand_d, mir_d)
                m[nm] = {"logloss": round(ll, 5), "brier": round(br, 5)}
            seed_metrics.append(m)
        agg = {}
        for nm in ("train", "val", "test", "ext_d6"):
            agg[nm] = {
                "logloss": round(float(np.mean([m[nm]["logloss"] for m in seed_metrics])), 5),
                "logloss_std": round(float(np.std([m[nm]["logloss"] for m in seed_metrics])), 5),
                "brier": round(float(np.mean([m[nm]["brier"] for m in seed_metrics])), 5),
            }
        results[kind] = {"metrics": agg, "seconds": round(time.time() - t1, 1),
                         "seeds": seed_metrics}
        print(kind, agg, f"({results[kind]['seconds']}s)", flush=True)

    args.out.write_text(json.dumps({
        "mode": args.mode, "epochs": args.epochs, "hidden": args.hidden,
        "warm_start": bool(args.warm_start),
        "lr": args.lr, "l2": args.l2, "seeds": args.seeds,
        "n_train_augmented": int(len(train["y"]) * 2),
        "n_val": int(len(val["y"])), "n_test": int(len(test["y"])),
        "n_ext_d6": int(len(ext["y"])),
        "sets": results,
        "selected_names": selected_names,
    }, indent=2))
    print("done", args.out)


if __name__ == "__main__":
    main()
