"""Numba-parallel exact-solvability analysis over recorded game positions."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from numba import njit, prange

HERE = Path(__file__).resolve().parent
snap = HERE / "snapshot"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(snap))

import exact_lib as ex

_U64 = np.uint64


@njit(parallel=True)
def analyze_positions_nb(
    us_arr,
    them_arr,
    ep_arr,
    counts,
    budget,
    ex_hash_pool,
    ex_us_pool,
    ex_them_pool,
    ex_ep_pool,
    ex_flag_pool,
    ex_move_pool,
    res_out,
    nodes_out,
):
    n_threads = ex_hash_pool.shape[0]
    n_games = counts.shape[0]
    max_plies = us_arr.shape[1]
    for tid in prange(n_threads):
        eh = ex_hash_pool[tid]
        eu = ex_us_pool[tid]
        et = ex_them_pool[tid]
        ee = ex_ep_pool[tid]
        ef = ex_flag_pool[tid]
        em = ex_move_pool[tid]
        for g in range(tid, n_games, n_threads):
            count = counts[g]
            for ply in range(count):
                counter = np.zeros(1, dtype=np.int64)
                counter[0] = budget
                r = ex._exact_win_nb(
                    us_arr[g, ply],
                    them_arr[g, ply],
                    ep_arr[g, ply],
                    eh, eu, et, ee, ef, em,
                    counter,
                    True,
                )
                res_out[g, ply] = r
                nodes_out[g, ply] = budget - counter[0]


def alloc_pool(n_threads: int, size: int):
    return tuple(
        np.zeros((n_threads, size), dtype=dt)
        for dt in (np.uint64, np.uint64, np.uint64, np.uint64, np.int8, np.int32)
    )


def analyze_games(data, *, budget: int, threads: int = 8, tt_size: int = 1 << 18):
    counts = np.asarray(data["counts"], dtype=np.int64)
    n = counts.shape[0]
    max_plies = data["us"].shape[1]
    res = np.full((n, max_plies), -2, dtype=np.int8)
    nodes = np.zeros((n, max_plies), dtype=np.int64)
    pool = alloc_pool(threads, tt_size)
    analyze_positions_nb(
        np.asarray(data["us"], dtype=np.uint64),
        np.asarray(data["them"], dtype=np.uint64),
        np.asarray(data["ep"], dtype=np.uint64),
        counts,
        int(budget),
        *pool,
        res,
        nodes,
    )
    return res, nodes
