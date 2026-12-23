"""Tests for the Pawn Race value-network engine in ``ai.py``."""

from __future__ import annotations

import contextlib
import inspect
import io
import json
import math
import random
import tempfile
import threading
import time
import unittest
from collections.abc import Sequence
from pathlib import Path
from unittest import mock

import ai
import pawnrace as pr


class FeatureAndModelTest(unittest.TestCase):
    def test_shipped_model_loads_and_scores_positions(self) -> None:
        path = Path(ai.__file__).with_name("ai_model.json")
        self.assertLess(path.stat().st_size, 1_000_000)
        model = ai.ValueNetwork.load(path)
        self.assertIsInstance(model, ai.SparsePairwiseNetwork)
        self.assertEqual(model.input_dim, ai.SPARSE_V6_FEATURE_DIM)
        self.assertEqual(model.hidden_dim, 256)
        for white_gap in pr.FILES:
            for black_gap in pr.FILES:
                prediction = ai.evaluate_position(
                    model, *pr.initial_position(white_gap, black_gap)
                )
                self.assertGreaterEqual(prediction, 0.0)
                self.assertLessEqual(prediction, 1.0)
        white_gap, black_gap = ai.choose_gaps(model)
        self.assertIn(white_gap, pr.FILES)
        self.assertIn(black_gap, pr.FILES)

    def test_feature_dimension_and_finiteness(self) -> None:
        us, them, ep = pr.initial_position("a", "a")
        features = ai.position_features(us, them, ep)
        self.assertEqual(len(features), ai.FEATURE_DIM)
        self.assertTrue(all(math.isfinite(value) for value in features))
        # Unavailable clear-path/passed-pawn distances use sentinel 8/7.
        self.assertTrue(all(-1.2 <= value <= 1.2 for value in features))
        # Aggregate counts start at 7/7 with no progress or advantage.
        self.assertEqual(features[32], 1.0)
        self.assertEqual(features[33], 1.0)
        self.assertEqual(features[34], 0.0)
        self.assertEqual(features[35], 0.0)
        self.assertEqual(features[44], 0.0)

    def test_feature_semantics_for_structure_and_en_passant(self) -> None:
        # Free a2 pawn: enemy h7 is not ahead on a/b files.
        features = ai.position_features(1 << 8, 1 << 55, 0)
        self.assertAlmostEqual(features[40], 1.0 / 7.0)
        self.assertAlmostEqual(features[41], 1.0 / 7.0)
        # Enemy b7 blocks the a2 pawn's passed status, and vice versa.
        features = ai.position_features(1 << 8, 1 << 49, 0)
        self.assertEqual(features[40], 0.0)
        self.assertEqual(features[41], 0.0)

        # Two white pawns on the a-file: most advanced is a4 (progress 2).
        features = ai.position_features((1 << 8) | (1 << 24), 0, 0)
        self.assertEqual(features[0], 1.0)  # own presence on a-file
        self.assertEqual(features[1], 0.0)  # no enemy on a-file
        self.assertAlmostEqual(features[2], 2.0 / 6.0)
        self.assertAlmostEqual(features[32], 2.0 / 7.0)

        # Immediate promotion threats on a7 (own) and b2 (opponent).
        features = ai.position_features(1 << 48, 1 << 9, 0)
        self.assertAlmostEqual(features[42], 1.0 / 7.0)
        self.assertAlmostEqual(features[43], 1.0 / 7.0)

        # En passant target and available en passant capture are reflected.
        us, them, ep = pr.initial_position("a", "a")
        move = pr.parse_move(us, them, ep, "e4", by_white=True)
        self.assertIsNotNone(move)
        if move is None:
            self.fail("e4 should be legal")
        child = pr.make_child(us, them, ep, move)
        child_features = ai.position_features(*child)
        # No White pawn attacks d3, so the uncapturable EP target is cleared.
        self.assertEqual(child_features[44], 0.0)

        # A White e5 pawn can capture en passant on d6 after Black d7-d5.
        ep_state = (1 << 36, 1 << 35, 1 << 43)
        self.assertEqual(ai.position_features(*ep_state)[44], 1.0)
        # With the en passant target on c6, e5 cannot capture.
        no_capture = ai.position_features(1 << 36, 1 << 35, 1 << 42)
        self.assertEqual(no_capture[44], 0.0)

    def test_tactical_feature_semantics(self) -> None:
        initial = ai.position_features(*pr.initial_position("g", "c"))
        self.assertEqual(len(initial), ai.FEATURE_DIM)
        self.assertEqual(initial[45:51], (0.0,) * 6)
        self.assertAlmostEqual(initial[51], 1.0)
        self.assertAlmostEqual(initial[52], 1.0)
        self.assertEqual(initial[53:55], (0.0, 0.0))
        self.assertEqual(initial[55], 0.0)
        self.assertAlmostEqual(initial[56], 1.0 / 6.0)
        self.assertAlmostEqual(initial[57], 1.0 / 6.0)
        self.assertEqual(initial[58:60], (0.0, 0.0))

        # White b4 and Black c5 attack each other: both capturable/hanging.
        features = ai.position_features(1 << 25, 1 << 34, 0)
        self.assertAlmostEqual(features[45], 1.0 / 7.0)
        self.assertAlmostEqual(features[46], 1.0 / 7.0)
        self.assertAlmostEqual(features[47], 1.0 / 7.0)
        self.assertAlmostEqual(features[48], 1.0 / 7.0)
        self.assertAlmostEqual(features[58], 0.0)
        self.assertAlmostEqual(features[59], 0.0)

        # Blocked pawns: a2 cannot advance because a3 is occupied; Black a3
        # cannot advance because a2 is occupied.
        blocked = ai.position_features(1 << 8, 1 << 16, 0)
        self.assertAlmostEqual(blocked[49], 1.0 / 7.0)
        self.assertAlmostEqual(blocked[50], 1.0 / 7.0)
        self.assertEqual(blocked[51], 0.0)
        self.assertEqual(blocked[52], 0.0)
        # A Black pawn on a4 blocks White's double push from a2 (race is
        # 0/6); Black's a4 pawn is three steps from promotion (3/6) while
        # the h7 pawn is at progress 0.
        blocked_double = ai.position_features(
            1 << 8, (1 << 55) | (1 << 24), 0
        )
        self.assertEqual(blocked_double[56], 0.0)
        self.assertAlmostEqual(blocked_double[57], 3.0 / 6.0)
        # With open files both sides count the double push as one step.
        open_double = ai.position_features(1 << 8, 1 << 55, 0)
        self.assertAlmostEqual(open_double[56], 1.0 / 6.0)
        self.assertAlmostEqual(open_double[57], 1.0 / 6.0)

        # a7 is a promotion-ready pawn and an unstoppable passer.
        ready = ai.position_features(1 << 48, 1 << 55, 0)
        self.assertAlmostEqual(ready[42], 1.0 / 7.0)
        self.assertAlmostEqual(ready[43], 0.0)
        self.assertEqual(ready[53], 1.0)
        self.assertAlmostEqual(ready[55], 0.0)

    def test_race_and_structure_features(self) -> None:
        # White b6+d2 vs Black h7: own clear-path distance 2, opp 5.
        race = ai.position_features((1 << 41) | (1 << 11), 1 << 55, 0)
        self.assertAlmostEqual(race[64], 2.0 / 7.0)
        self.assertAlmostEqual(race[65], 5.0 / 7.0)
        self.assertAlmostEqual(race[66], 3.0 / 7.0)
        self.assertEqual(race[67], 1.0)
        self.assertAlmostEqual(race[68], 2.0 / 7.0)
        self.assertAlmostEqual(race[69], 5.0 / 7.0)
        initial = ai.position_features(
            *pr.initial_position("a", "a")
        )
        self.assertAlmostEqual(initial[62], 1.0)  # 7 double pushes
        self.assertAlmostEqual(initial[63], 1.0)
        self.assertAlmostEqual(initial[73], 0.0)  # no stacked files

    def test_tactical_feature_positive_cases_and_edge_files(self) -> None:
        # Black b2 pawn is promotion-ready; White h7 pawn is too.
        ready = ai.position_features(1 << 55, 1 << 9, 0)
        self.assertAlmostEqual(ready[42], 1.0 / 7.0)
        self.assertAlmostEqual(ready[43], 1.0 / 7.0)
        self.assertEqual(ready[53], 1.0)
        self.assertEqual(ready[54], 1.0)

        # b4 is attacked by c5 and defended by c3: a trade, not hanging.
        trade = ai.position_features((1 << 25) | (1 << 18), 1 << 34, 0)
        self.assertAlmostEqual(trade[47], 0.0)
        self.assertAlmostEqual(trade[58], 1.0 / 7.0)
        self.assertAlmostEqual(trade[48], 1.0 / 7.0)
        self.assertAlmostEqual(trade[59], 0.0)

        # Edge files: h4 and g5 attack each other across the h-file edge.
        edge = ai.position_features(1 << 31, 1 << 38, 0)
        self.assertAlmostEqual(edge[45], 1.0 / 7.0)
        self.assertAlmostEqual(edge[46], 1.0 / 7.0)
        self.assertAlmostEqual(edge[47], 1.0 / 7.0)
        self.assertAlmostEqual(edge[48], 1.0 / 7.0)

        # En passant on the a-file (a6) from b5 and on the b-file (b6)
        # from a5 must not wrap around the edge of the board.
        ep_a6 = ai.position_features(1 << 33, 1 << 32, 1 << 40)
        self.assertEqual(ep_a6[44], 1.0)
        ep_b6 = ai.position_features(1 << 32, 1 << 33, 1 << 41)
        self.assertEqual(ep_b6[44], 1.0)
        no_ep = ai.position_features(1 << 33, 1 << 32, 0)
        self.assertEqual(no_ep[44], 0.0)

    def test_v4_replacement_and_appended_features(self) -> None:
        # b4 and c5 attack each other: best attacked progress is 2/6 both ways.
        attacked = ai.position_features(1 << 25, 1 << 34, 0)
        self.assertAlmostEqual(attacked[55], 2.0 / 6.0)
        self.assertAlmostEqual(attacked[83], 2.0 / 6.0)

        # Own unstoppable / opponent unstoppable flags.
        own_unstop = ai.position_features(1 << 8, 1 << 47, 0)
        self.assertEqual(own_unstop[53], 1.0)
        opp_unstop = ai.position_features(1 << 8, 1 << 15, 0)
        self.assertEqual(opp_unstop[54], 1.0)

        # Second-most-advanced own pawn (a4 progress 2, b3 progress 1).
        second = ai.position_features((1 << 24) | (1 << 17), 0, 0)
        self.assertAlmostEqual(second[38], 2.0 / 6.0)
        self.assertAlmostEqual(second[77], 1.0 / 6.0)

        # Opponent pawn on rank index 2 (two moves from promotion).
        two_away = ai.position_features(0, 1 << 17, 0)
        self.assertAlmostEqual(two_away[79], 1.0 / 7.0)

        # Stacked own pawn blocks clean-passer status for the rear pawn.
        stacked = ai.position_features((1 << 8) | (1 << 24), 0, 0)
        self.assertAlmostEqual(stacked[40], 2.0 / 7.0)
        self.assertAlmostEqual(stacked[81], 1.0 / 7.0)

        # Blocked opponent pawn with no capture is immobile.
        immobile = ai.position_features(1 << 8, 1 << 16, 0)
        self.assertAlmostEqual(immobile[82], 1.0 / 7.0)

        # Clear-file race flag mirrors the passed race signal when no blockers.
        race = ai.position_features(
            (1 << 41) | (1 << 11), 1 << 55, 0
        )
        self.assertAlmostEqual(race[64], 2.0 / 7.0)
        self.assertAlmostEqual(race[65], 5.0 / 7.0)
        self.assertEqual(race[80], 1.0)

    def test_one_layer_model_roundtrip_and_packed_parity(self) -> None:
        model = ai.OneLayerValueNetwork.create(hidden_dim=8, seed=201)
        state = pr.initial_position("c", "f")
        features = ai.position_features(*state)
        packed = model._pack_inference()
        self.assertTrue(ai.packed_inference_ok(model))
        self.assertAlmostEqual(
            model._predict_packed(features, packed),
            model.predict(features),
            places=14,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model_v2.json"
            model.save(path)
            self.assertLess(path.stat().st_size, 1_000_000)
            loaded = ai.ValueNetwork.load(path)
        self.assertIsInstance(loaded, ai.OneLayerValueNetwork)
        self.assertEqual(loaded.input_dim, ai.FEATURE_DIM)
        self.assertEqual(loaded.hidden_dim, 8)
        self.assertAlmostEqual(
            loaded.predict(features), model.predict(features), delta=1e-12
        )
        self.assertAlmostEqual(
            ai.evaluate_position(loaded, *state),
            ai.evaluate_position(model, *state),
            delta=1e-12,
        )
        # A v2 dict with malformed fields is still rejected.
        for layers in (2, True, 1.0, "1"):
            with self.subTest(layers=layers):
                bad = model.to_dict()
                bad["layers"] = layers
                with self.assertRaises(ValueError):
                    ai.ValueNetwork.from_dict(bad)

    def test_choose_move_respects_time_limit_and_stop_event(self) -> None:
        model = ai.ValueNetwork.load(
            Path(ai.__file__).with_name("ai_model.json")
        )
        state = pr.initial_position("a", "a")
        moves = pr.generate_moves(*state)
        start = time.monotonic()
        move = ai.choose_move(
            model,
            *state,
            search_depth=12,
            win_delay_penalty=0.02,
            exact_endgame=True,
            time_limit=0.05,
        )
        self.assertLess(time.monotonic() - start, 0.5)
        self.assertIn(move, moves)
        stop = threading.Event()
        stop.set()
        start = time.monotonic()
        move = ai.choose_move(
            model, *state, search_depth=6, stop_event=stop
        )
        self.assertLess(time.monotonic() - start, 0.5)
        self.assertIn(move, moves)
        # The exact endgame branch also honors cancellation.
        exact_state = ((1 << 40) | (1 << 15), 1 << 50, 0)
        exact_moves = pr.generate_moves(*exact_state)
        start = time.monotonic()
        move = ai.choose_move(
            model,
            *exact_state,
            search_depth=2,
            exact_endgame=True,
            stop_event=stop,
        )
        self.assertLess(time.monotonic() - start, 0.5)
        self.assertIn(move, exact_moves)
        for bad in (0.0, -1.0, float("nan"), float("inf"), True, "1"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    ai.choose_move(
                        model,
                        *state,
                        time_limit=bad,  # type: ignore[arg-type]
                    )

    def test_unbounded_search_uses_time_limit_and_falls_back(self) -> None:
        model = ai.ValueNetwork.load(
            Path(ai.__file__).with_name("ai_model.json")
        )
        state = pr.initial_position("a", "a")
        moves = pr.generate_moves(*state)
        start = time.monotonic()
        move = ai.choose_move(
            model, *state, search_depth=None, time_limit=0.05
        )
        self.assertLess(time.monotonic() - start, 0.5)
        self.assertIn(move, moves)

    def test_numba_play_backend_matches_pure_and_cancels(self) -> None:
        if ai.NumbaPlayBackend is None:
            self.skipTest("Numba is not available")
        model = ai.ValueNetwork.load(
            Path(ai.__file__).with_name("ai_model.json")
        )
        backend = ai.NumbaPlayBackend(model, discount=0.98)
        state = pr.initial_position("c", "f")
        move = backend.choose_move(
            *state, max_depth=2, time_limit=None, stop_event=None
        )
        pure = ai.choose_move(
            model,
            *state,
            search_depth=2,
            win_delay_penalty=0.02,
            exact_endgame=False,
            time_limit=None,
        )
        self.assertEqual(move, pure)
        self.assertIn(move, pr.generate_moves(*state))
        for model_case in (
            ai.ValueNetwork.create(hidden_dim=8, seed=206),
            ai.OneLayerValueNetwork.create(hidden_dim=8, seed=207),
        ):
            case_backend = ai.NumbaPlayBackend(
                model_case, discount=0.98
            )
            case_move = case_backend.choose_move(
                *state, max_depth=3, time_limit=None, stop_event=None
            )
            case_pure = ai.choose_move(
                model_case,
                *state,
                search_depth=3,
                win_delay_penalty=0.02,
                exact_endgame=False,
                time_limit=None,
            )
            # The Numba backend enables selective search (QS/RFP/FP/LMR),
            # while the stdlib fallback is plain alpha-beta; both must still
            # return legal moves at the requested depth.
            self.assertIn(case_move, pr.generate_moves(*state))
            self.assertIn(case_pure, pr.generate_moves(*state))
        repeated = backend.choose_move(
            *state, max_depth=3, time_limit=None, stop_event=None
        )
        self.assertIn(repeated, pr.generate_moves(*state))
        start = time.monotonic()
        move = backend.choose_move(
            *state, max_depth=None, time_limit=0.1, stop_event=None
        )
        self.assertLess(time.monotonic() - start, 0.5)
        self.assertIn(move, pr.generate_moves(*state))
        self.assertGreaterEqual(backend.last_completed_depth, 1)
        chooser = ai.make_chooser(
            model, search_depth=2, time_limit=0.5, ponder=False
        )
        self.addCleanup(chooser.close)
        self.assertIsNotNone(chooser.numba_backend)
        self.assertIn(chooser(*state), pr.generate_moves(*state))
        stop = threading.Event()
        stopper = threading.Timer(0.05, stop.set)
        stopper.start()
        start = time.monotonic()
        move = backend.choose_move(
            *state,
            max_depth=None,
            time_limit=None,
            stop_event=stop,
        )
        stopper.cancel()
        self.assertLess(time.monotonic() - start, 1.0)
        self.assertIn(move, pr.generate_moves(*state))

    def test_numba_dispatch_exclusions(self) -> None:
        model = ai.ValueNetwork.create(hidden_dim=2, seed=205)
        state = pr.initial_position("a", "a")
        legal = pr.generate_moves(*state)
        backend = mock.Mock()
        backend.choose_move.return_value = legal[0]
        ai.choose_move(
            model,
            *state,
            rng=random.Random(1),
            search_depth=2,
            time_limit=0.1,
            numba_backend=backend,
        )
        backend.choose_move.assert_not_called()
        ai.choose_move(
            model,
            *state,
            epsilon=1.0,
            search_depth=2,
            time_limit=0.1,
            numba_backend=backend,
        )
        backend.choose_move.assert_not_called()
        ai.choose_move(
            model,
            *state,
            search_depth=1,
            time_limit=0.1,
            numba_backend=backend,
        )
        backend.choose_move.assert_not_called()
        with mock.patch.object(ai, "_model_value", return_value=0.5):
            ai.choose_move(
                model,
                *state,
                search_depth=2,
                time_limit=0.1,
                numba_backend=backend,
            )
        backend.choose_move.assert_not_called()
        move = ai.choose_move(
            model,
            *state,
            search_depth=2,
            time_limit=0.1,
            numba_backend=backend,
        )
        self.assertEqual(move, legal[0])
        backend.choose_move.assert_called_once_with(
            *state,
            max_depth=2,
            time_limit=0.1,
            stop_event=None,
            exact_win_budget=0,
        )

    def test_unbounded_and_backend_validation(self) -> None:
        model = ai.ValueNetwork.load(
            Path(ai.__file__).with_name("ai_model.json")
        )
        state = pr.initial_position("a", "a")
        with self.assertRaises(ValueError):
            ai.choose_move(
                model, *state, search_depth=None, time_limit=None
            )
        with self.assertRaises(ValueError):
            ai.make_chooser(model, search_depth=None, time_limit=None)
        chooser_d1 = ai.make_chooser(
            model, search_depth=1, ponder=False
        )
        self.addCleanup(chooser_d1.close)
        self.assertIsNone(chooser_d1.numba_backend)
        if ai.NumbaPlayBackend is not None:
            for bad in (0.0, -0.1, float("nan"), 1.5, True):
                with self.subTest(discount=bad):
                    with self.assertRaises(ValueError):
                        ai.NumbaPlayBackend(model, discount=bad)
            backend = ai.NumbaPlayBackend(model, discount=0.98)
            for bad in (0, -1, True, 1.5):
                with self.subTest(max_depth=bad):
                    with self.assertRaises(ValueError):
                        backend.choose_move(
                            *state,
                            max_depth=bad,  # type: ignore[arg-type]
                            time_limit=None,
                            stop_event=None,
                        )
            for bad in (0.0, -1.0, float("nan"), True):
                with self.subTest(time_limit=bad):
                    with self.assertRaises(ValueError):
                        backend.choose_move(
                            *state,
                            max_depth=2,
                            time_limit=bad,  # type: ignore[arg-type]
                            stop_event=None,
                        )
        with mock.patch.object(ai, "NumbaPlayBackend", None):
            self.assertIsNone(ai._make_numba_backend(model, 0.98))
        with mock.patch.object(
            ai,
            "NumbaPlayBackend",
            side_effect=RuntimeError("compile failed"),
        ):
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertIsNone(ai._make_numba_backend(model, 0.98))

    def test_numba_backend_edge_validations(self) -> None:
        if ai.NumbaPlayBackend is None:
            self.skipTest("Numba is not available")
        model = ai.ValueNetwork.create(hidden_dim=4, seed=208)
        state = pr.initial_position("c", "f")
        legal = pr.generate_moves(*state)
        backend = ai.NumbaPlayBackend(model, discount=0.98)
        with self.assertRaises(ValueError):
            ai.choose_move(
                model,
                *state,
                search_depth=2,
                win_delay_penalty=0.5,
                exact_endgame=False,
                time_limit=0.1,
                numba_backend=backend,
            )
        other_model = ai.ValueNetwork.create(hidden_dim=4, seed=209)
        with self.assertRaises(ValueError):
            ai.choose_move(
                other_model,
                *state,
                search_depth=2,
                win_delay_penalty=0.02,
                exact_endgame=False,
                time_limit=0.1,
                numba_backend=backend,
            )
        with self.assertRaises(ValueError):
            backend.choose_move(
                *state,
                max_depth=None,
                time_limit=None,
                stop_event=None,
            )
        for bad in (-1, 1.5, True, "5"):
            with self.subTest(node_budget=bad):
                with self.assertRaises(ValueError):
                    backend.choose_exact_winning_move(
                        *state, bad  # type: ignore[arg-type]
                    )
        start = time.monotonic()
        move = ai.choose_move(
            model,
            *state,
            search_depth=10**19,
            time_limit=0.05,
            numba_backend=backend,
        )
        self.assertLess(time.monotonic() - start, 0.5)
        self.assertIn(move, legal)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            move = backend.choose_move(
                *state,
                max_depth=1,
                time_limit=1e10,
                stop_event=None,
            )
            time.sleep(0.02)
        self.assertIn(move, legal)
        self.assertEqual(err.getvalue(), "")

    def test_async_numba_init_falls_back_then_refreshes(self) -> None:
        model = ai.ValueNetwork.load(
            Path(ai.__file__).with_name("ai_model.json")
        )
        state = pr.initial_position("a", "a")
        legal = pr.generate_moves(*state)
        release = threading.Event()
        sentinel = object()

        def slow_init(model_arg: object, discount: float) -> object:
            release.wait(2.0)
            return sentinel

        with mock.patch.object(
            ai, "_make_numba_backend", side_effect=slow_init
        ):
            start = time.monotonic()
            chooser = ai.make_chooser(
                model, search_depth=2, time_limit=0.2, ponder=False
            )
            self.addCleanup(chooser.close)
            self.assertLess(time.monotonic() - start, 1.0)
            self.assertIsNone(chooser.numba_backend)
            move = chooser(*state)
            self.assertIn(move, legal)
            release.set()
            self.assertIsNotNone(chooser._backend_thread)
            chooser._backend_thread.join(timeout=1.0)
            chooser._refresh_numba_backend()
            self.assertIs(chooser.numba_backend, sentinel)

    def test_broken_optional_numba_import_falls_back(self) -> None:
        import os
        import subprocess
        import sys

        repo = Path(ai.__file__).resolve().parent
        with tempfile.TemporaryDirectory() as directory:
            fake = Path(directory) / "numba"
            fake.mkdir()
            (fake / "__init__.py").write_text(
                "raise OSError('broken numba shared library')\n",
                encoding="utf-8",
            )
            env = {
                **os.environ,
                "PYTHONPATH": f"{directory}{os.pathsep}{repo}",
            }
            script = (
                "import sys\n"
                "import ai, pawnrace as pr\n"
                "assert ai.NumbaPlayBackend is None\n"
                "m = ai.ValueNetwork.load('ai_model.json')\n"
                "s = pr.initial_position('a', 'a')\n"
                "mv = ai.choose_move(m, *s, search_depth=2, time_limit=0.2)\n"
                "assert mv in pr.generate_moves(*s)\n"
                "print('ok')\n"
            )
            result = subprocess.run(
                [sys.executable, "-c", script],
                cwd=str(repo),
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "ok")

    def test_remaining_bound_and_exact_gate(self) -> None:
        initial = pr.initial_position("a", "a")
        us, them, _ = initial
        self.assertEqual(ai.remaining_play_bound(us, them), 84)
        rng = random.Random(77)
        state = initial
        last_bound = 84
        for _ in range(20):
            moves = pr.generate_moves(*state)
            if not moves:
                break
            state = pr.make_child(*state, rng.choice(moves))
            bound = ai.remaining_play_bound(state[0], state[1])
            self.assertLess(bound, last_bound)
            last_bound = bound
        # Pure-Python iterative deepening stops at the remaining-play bound.
        model = ai.ValueNetwork.create(hidden_dim=2, seed=210)
        small_state = (
            (1 << 48) | (1 << 9),
            (1 << 50) | (1 << 51),
            0,
        )
        bound = ai.remaining_play_bound(small_state[0], small_state[1])
        start = time.monotonic()
        move = ai.choose_move(
            model,
            *small_state,
            search_depth=None,
            exact_endgame=False,
            time_limit=5.0,
        )
        self.assertLess(time.monotonic() - start, 1.0)
        self.assertIn(move, pr.generate_moves(*small_state))
        if ai.NumbaPlayBackend is not None:
            backend = ai.NumbaPlayBackend(model, discount=0.98)
            start = time.monotonic()
            move = backend.choose_move(
                *small_state,
                max_depth=None,
                time_limit=2.0,
                stop_event=None,
            )
            self.assertLess(time.monotonic() - start, 1.0)
            self.assertLessEqual(backend.last_completed_depth, bound)
            self.assertTrue(backend._exact_ready_event.wait(10.0))
            self.assertTrue(backend.exact_ready)
            # Exact solver gate returns a proven winning move.
            winning_state = (1 << 48, 1 << 55, 0)
            move = backend.choose_move(
                *winning_state,
                max_depth=2,
                time_limit=0.5,
                stop_event=None,
                exact_win_budget=20_000,
            )
            self.assertTrue(backend.last_exact_move)
            self.assertTrue(move[1] & pr.RANK_8)
            self.assertIn(move, pr.generate_moves(*winning_state))
            # A no-legal-move draw is not a proven win.
            self.assertIsNone(
                backend.choose_exact_winning_move(
                    1 << 8, 0, 0, 20_000
                )
            )
            # Exact gate obeys stop_event and huge budgets/deadlines safely.
            stop = threading.Event()
            stop.set()
            opening = pr.initial_position("c", "f")
            start = time.monotonic()
            move = backend.choose_move(
                *opening,
                max_depth=2,
                time_limit=0.05,
                stop_event=stop,
                exact_win_budget=2_000_000,
            )
            self.assertLess(time.monotonic() - start, 0.5)
            self.assertFalse(backend.last_exact_move)
            self.assertIn(move, pr.generate_moves(*opening))
            start = time.monotonic()
            move = backend.choose_move(
                *opening,
                max_depth=None,
                time_limit=0.05,
                stop_event=None,
                exact_win_budget=10**19,
            )
            self.assertLess(time.monotonic() - start, 0.5)
            self.assertIn(move, pr.generate_moves(*opening))

    def test_chooser_enables_exact_gate_after_min_ply(self) -> None:
        model = ai.ValueNetwork.load(
            Path(ai.__file__).with_name("ai_model.json")
        )
        state = pr.initial_position("a", "a")
        move = pr.generate_moves(*state)[0]
        budgets: list[int] = []

        def fake_choose_move(
            model_arg: object,
            us: int,
            them: int,
            ep: int,
            **kwargs: object,
        ) -> pr.Move:
            budgets.append(int(kwargs["exact_win_budget"]))
            return move

        backend = mock.Mock()
        backend.exact_ready = False
        with mock.patch.object(
            ai, "_make_numba_backend", return_value=backend
        ), mock.patch.object(
            ai, "choose_move", side_effect=fake_choose_move
        ):
            chooser = ai.make_chooser(
                model,
                time_limit=0.5,
                ponder=False,
                use_numba=True,
                exact_gate=True,
            )
            self.addCleanup(chooser.close)
            for _ in range(5):
                chooser(*state)
            backend.exact_ready = True
            chooser(*state)
        self.assertEqual(
            budgets,
            [0, 0, 0, 0, 0, ai.EXACT_GATE_NODE_BUDGET],
        )

    def test_ponder_forwards_numba_backend_and_no_time_limit(self) -> None:
        model = ai.ValueNetwork.load(
            Path(ai.__file__).with_name("ai_model.json")
        )
        state = pr.initial_position("a", "a")
        move = pr.generate_moves(*state)[0]
        sentinel = object()
        with mock.patch.object(
            ai, "_make_numba_backend", return_value=sentinel
        ):
            chooser = ai.make_chooser(
                model, search_depth=2, time_limit=0.5, ponder=True
            )
        self.addCleanup(chooser.close)
        self.assertIs(chooser.numba_backend, sentinel)
        calls: list[dict[str, object]] = []
        ponder_started = threading.Event()

        def fake_choose_move(
            model_arg: object,
            us: int,
            them: int,
            ep: int,
            **kwargs: object,
        ) -> pr.Move:
            calls.append(kwargs)
            stop_event = kwargs.get("stop_event")
            if stop_event is not None:
                ponder_started.set()
                self.assertTrue(stop_event.wait(2.0))
                raise ai._SearchAborted
            return move

        with mock.patch.object(
            ai, "choose_move", side_effect=fake_choose_move
        ):
            self.assertEqual(chooser(*state), move)
            self.assertTrue(ponder_started.wait(2.0))
            chooser.close()
        main_calls = [
            kwargs for kwargs in calls if kwargs.get("stop_event") is None
        ]
        ponder_calls = [
            kwargs for kwargs in calls if kwargs.get("stop_event") is not None
        ]
        self.assertEqual(len(main_calls), 1)
        self.assertEqual(len(ponder_calls), 1)
        self.assertIs(
            main_calls[0]["numba_backend"], chooser.numba_backend
        )
        self.assertIs(
            ponder_calls[0]["numba_backend"], chooser.numba_backend
        )
        self.assertIsNone(ponder_calls[0]["time_limit"])

    def test_make_chooser_reuses_tables_and_pondering_stops(self) -> None:
        model = ai.ValueNetwork.create(hidden_dim=2, seed=203)
        state = pr.initial_position("a", "a")
        move = pr.generate_moves(*state)[0]
        chooser = ai.make_chooser(
            model,
            search_depth=2,
            time_limit=0.5,
            ponder=True,
            ponder_max_depth=2,
            use_numba=False,
        )
        self.addCleanup(chooser.close)
        calls: list[dict[str, object]] = []
        ponder_started = threading.Event()

        def fake_choose_move(
            model_arg: object,
            us: int,
            them: int,
            ep: int,
            **kwargs: object,
        ) -> pr.Move:
            calls.append(kwargs)
            stop_event = kwargs.get("stop_event")
            if stop_event is not None:
                ponder_started.set()
                self.assertTrue(stop_event.wait(2.0))
                raise ai._SearchAborted
            return move

        with mock.patch.object(
            ai, "choose_move", side_effect=fake_choose_move
        ):
            self.assertEqual(chooser(*state), move)
            self.assertTrue(ponder_started.wait(2.0))
            tt = chooser.tt
            hints = chooser.hints
            memo = chooser.memo
            tt[(1, 2, 3, 1, 1.0, True)] = (0, 0.5, None)
            self.assertEqual(chooser(*state), move)
        main_calls = [
            kwargs
            for kwargs in calls
            if kwargs.get("stop_event") is None
        ]
        self.assertEqual(len(main_calls), 2)
        self.assertIs(main_calls[0]["tt"], tt)
        self.assertIs(main_calls[1]["tt"], tt)
        self.assertIs(main_calls[0]["hints"], hints)
        self.assertIs(main_calls[0]["memo"], memo)
        self.assertIn((1, 2, 3, 1, 1.0, True), chooser.tt)
        self.assertTrue(any(kwargs.get("stop_event") is not None for kwargs in calls))
        chooser.close()
        self.assertEqual(chooser._thread, None)

    def test_tt_key_separates_unstoppable_setting(self) -> None:
        model = ai.ValueNetwork(
            input_dim=ai.FEATURE_DIM,
            hidden_dim=1,
            hidden_weights=[[0.0] * ai.FEATURE_DIM],
            hidden_bias=[0.0],
            hidden2_weights=[[0.0]],
            hidden2_bias=[0.0],
            output_weights=[0.0],
            output_bias=0.0,
        )
        state = (1 << 8, 1 << 47, 0)
        tt: ai._TTTable = {}
        first = ai._search_value(
            model,
            *state,
            2,
            0.0,
            1.0,
            tt=tt,
            discount=1.0,
            use_unstoppable=False,
        )
        self.assertAlmostEqual(first, 0.5, delta=1e-12)
        self.assertTrue(
            any(key[-1] is False for key in tt)
        )
        reused = ai._search_value(
            model,
            *state,
            2,
            0.0,
            1.0,
            tt=tt,
            discount=1.0,
            use_unstoppable=True,
        )
        self.assertTrue(any(key[-1] is True for key in tt))
        fresh = ai._search_value(
            model,
            *state,
            2,
            0.0,
            1.0,
            discount=1.0,
            use_unstoppable=True,
        )
        self.assertEqual(reused, fresh)
        self.assertAlmostEqual(reused, 0.5, delta=1e-12)

    def test_unstoppable_floor_only_proves_immediate_promotion(self) -> None:
        model = ai.ValueNetwork.create(hidden_dim=2, seed=204)
        packed = model._pack_inference()
        immediate = (1 << 48, 1 << 55, 0)
        value = ai._search_core(
            model, packed, *immediate, 2, 0.0, 1.0, None, 1.0,
            None, True, None, use_unstoppable=True,
        )
        self.assertEqual(value, 1.0)
        # A longer unstoppable passer can draw if the opponent runs out of
        # legal moves before the promotion.
        blocked = (
            (1 << 35) | (1 << 43) | (1 << 47),
            1 << 55,
            0,
        )
        self.assertGreater(ai._unstoppable_win_plies(*blocked[:2]), 1)
        long_value = ai._search_core(
            model, packed, *blocked, 2, 0.0, 1.0, None, 1.0,
            None, True, None, use_unstoppable=True,
        )
        self.assertLess(long_value, math.nextafter(1.0, 0.0))

    def test_create_rejects_bad_dimensions(self) -> None:
        for kwargs in (
            {"input_dim": 0},
            {"hidden_dim": 0},
            {"input_dim": 1.5},
            {"hidden_dim": None},
            {"input_dim": 10**400},
            {"hidden_dim": 10**400},
            {"input_dim": 10**12},
            {"hidden_dim": 10**12},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    ai.ValueNetwork.create(**kwargs)  # type: ignore[arg-type]

    def test_predict_and_evaluate_bounds(self) -> None:
        model = ai.ValueNetwork.create(seed=1)
        us, them, ep = pr.initial_position("a", "a")
        evaluation = ai.evaluate_position(model, us, them, ep)
        self.assertGreater(evaluation, 0.0)
        self.assertLess(evaluation, 1.0)
        prediction = model.predict(ai.position_features(us, them, ep))
        self.assertAlmostEqual(prediction, evaluation, delta=1e-12)
        self.assertEqual(ai.evaluate_position(model, 0, them, 0), 0.5)
        self.assertEqual(ai.evaluate_position(model, us, 0, 0), 0.5)
        self.assertEqual(
            ai.evaluate_position(model, 1 << 48, 0, 0), 1.0
        )
        blocked = (1 << 8, 1 << 16, 0)
        self.assertEqual(ai.evaluate_position(model, *blocked), 0.5)
        with self.assertRaises(ValueError):
            model.predict((0.0, 1.0))

    def test_choose_move_is_legal_and_deterministic(self) -> None:
        model = ai.ValueNetwork.create(seed=2)
        us, them, ep = pr.initial_position("a", "a")
        moves = pr.generate_moves(us, them, ep)
        first = ai.choose_move(model, us, them, ep, search_depth=2)
        second = ai.choose_move(model, us, them, ep, search_depth=2)
        self.assertEqual(first, second)
        self.assertIn(first, moves)

        rng = random.Random(10)
        random_move = ai.choose_move(
            model, us, them, ep, rng=rng, epsilon=1.0
        )
        self.assertIn(random_move, moves)

        with self.assertRaises(ValueError):
            ai.choose_move(model, us, them, ep, epsilon=1.1)
        with self.assertRaises(ValueError):
            ai.choose_move(model, 1 << 8, 1 << 16, 0)

    def test_win_delay_penalty_prefers_faster_wins(self) -> None:
        self.assertAlmostEqual(ai._discounted_value(0.0, 0.98), 0.99)
        self.assertAlmostEqual(ai._discounted_value(0.5, 0.98), 0.5)
        self.assertAlmostEqual(ai._discounted_value(1.0, 0.98), 0.01)
        model = ai.ValueNetwork.create(hidden_dim=2, seed=64)
        state = ((1 << 41) | (1 << 11), 1 << 55, 0)
        b7 = pr.parse_move(*state, "b7", by_white=True)
        self.assertIsNotNone(b7)
        if b7 is None:
            self.fail("b7 should be legal")
        with mock.patch.object(ai, "_model_value", return_value=0.5):
            b7_score = ai._search_move_value(
                model, *state, b7, 3, discount=0.98
            )
            plain = ai._search_move_value(model, *state, b7, 3)
        self.assertAlmostEqual(b7_score, 0.01 + 0.98 * 0.99, places=9)
        self.assertLess(b7_score, plain)
        self.assertGreater(b7_score, 0.9)

    def test_gen_ordered_matches_generate_moves_and_order(self) -> None:
        rng = random.Random(134)
        for _ in range(40):
            state = pr.initial_position(
                rng.choice(pr.FILES), rng.choice(pr.FILES)
            )
            for _ in range(rng.randrange(0, 15)):
                moves = pr.generate_moves(*state)
                ordered = ai._gen_ordered(*state)
                self.assertEqual(len(ordered), len(moves))
                self.assertEqual(set(ordered), set(moves))
                if not moves:
                    break
                state = pr.make_child(*state, rng.choice(moves))
        state = ((1 << 48) | (1 << 9), (1 << 16) | (1 << 10), 0)
        ordered = ai._gen_ordered(*state)
        self.assertTrue(ordered[0][1] & pr.RANK_8)
        self.assertEqual(
            [pr.format_move(m, by_white=True) for m in ordered[:2]],
            ["a8", "bxa3"],
        )

    def test_tt_empty_window_and_rng_ties(self) -> None:
        model = ai.ValueNetwork.create(hidden_dim=2, seed=136)
        state = ((1 << 48) | (1 << 9), (1 << 16) | (1 << 10), 0)
        for discount in (1.0, 0.98, 0.9):
            tt: ai._TTTable = {}
            ai._search_value(
                model, *state, 2, 0.0, 0.0, None, discount, tt
            )
            full = ai._search_value(
                model, *state, 2, 0.0, 1.0, None, discount, tt
            )
            plain = ai._search_value(
                model, *state, 2, 0.0, 1.0, None, discount
            )
            self.assertAlmostEqual(full, plain, places=12)
        zero = ai.ValueNetwork.create(hidden_dim=1, seed=137)
        zero.hidden_weights = [[0.0] * ai.FEATURE_DIM]
        zero.hidden_bias = [0.0]
        zero.output_weights = [0.0]
        zero.output_bias = 0.0
        initial = pr.initial_position("a", "a")
        moves = {
            pr.format_move(
                ai.choose_move(
                    zero,
                    *initial,
                    rng=random.Random(seed),
                    search_depth=2,
                    win_delay_penalty=0.0,
                ),
                by_white=True,
            )
            for seed in range(12)
        }
        self.assertGreater(len(moves), 1)

    def test_search_tt_pvs_and_no_discount_agree(self) -> None:
        model = ai.ValueNetwork.create(hidden_dim=4, seed=135)
        states = [
            pr.initial_position("c", "f"),
            ((1 << 48) | (1 << 9), (1 << 16) | (1 << 10), 0),
        ]
        windows = ((0.0, 1.0), (0.0, 0.005), (0.99, 1.0))
        for state in states:
            for discount in (1.0, 0.98, 0.9):
                for depth in (2, 3):
                    for alpha, beta in windows:
                        plain = ai._search_value(
                            model,
                            *state,
                            depth,
                            alpha,
                            beta,
                            None,
                            discount,
                            None,
                            False,
                        )
                        pvs = ai._search_value(
                            model,
                            *state,
                            depth,
                            alpha,
                            beta,
                            {},
                            discount,
                            {},
                            True,
                            {},
                        )
                        self.assertAlmostEqual(plain, pvs, places=12)

    def test_race_min_and_passed_min_distinguish_clear_file(self) -> None:
        # White pawn on a2 has a clear a-file (distance 5 with double push),
        # Black pawn on b6 has a clear b-file (distance 5). Neither is passed
        # because each blocks the other's adjacent file ahead.
        features = ai.position_features(1 << 8, 1 << 41, 0)
        self.assertAlmostEqual(features[64], 5.0 / 7.0)  # own_race_min
        self.assertAlmostEqual(features[65], 5.0 / 7.0)  # opp_race_min
        self.assertAlmostEqual(features[66], 0.0)  # opp - own clear-file
        self.assertEqual(features[67], 0.0)  # own_wins_race uses passed race
        self.assertAlmostEqual(features[68], 8.0 / 7.0)  # own_passed_min
        self.assertAlmostEqual(features[69], 8.0 / 7.0)  # opp_passed_min
        self.assertAlmostEqual(features[70], 0.0)  # opp - own passed

    def test_choose_move_search_finds_forced_win(self) -> None:
        model = ai.ValueNetwork.create(hidden_dim=2, seed=61)
        # White has b6 and d2; Black has h7 and cannot stop b8 next move.
        state = ((1 << 41) | (1 << 11), 1 << 55, 0)
        b7 = pr.parse_move(*state, "b7", by_white=True)
        self.assertIsNotNone(b7)
        if b7 is None:
            self.fail("b7 should be legal")
        bad_child = pr.make_child(*state, b7)

        def fake_value(
            model_arg: ai.ValueNetwork, us: int, them: int, ep: int
        ) -> float:
            self.assertIs(model_arg, model)
            return 0.99 if (us, them, ep) == bad_child else 0.5

        with mock.patch.object(ai, "_model_value", side_effect=fake_value):
            one_ply = ai.choose_move(model, *state, search_depth=1)
            deep = ai.choose_move(model, *state, search_depth=3)
            deeper = ai.choose_move(model, *state, search_depth=4)
        self.assertNotEqual(
            pr.format_move(one_ply, by_white=True), "b7"
        )
        self.assertEqual(pr.format_move(deep, by_white=True), "b7")
        self.assertEqual(pr.format_move(deeper, by_white=True), "b7")
        with self.assertRaises(ValueError):
            ai.choose_move(model, *state, search_depth=0)

    def test_search_proven_win_beats_saturated_leaf(self) -> None:
        model = ai.ValueNetwork.create(hidden_dim=2, seed=63)
        state = ((1 << 41) | (1 << 11), 1 << 55, 0)
        with mock.patch.object(ai, "_model_value", return_value=0.0):
            for seed in range(10):
                move = ai.choose_move(
                    model,
                    *state,
                    rng=random.Random(seed),
                    search_depth=3,
                )
                self.assertEqual(
                    pr.format_move(move, by_white=True), "b7"
                )

    def test_search_matches_unpruned_negamax(self) -> None:
        def leaf_value(
            model: ai.ValueNetwork, us: int, them: int, ep: int
        ) -> float:
            value = ai._model_value(model, us, them, ep)
            return min(max(value, 1e-12), math.nextafter(1.0, 0.0))

        def oracle(
            model: ai.ValueNetwork,
            us: int,
            them: int,
            ep: int,
            depth: int,
        ) -> float:
            if us == 0:
                return 0.5
            moves = pr.generate_moves(us, them, ep)
            if not moves:
                return 0.5
            if any(move[1] & pr.RANK_8 for move in moves):
                return 1.0
            if them == 0:
                return 0.5
            if depth <= 0:
                return leaf_value(model, us, them, ep)
            best = 0.0
            for move in moves:
                if move[1] & pr.RANK_8:
                    value = 1.0
                else:
                    child = pr.make_child(us, them, ep, move)
                    if not pr.has_legal_move(*child):
                        value = 0.5
                    else:
                        value = 1.0 - oracle(
                            model, *child, depth - 1
                        )
                if value > best:
                    best = value
            return best

        def oracle_moves(
            model: ai.ValueNetwork,
            state: tuple[int, int, int],
            depth: int,
        ) -> tuple[float, list[pr.Move]]:
            us, them, ep = state
            best = -1.0
            best_moves: list[pr.Move] = []
            for move in pr.generate_moves(us, them, ep):
                if move[1] & pr.RANK_8:
                    value = 1.0
                else:
                    child = pr.make_child(us, them, ep, move)
                    if not pr.has_legal_move(*child):
                        value = 0.5
                    else:
                        value = 1.0 - oracle(
                            model, *child, depth - 1
                        )
                        value = min(value, math.nextafter(1.0, 0.0))
                if value > best:
                    best = value
                    best_moves = [move]
                elif value == best:
                    best_moves.append(move)
            return best, best_moves

        rng = random.Random(130)
        model = ai.ValueNetwork.create(hidden_dim=4, seed=131)
        positions: list[tuple[int, int, int]] = []
        while len(positions) < 5:
            state = pr.initial_position(
                rng.choice(pr.FILES), rng.choice(pr.FILES)
            )
            for _ in range(rng.randrange(0, 12)):
                moves = pr.generate_moves(*state)
                if not moves:
                    break
                state = pr.make_child(*state, rng.choice(moves))
            if pr.generate_moves(*state):
                positions.append(state)

        for state in positions:
            for depth in (1, 2, 3):
                self.assertAlmostEqual(
                    ai._search_value(
                        model,
                        *state,
                        depth,
                        0.0,
                        1.0,
                        use_unstoppable=False,
                    ),
                    oracle(model, *state, depth),
                    delta=1e-12,
                )
            with mock.patch.object(
                ai, "_unstoppable_win_plies", return_value=0
            ):
                for depth in (2, 3):
                    best, best_moves = oracle_moves(model, state, depth)
                    deterministic = ai.choose_move(
                        model,
                        *state,
                        search_depth=depth,
                        win_delay_penalty=0.0,
                    )
                    self.assertIn(deterministic, best_moves)
                    for seed in range(4):
                        tied = ai.choose_move(
                            model,
                            *state,
                            rng=random.Random(seed),
                            search_depth=depth,
                            win_delay_penalty=0.0,
                        )
                        self.assertIn(tied, best_moves)
                    self.assertAlmostEqual(
                        ai._search_move_value(
                            model, *state, deterministic, depth
                        ),
                        best,
                        delta=1e-12,
                    )

    def test_search_uses_leaf_transposition_cache(self) -> None:
        model = ai.ValueNetwork.create(hidden_dim=3, seed=133)
        state = pr.initial_position("b", "f")
        memo: dict[tuple[int, int, int], float] = {}
        with mock.patch.object(
            ai, "_model_value", wraps=ai._model_value
        ) as evaluate:
            first = ai._search_value(
                model, *state, 0, 0.0, 1.0, memo
            )
            second = ai._search_value(
                model, *state, 0, 0.0, 1.0, memo
            )
        self.assertEqual(first, second)
        self.assertEqual(evaluate.call_count, 1)
        self.assertEqual(len(memo), 1)
        self.assertEqual(memo[state], first)

    def test_search_depth_validation_and_forwarding(self) -> None:
        self.assertIsNone(ai.DEFAULT_SEARCH_DEPTH)
        model = ai.ValueNetwork.create(hidden_dim=4, seed=132)
        state = pr.initial_position("a", "a")
        move = pr.generate_moves(*state)[0]
        bad_depths: list[object] = [
            0,
            -1,
            0.5,
            1.5,
            float("inf"),
            True,
            False,
            "4",
        ]
        for depth in bad_depths:
            with self.subTest(search_depth=depth):
                with self.assertRaises(ValueError):
                    ai.choose_move(
                        model,
                        *state,
                        search_depth=depth,  # type: ignore[arg-type]
                    )
        for factory in (ai.make_chooser, ai.make_gap_chooser):
            with self.assertRaises(ValueError):
                factory(model, search_depth=0)
        with mock.patch.object(ai, "choose_move", return_value=move) as choose:
            chooser = ai.make_chooser(model, ponder=False, use_numba=False)
            self.assertEqual(chooser(*state), move)
        choose.assert_called_once()
        args, kwargs = choose.call_args
        self.assertEqual(args, (model, *state))
        self.assertIsNone(kwargs["rng"])
        self.assertEqual(kwargs["epsilon"], 0.0)
        self.assertEqual(kwargs["search_depth"], ai.DEFAULT_SEARCH_DEPTH)
        self.assertEqual(
            kwargs["win_delay_penalty"], ai.DEFAULT_WIN_DELAY_PENALTY
        )
        self.assertTrue(kwargs["exact_endgame"])
        self.assertIs(kwargs["tt"], chooser.tt)
        self.assertIs(kwargs["hints"], chooser.hints)
        self.assertIs(kwargs["memo"], chooser.memo)
        self.assertIsNone(kwargs["numba_backend"])
        self.assertGreater(kwargs["time_limit"], 0.0)
        self.assertLessEqual(
            kwargs["time_limit"], ai.DEFAULT_MOVE_TIME_LIMIT
        )
        with mock.patch.object(ai, "choose_move", return_value=move) as choose_d1:
            chooser_d1 = ai.make_chooser(
                model, search_depth=1, ponder=False, use_numba=False
            )
            self.assertEqual(chooser_d1(*state), move)
        choose_d1.assert_called_once()
        _, kwargs_d1 = choose_d1.call_args
        self.assertEqual(kwargs_d1["search_depth"], 1)
        self.assertFalse(kwargs_d1["exact_endgame"])
        self.assertIs(kwargs_d1["tt"], chooser_d1.tt)
        self.assertIsNone(kwargs_d1["numba_backend"])

    def test_score_move_uses_opponent_perspective(self) -> None:
        model = ai.ValueNetwork.create(seed=16)
        state = pr.initial_position("a", "a")
        move = pr.parse_move(*state, "e4", by_white=True)
        self.assertIsNotNone(move)
        if move is None:
            self.fail("e4 should be legal")
        child = pr.make_child(*state, move)
        score = ai.score_move(model, *state, move)
        expected = 1.0 - ai.evaluate_position(model, *child)
        self.assertAlmostEqual(score, expected, delta=1e-12)

    def test_score_move_rejects_illegal_moves(self) -> None:
        model = ai.ValueNetwork.create(seed=18)
        state = pr.initial_position("a", "a")
        illegal_rank8 = (1 << 0, 1 << 56, 0)
        with self.assertRaises(ValueError):
            ai.score_move(model, *state, illegal_rank8)
        # a2-a3 is legal, so use an occupied destination instead.
        with self.assertRaises(ValueError):
            ai.score_move(model, *state, (1 << 8, 1 << 9, pr.QUIET))

    def test_saturated_model_still_prefers_immediate_win(self) -> None:
        model = ai.ValueNetwork.create(hidden_dim=2, seed=1)
        model.hidden_weights = [[0.0] * ai.FEATURE_DIM for _ in range(2)]
        model.hidden_bias = [0.0, 0.0]
        model.output_weights = [0.0, 0.0]
        model.output_bias = -100.0
        state = ((1 << 48) | (1 << 9), 1 << 19, 0)
        scored = {
            pr.format_move(move, by_white=True): score
            for move, score in ai.score_moves(model, *state)
        }
        self.assertEqual(scored["a8"], 1.0)
        self.assertLess(scored["b3"], 1.0)
        self.assertLess(scored["b4"], 1.0)
        move = ai.choose_move(model, *state)
        self.assertEqual(pr.format_move(move, by_white=True), "a8")

    def test_choose_move_takes_terminal_win_and_draw(self) -> None:
        model = ai.ValueNetwork.create(seed=3)
        # Promotion a8 is available alongside non-terminal b-pawn moves.
        us, them = (1 << 48) | (1 << 9), 1 << 19
        state = (us, them, 0)
        move = ai.choose_move(model, *state)
        self.assertEqual(pr.format_move(move, by_white=True), "a8")
        self.assertTrue(move[1] & pr.RANK_8)

        # A move leaving the opponent without legal moves is a draw.
        state = ((1 << 8) | (1 << 10), 1 << 16, 0)
        move = pr.generate_moves(*state)[0]
        child = pr.make_child(*state, move)
        self.assertFalse(pr.has_legal_move(*child))
        self.assertEqual(ai.score_move(model, *state, move), 0.5)
        for depth in (1, 2, 6):
            self.assertEqual(
                ai._search_move_value(model, *state, move, depth), 0.5
            )

        # Here every white move (c3 or c4) leaves Black with no legal move.
        scored = dict(ai.score_moves(model, *state))
        self.assertTrue(scored)
        self.assertTrue(all(score == 0.5 for score in scored.values()))
        self.assertIn(ai.choose_move(model, *state), scored)

        # Capturing the last enemy pawn also leaves the opponent stuck: draw.
        state = (1 << 8, 1 << 17, 0)
        moves = pr.generate_moves(*state)
        capture = pr.parse_move(*state, "axb3", by_white=True)
        self.assertIsNotNone(capture)
        if capture is not None:
            self.assertIn(capture, moves)
            self.assertEqual(ai.score_move(model, *state, capture), 0.5)
        scored = dict(ai.score_moves(model, *state))
        self.assertTrue(scored)
        self.assertTrue(
            all(
                score == 0.5
                for move, score in scored.items()
                if not pr.has_legal_move(
                    *pr.make_child(*state, move)
                )
            )
        )
        self.assertIn(ai.choose_move(model, *state), scored)

    def test_save_rejects_non_finite_weights(self) -> None:
        model = ai.ValueNetwork.create(hidden_dim=2, seed=19)
        model.output_bias = float("nan")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.json"
            with self.assertRaises(ValueError):
                model.save(path)
            self.assertFalse(path.exists())

    def test_model_save_load_roundtrip_and_size(self) -> None:
        model = ai.ValueNetwork.create(hidden_dim=8, seed=4)
        us, them, ep = pr.initial_position("d", "e")
        features = ai.position_features(us, them, ep)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            model.save(path)
            self.assertLess(path.stat().st_size, 1_000_000)
            loaded = ai.ValueNetwork.load(path)
        self.assertEqual(loaded.input_dim, model.input_dim)
        self.assertEqual(loaded.hidden_dim, model.hidden_dim)
        self.assertAlmostEqual(
            loaded.predict(features),
            model.predict(features),
            delta=1e-12,
        )
        exported = model.to_dict()
        exported["output_bias"] = 999.0
        self.assertNotEqual(model.output_bias, 999.0)

    def test_load_rejects_malformed_models(self) -> None:
        for bad_data in ([], None, "model"):
            with self.subTest(bad_data=bad_data):
                with self.assertRaises(ValueError):
                    ai.ValueNetwork.from_dict(bad_data)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            path.write_text("[]", encoding="utf-8")
            with self.assertRaises(ValueError):
                ai.ValueNetwork.load(path)
            path.write_text("{}", encoding="utf-8")
            with self.assertRaises(ValueError):
                ai.ValueNetwork.load(path)
            path.write_text("{not json", encoding="utf-8")
            with self.assertRaises(ValueError):
                ai.ValueNetwork.load(path)
            data = ai.ValueNetwork.create(hidden_dim=2, seed=5).to_dict()
            data["hidden_weights"] = [[1.0]]
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(ValueError):
                ai.ValueNetwork.load(path)

            for change in (
                {"version": 99},
                {"version": 1},
                {"version": 1.0},
                {"version": True},
                {"version": "1"},
                {"input_dim": 0, "hidden_dim": 1, "hidden_weights": [[]],
                 "hidden_bias": [0.0], "output_weights": [0.0],
                 "output_bias": 0.0},
                {"output_bias": float("nan")},
                {"output_bias": 10**400},
                {"output_bias": True},
                {"output_bias": "0.5"},
                {"input_dim": 44},
            ):
                bad = ai.ValueNetwork.create(
                    hidden_dim=2, seed=5
                ).to_dict()
                bad.update(change)
                with self.subTest(change=change):
                    path.write_text(json.dumps(bad), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        ai.ValueNetwork.load(path)

            wrong_features = ai.ValueNetwork.create(
                input_dim=44, hidden_dim=2, seed=5
            )
            path.write_text(
                json.dumps(wrong_features.to_dict()), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "features"):
                ai.ValueNetwork.load(path)

    def test_unstoppable_passer_solver_is_sound(self) -> None:
        self.assertEqual(ai._unstoppable_win_plies(1 << 8, 1 << 47), 9)
        self.assertEqual(ai._unstoppable_win_plies(1 << 16, 1 << 39), 0)
        self.assertEqual(ai._unstoppable_win_plies(1 << 32, 1 << 34), 5)
        self.assertEqual(ai._unstoppable_win_plies(1 << 32, 1 << 40), 0)
        self.assertEqual(ai._unstoppable_win_plies(1 << 48, 0), 1)

        def exact(
            us: int, them: int, ep: int, memo: dict[tuple[int, int, int], int]
        ) -> int:
            if us == 0:
                return 0
            ep = ai._canonical_ep(us, them, ep)
            if not pr.has_legal_move(us, them, ep):
                return 0
            if ai._has_immediate_win(us, them):
                return 1
            key = (us, them, ep)
            cached = memo.get(key)
            if cached is not None:
                return cached
            moves = ai._gen_ordered(us, them, ep)
            if not moves:
                memo[key] = 0
                return 0
            has_draw = False
            for move in moves:
                child = pr.make_child(us, them, ep, move)
                child_res = exact(*child, memo)
                if child_res == -1:
                    memo[key] = 1
                    return 1
                if child_res == 0:
                    has_draw = True
            result = 0 if has_draw else -1
            memo[key] = result
            return result

        rng = random.Random(2026)
        fired = 0
        for _ in range(100):
            us = them = 0
            pool = list(range(8, 56))
            rng.shuffle(pool)
            for square in pool[: rng.randint(1, 3)]:
                us |= 1 << square
            for square in pool[3 : 3 + rng.randint(1, 3)]:
                them |= 1 << square
            plies = ai._unstoppable_win_plies(us, them)
            if plies:
                fired += 1
                if plies == 1:
                    self.assertEqual(exact(us, them, 0, {}), 1)
        self.assertGreater(fired, 0)
        # An unstoppable passer three plies from promotion does not win if
        # the opponent is already immobile: the game is drawn first.
        us = (1 << 35) | (1 << 43) | (1 << 47)
        them = 1 << 55
        self.assertEqual(ai._unstoppable_win_plies(us, them), 3)
        self.assertEqual(exact(us, them, 0, {}), 0)

    def test_unstoppable_search_agrees_between_pvs_and_plain(self) -> None:
        model = ai.ValueNetwork.create(hidden_dim=4, seed=9)
        packed = model._pack_inference()
        rng = random.Random(7)
        states: list[tuple[int, int, int]] = []
        for _ in range(6):
            us = them = 0
            pool = list(range(8, 56))
            rng.shuffle(pool)
            for square in pool[: rng.randint(1, 3)]:
                us |= 1 << square
            for square in pool[3 : 3 + rng.randint(1, 3)]:
                them |= 1 << square
            states.append((us, them, 0))
        for state in states:
            for discount in (1.0, 0.98):
                for depth in (2, 3):
                    plain = ai._search_core(
                        model,
                        packed,
                        *state,
                        depth,
                        0.0,
                        1.0,
                        {},
                        discount,
                        {},
                        False,
                        {},
                        use_unstoppable=True,
                    )
                    pvs = ai._search_core(
                        model,
                        packed,
                        *state,
                        depth,
                        0.0,
                        1.0,
                        {},
                        discount,
                        {},
                        True,
                        {},
                        use_unstoppable=True,
                    )
                    self.assertAlmostEqual(plain, pvs, places=12)

    def test_choose_gaps_fast_matches_canonical_mirror_average(self) -> None:
        model = ai.ValueNetwork.create(hidden_dim=4, seed=19)
        scored = []
        for white_gap, black_gap in ai._CANONICAL_GAP_PAIRS:
            mirror_white = pr.FILES[7 - pr.FILES.index(white_gap)]
            mirror_black = pr.FILES[7 - pr.FILES.index(black_gap)]
            w1 = ai.evaluate_position(
                model, *pr.initial_position(white_gap, black_gap)
            )
            w2 = ai.evaluate_position(
                model, *pr.initial_position(mirror_white, mirror_black)
            )
            scored.append(((white_gap, black_gap), 1.0 - 0.5 * (w1 + w2)))
        best_score = max(score for _, score in scored)
        expected = next(
            pair for pair, score in scored if score == best_score
        )
        self.assertEqual(
            ai._choose_gaps_fast(model, search_depth=1), expected
        )

        all_pairs = {
            (white_gap, black_gap)
            for white_gap in pr.FILES
            for black_gap in pr.FILES
        }
        for seed in range(10):
            pair = ai._choose_gaps_fast(
                model,
                rng=random.Random(seed),
                epsilon=1.0,
                search_depth=1,
            )
            self.assertIn(pair, all_pairs)
        with self.assertRaises(ValueError):
            ai._choose_gaps_fast(model, epsilon=1.1)
        with self.assertRaises(ValueError):
            ai._choose_gaps_fast(model, search_depth=0)
        with self.assertRaises(ValueError):
            ai._choose_gaps_fast(model, win_delay_penalty=1.0)

    def test_packed_paths_respect_model_predict_seam(self) -> None:
        model = ai.ValueNetwork.create(hidden_dim=2, seed=22)
        state = pr.initial_position("a", "a")
        with mock.patch.object(ai, "_model_value", return_value=0.0):
            self.assertEqual(ai.choose_gaps(model), ("a", "a"))
            self.assertEqual(
                ai.make_gap_chooser(model, search_depth=1)(), "aa"
            )
            self.assertEqual(ai.make_gap_chooser(model)(), "aa")
        with mock.patch.object(
            model, "predict", return_value=0.0
        ) as predict:
            move = ai.choose_move(model, *state, search_depth=1)
            self.assertIn(move, pr.generate_moves(*state))
            self.assertGreater(predict.call_count, 0)
            self.assertEqual(
                ai.make_gap_chooser(model, search_depth=1)(), "aa"
            )
            self.assertGreater(predict.call_count, 0)

    def test_packed_paths_respect_forward_and_instance_overrides(self) -> None:
        class ForwardOverride(ai.ValueNetwork):
            def predict(self, features: object) -> float:
                return 1.0

        base = ai.ValueNetwork.create(hidden_dim=2, seed=24)
        model = ForwardOverride.from_dict(base.to_dict())
        self.assertFalse(ai.packed_inference_ok(model))
        state = pr.initial_position("a", "a")
        self.assertEqual(
            ai.choose_move(model, *state, search_depth=1),
            pr.generate_moves(*state)[0],
        )
        self.assertEqual(
            ai.make_gap_chooser(model, search_depth=1)(), "aa"
        )

        instance_model = ai.ValueNetwork.create(hidden_dim=2, seed=25)
        instance_model._pack_inference = (  # type: ignore[method-assign]
            lambda: ((), 0.0)
        )
        self.assertFalse(ai.packed_inference_ok(instance_model))
        with mock.patch.object(
            instance_model, "_predict_packed", side_effect=AssertionError
        ):
            self.assertIn(
                ai.choose_move(instance_model, *state, search_depth=1),
                pr.generate_moves(*state),
            )

        instance_forward = ai.ValueNetwork.create(hidden_dim=2, seed=26)
        instance_forward.forward = (  # type: ignore[method-assign]
            lambda features: (
                [0.0] * instance_forward.hidden_dim,
                -50.0,
            )
        )
        self.assertFalse(ai.packed_inference_ok(instance_forward))

        class ForwardSubclass(ai.ValueNetwork):
            def forward(
                self, features: object
            ) -> tuple[list[float], float]:
                return [0.0] * self.hidden_dim, -50.0

        forward_subclass = ForwardSubclass.from_dict(base.to_dict())
        self.assertFalse(ai.packed_inference_ok(forward_subclass))
        with mock.patch.object(
            ai.ValueNetwork,
            "forward",
            lambda self, features: ([0.0] * self.hidden_dim, -50.0),
        ):
            self.assertFalse(ai.packed_inference_ok(model))
        with mock.patch.object(
            ai, "sigmoid", lambda logit: 0.75
        ):
            self.assertFalse(ai.packed_inference_ok(model))
        with mock.patch.object(
            ai, "evaluate_position", return_value=0.5
        ):
            self.assertFalse(ai.packed_inference_ok(model))
            self.assertEqual(
                ai.make_gap_chooser(model, search_depth=1)(), "aa"
            )

    def test_narrow_windows_and_terminal_values_stay_sound(self) -> None:
        model = ai.ValueNetwork.create(hidden_dim=4, seed=135)
        state = pr.initial_position("c", "f")
        for discount in (1.0, 0.98, 0.9):
            for alpha, beta in ((0.0, 0.005), (0.99, 1.0), (0.0, 1.0)):
                with self.subTest(
                    discount=discount, alpha=alpha, beta=beta
                ):
                    tt: ai._TTTable = {}
                    ai._search_value(
                        model, *state, 2, alpha, beta, None, discount, tt
                    )
                    full = ai._search_value(
                        model, *state, 2, 0.0, 1.0, None, discount, tt
                    )
                    plain = ai._search_value(
                        model,
                        *state,
                        2,
                        0.0,
                        1.0,
                        None,
                        discount,
                        None,
                        False,
                    )
                    self.assertAlmostEqual(full, plain, places=12)

        shipped = ai.ValueNetwork.load(
            Path(ai.__file__).with_name("ai_model.json")
        )
        # them == 0 is a draw unless promotion is immediate.
        draw = (1 << 8, 0, 0)
        with mock.patch.object(ai, "_model_value", return_value=0.0):
            self.assertEqual(
                ai._search_value(
                    shipped, *draw, 2, 0.0, 1.0, discount=0.98
                ),
                0.5,
            )
        promote = (1 << 48, 0, 0)
        self.assertEqual(ai._unstoppable_win_plies(*promote[:2]), 1)
        value = ai._search_value(
            shipped, *promote, 2, 0.0, 1.0, discount=0.98
        )
        self.assertEqual(value, 1.0)

    def test_choose_gaps_fast_depth_two_matches_oracle(self) -> None:
        model = ai.ValueNetwork.create(hidden_dim=4, seed=23)
        depth = 2
        penalty = 0.05
        discount = 1.0 - penalty
        scored = []
        for white_gap, black_gap in ai._CANONICAL_GAP_PAIRS:
            mirror_white = pr.FILES[7 - pr.FILES.index(white_gap)]
            mirror_black = pr.FILES[7 - pr.FILES.index(black_gap)]
            w1 = ai._search_value(
                model,
                *pr.initial_position(white_gap, black_gap),
                depth,
                0.0,
                1.0,
                discount=discount,
            )
            w2 = ai._search_value(
                model,
                *pr.initial_position(mirror_white, mirror_black),
                depth,
                0.0,
                1.0,
                discount=discount,
            )
            scored.append(((white_gap, black_gap), 1.0 - 0.5 * (w1 + w2)))
        best_score = max(score for _, score in scored)
        expected = next(
            pair for pair, score in scored if score == best_score
        )
        self.assertEqual(
            ai._choose_gaps_fast(
                model, search_depth=depth, win_delay_penalty=penalty
            ),
            expected,
        )

    def test_make_gap_chooser_fast_path_forwards_penalty(self) -> None:
        model = ai.ValueNetwork.create(hidden_dim=2, seed=20)
        rng = random.Random(21)
        with mock.patch.object(
            ai, "_choose_gaps_fast", return_value=("c", "h")
        ) as fast:
            chooser = ai.make_gap_chooser(
                model,
                rng=rng,
                epsilon=0.1,
                search_depth=3,
                win_delay_penalty=0.05,
            )
            self.assertEqual(chooser(), "ch")
        fast.assert_called_once_with(
            model,
            rng=rng,
            epsilon=0.1,
            search_depth=3,
            win_delay_penalty=0.05,
        )
        with self.assertRaises(ValueError):
            ai.make_gap_chooser(model, win_delay_penalty=-0.1)


class StartingPositionTest(unittest.TestCase):
    def test_score_gap_pairs_cover_all_combinations(self) -> None:
        model = ai.ValueNetwork.create(seed=21)
        scored = ai.score_gap_pairs(model)
        all_pairs = {
            (white_gap, black_gap)
            for white_gap in pr.FILES
            for black_gap in pr.FILES
        }
        self.assertEqual(len(scored), 64)
        self.assertEqual({pair for pair, _ in scored}, all_pairs)
        for (white_gap, black_gap), score in scored:
            state = pr.initial_position(white_gap, black_gap)
            white_value = ai.evaluate_position(model, *state)
            self.assertAlmostEqual(score, 1.0 - white_value, delta=1e-12)
            self.assertGreaterEqual(score, 0.0)
            self.assertLessEqual(score, 1.0)
        for white_gap, black_gap in (
            ("a", "z"),
            ("a", 3),
            ("a", None),
            (3, "a"),
        ):
            with self.subTest(white_gap=white_gap, black_gap=black_gap):
                with self.assertRaises(ValueError):
                    ai.score_gap_pair(model, white_gap, black_gap)

        fixed_white = ai.score_gap_pairs(model, white_gap="C")
        self.assertEqual(len(fixed_white), 8)
        self.assertEqual(
            {pair for pair, _ in fixed_white},
            {("c", black_gap) for black_gap in pr.FILES},
        )
        fixed_both = ai.score_gap_pairs(
            model, white_gap="C", black_gap="F"
        )
        self.assertEqual(len(fixed_both), 1)
        self.assertEqual(fixed_both[0][0], ("c", "f"))
        bad_gap_kwargs: tuple[dict[str, object], ...] = (
            {"white_gap": "z"},
            {"black_gap": "i"},
            {"white_gap": 3},
        )
        for kwargs in bad_gap_kwargs:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    ai.score_gap_pairs(model, **kwargs)
                with self.assertRaises(ValueError):
                    ai.choose_gaps(model, **kwargs)

    def test_choose_gaps_evaluates_all_and_picks_best_for_black(self) -> None:
        model = ai.ValueNetwork.create(seed=22)
        target_states = {
            pr.initial_position("b", "g"),
            pr.initial_position("c", "h"),
        }
        calls: list[tuple[int, int, int]] = []

        def fake_evaluate(
            model_arg: ai.ValueNetwork, us: int, them: int, ep: int
        ) -> float:
            self.assertIs(model_arg, model)
            calls.append((us, them, ep))
            return 0.05 if (us, them, ep) in target_states else 0.8

        with mock.patch.object(
            ai, "evaluate_position", side_effect=fake_evaluate
        ) as evaluate:
            self.assertEqual(ai.choose_gaps(model), ("b", "g"))
            self.assertEqual(evaluate.call_count, 64)
        self.assertEqual(len(calls), 64)
        self.assertEqual(len(set(calls)), 64)

        calls.clear()
        with mock.patch.object(
            ai, "evaluate_position", side_effect=fake_evaluate
        ) as evaluate:
            self.assertEqual(
                ai.choose_gaps(model, white_gap="C"), ("c", "h")
            )
            self.assertEqual(evaluate.call_count, 8)
        self.assertEqual(len(calls), 8)
        self.assertEqual(len(set(calls)), 8)

    def test_choose_gaps_with_search_depth(self) -> None:
        model = ai.ValueNetwork.create(seed=24)
        target = pr.initial_position("c", "h")
        calls: list[tuple[int, int, int]] = []

        def fake_search(
            model_arg: ai.ValueNetwork,
            us: int,
            them: int,
            ep: int,
            depth: int,
            alpha: float,
            beta: float,
            memo: object = None,
        ) -> float:
            self.assertIs(model_arg, model)
            self.assertEqual(depth, 3)
            self.assertEqual((alpha, beta), (0.0, 1.0))
            calls.append((us, them, ep))
            return 0.1 if (us, them, ep) == target else 0.8

        with mock.patch.object(
            ai, "_search_value", side_effect=fake_search
        ) as search:
            self.assertEqual(
                ai.choose_gaps(model, search_depth=3), ("c", "h")
            )
            self.assertEqual(search.call_count, 64)
        self.assertEqual(len(calls), 64)
        self.assertEqual(len(set(calls)), 64)
        self.assertEqual(
            ai.score_gap_pair(model, "c", "h", search_depth=1),
            1.0 - ai.evaluate_position(model, *target),
        )

    def test_choose_gaps_exploration_ties_and_validation(self) -> None:
        model = ai.ValueNetwork.create(seed=23)
        all_pairs = {
            (white_gap, black_gap)
            for white_gap in pr.FILES
            for black_gap in pr.FILES
        }
        with mock.patch.object(
            ai, "evaluate_position", side_effect=AssertionError("evaluated")
        ):
            first = ai.choose_gaps(
                model, rng=random.Random(24), epsilon=1.0
            )
            second = ai.choose_gaps(
                model, rng=random.Random(24), epsilon=1.0
            )
            samples = {
                ai.choose_gaps(
                    model, rng=random.Random(seed), epsilon=1.0
                )
                for seed in range(40, 60)
            }
        self.assertEqual(first, second)
        self.assertIn(first, all_pairs)
        self.assertGreater(len(samples), 1)
        self.assertTrue(samples.issubset(all_pairs))

        with mock.patch.object(ai, "evaluate_position", return_value=0.5):
            tied = ai.choose_gaps(model, rng=random.Random(25))
            self.assertIn(tied, all_pairs)
            self.assertEqual(ai.choose_gaps(model), ("a", "a"))

        with self.assertRaises(ValueError):
            ai.choose_gaps(model, epsilon=-0.01)
        with self.assertRaises(ValueError):
            ai.choose_gaps(model, epsilon=1.01)
        with self.assertRaises(ValueError):
            ai.choose_gaps(model, search_depth=0)
        with self.assertRaises(ValueError):
            ai.choose_gaps(model, search_depth=1.5)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ai.score_gap_pair(model, "a", "a", search_depth=True)

    def test_make_gap_chooser_works_with_pawnrace(self) -> None:
        model = ai.ValueNetwork.create(seed=28)
        rng = random.Random(29)
        with mock.patch.object(
            ai, "_choose_gaps_fast", return_value=("c", "h")
        ) as fast:
            gap_chooser = ai.make_gap_chooser(
                model, rng=rng, epsilon=0.2
            )
            out = io.StringIO()
            pr.play_game(
                "B",
                io.StringIO("ch\n"),
                out,
                chooser=ai.make_chooser(model, ponder=False),
                gap_chooser=gap_chooser,
            )
        fast.assert_called_once_with(
            model,
            rng=rng,
            epsilon=0.2,
            search_depth=ai.DEFAULT_GAP_SEARCH_DEPTH,
            win_delay_penalty=ai.DEFAULT_WIN_DELAY_PENALTY,
        )
        self.assertEqual(out.getvalue(), "CH\n")
        with mock.patch.object(
            ai, "_choose_gaps_fast", return_value=("a", "a")
        ) as fast:
            chooser = ai.make_gap_chooser(model, search_depth=3)
            self.assertEqual(chooser(), "aa")
        fast.assert_called_once_with(
            model,
            rng=None,
            epsilon=0.0,
            search_depth=3,
            win_delay_penalty=ai.DEFAULT_WIN_DELAY_PENALTY,
        )

    def test_cli_play_forwards_use_numba_flag(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            ai.ValueNetwork.create(hidden_dim=2, seed=31).save(path)
            for extra, expected in (([], True), (["--no-numba"], False)):
                with self.subTest(extra=extra):
                    chooser = mock.MagicMock()
                    with (
                        mock.patch.object(pr, "play_game"),
                        mock.patch.object(
                            ai, "make_chooser", return_value=chooser
                        ) as make,
                    ):
                        code = ai.main(
                            [
                                "play",
                                "W",
                                "--model",
                                str(path),
                                *extra,
                            ]
                        )
                    self.assertEqual(code, 0)
                    self.assertIs(make.call_args.kwargs["use_numba"], expected)

    def test_cli_play_passes_gap_chooser(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            ai.ValueNetwork.create(hidden_dim=2, seed=30).save(path)
            for colour in ("W", "B"):
                with self.subTest(colour=colour):
                    with (
                        mock.patch.object(pr, "play_game") as play,
                        mock.patch.object(
                            ai, "_choose_gaps_fast", return_value=("c", "h")
                        ),
                    ):
                        code = ai.main(
                            [
                                "play",
                                colour,
                                "--model",
                                str(path),
                                "--no-numba",
                            ]
                        )
                        self.assertEqual(code, 0)
                        play.assert_called_once()
                        args, kwargs = play.call_args
                        self.assertEqual(args[0], colour)
                        self.assertTrue(callable(kwargs["chooser"]))
                        self.assertEqual(kwargs["gap_chooser"](), "ch")


class GameplayIntegrationTest(unittest.TestCase):
    def test_pack_inference_matches_predict(self) -> None:
        model = ai.ValueNetwork.create(hidden_dim=8, seed=101)
        packed = model._pack_inference()
        for wg, bg in (("a", "a"), ("d", "e"), ("g", "b")):
            state = pr.initial_position(wg, bg)
            feats = ai.position_features(*state)
            self.assertAlmostEqual(
                model._predict_packed(feats, packed),
                model.predict(feats),
                places=14,
            )

    def test_exact_endgame_prefers_fastest_win_and_slowest_loss(self) -> None:
        model = ai.ValueNetwork.create(hidden_dim=2, seed=102)
        # White: a6 (win in 2 quiet moves via a7->a8) and h2 (slow);
        # Black: c7 (needs 5 moves to reach rank 1).
        us = (1 << (5 * 8 + 0)) | (1 << (1 * 8 + 7))
        them = 1 << (6 * 8 + 2)
        memo: dict[tuple[int, int, int], int] = {}
        plies = ai._exact_endgame_plies(us, them, 0, memo)
        self.assertEqual(plies, 3)  # a6->a7, opp, a7->a8
        move = ai.choose_move(
            model, us, them, 0, search_depth=2, exact_endgame=True
        )
        # Must push the a6 pawn to a7 (win in 3 plies) rather than h2.
        self.assertEqual(move[0], 1 << (5 * 8 + 0))
        self.assertEqual(move[1], 1 << (6 * 8 + 0))

        # Mirror role: Black pawn on rank 2 (winning in 2 plies after us moves),
        # White has a2 (double push delays? no, rank 2 can move a3 or a4) vs
        # rank 7 capture/block scenario; test _choose_exact_endgame_move picks
        # the slowest forced loss.
        us_loss = 1 << (1 * 8 + 0)
        them_win = 1 << (1 * 8 + 7)  # h2 -> h1 on opponent's turn
        memo.clear()
        loss_plies = ai._exact_endgame_plies(us_loss, them_win, 0, memo)
        self.assertEqual(loss_plies, -2)

        # Slowest forced loss: White d2, f2 vs Black c3, h4.
        # dxc3 loses in 6 plies; all other moves lose in 4 plies.
        us_sl = (1 << (1 * 8 + 3)) | (1 << (1 * 8 + 5))
        them_sl = (1 << (2 * 8 + 2)) | (1 << (3 * 8 + 7))
        memo.clear()
        self.assertEqual(ai._exact_endgame_plies(us_sl, them_sl, 0, memo), -6)
        chosen_sl = ai.choose_move(
            model, us_sl, them_sl, 0, search_depth=2, exact_endgame=True
        )
        # Must play dxc3 (6 plies) rather than a 4-ply loss.
        self.assertEqual(pr.format_move(chosen_sl, by_white=True), "dxc3")

        # No legal moves is a draw, and the exact solver prefers a draw to a
        # loss: White g2, d4 vs Black h3, d5; only gxh3 draws.
        us_dr = (1 << (1 * 8 + 6)) | (1 << (3 * 8 + 3))
        them_dr = (1 << (2 * 8 + 7)) | (1 << (4 * 8 + 3))
        memo.clear()
        self.assertEqual(ai._exact_endgame_plies(us_dr, them_dr, 0, memo), 0)
        chosen_dr = ai.choose_move(
            model, us_dr, them_dr, 0, search_depth=2, exact_endgame=True
        )
        self.assertEqual(pr.format_move(chosen_dr, by_white=True), "gxh3")

        # Prefer a win to a draw: White a2, c6 vs Black a5, d7; cxd7 and c7
        # win while a3/a4 only draw.
        us_wd = (1 << (1 * 8 + 0)) | (1 << (5 * 8 + 2))
        them_wd = (1 << (4 * 8 + 0)) | (1 << (6 * 8 + 3))
        memo.clear()
        self.assertEqual(ai._exact_endgame_plies(us_wd, them_wd, 0, memo), 3)
        chosen_wd = ai.choose_move(
            model, us_wd, them_wd, 0, search_depth=2, exact_endgame=True
        )
        self.assertIn(
            pr.format_move(chosen_wd, by_white=True), {"cxd7", "c7"}
        )

        # A blocked position with no legal moves is a draw (0).
        memo.clear()
        self.assertEqual(
            ai._exact_endgame_plies(1 << 8, 1 << 16, 0, memo), 0
        )
        self.assertEqual(ai._exact_endgame_plies(0, 1 << 16, 0, memo), 0)

    def test_root_rng_pruning_preserves_exact_ties(self) -> None:
        # Constant-value model makes all non-terminal moves tie exactly.
        model = ai.ValueNetwork(
            input_dim=ai.FEATURE_DIM,
            hidden_dim=1,
            hidden_weights=[[0.0] * ai.FEATURE_DIM],
            hidden_bias=[0.0],
            hidden2_weights=[[0.0]],
            hidden2_bias=[0.0],
            output_weights=[0.0],
            output_bias=0.0,
        )
        state = pr.initial_position("a", "a")
        legal = pr.generate_moves(*state)
        seen = {
            ai.choose_move(
                model,
                *state,
                rng=random.Random(seed),
                search_depth=2,
                win_delay_penalty=0.0,
            )
            for seed in range(80)
        }
        self.assertEqual(seen, set(legal))

    def test_tt_max_entries_bounds_cache_growth(self) -> None:
        model = ai.ValueNetwork.create(hidden_dim=2, seed=103)
        state = pr.initial_position("a", "a")
        tt: ai._TTTable = {}
        hints: ai._TTHints = {}
        memo: ai._LeafMemo = {}
        with mock.patch.object(ai, "_TT_MAX_ENTRIES", 8):
            val = ai._search_value(
                model, *state, 3, 0.0, 1.0, memo, tt=tt, hints=hints
            )
        self.assertTrue(0.0 <= val <= 1.0)
        self.assertLessEqual(len(tt), 8)
        self.assertLessEqual(len(hints), 8)
        self.assertLessEqual(len(memo), 8)

    def test_tt_trim_evicts_oldest_quarter_instead_of_clearing(self) -> None:
        tt: ai._TTTable = {
            (i, 0, 0, 1, 1.0, True): (ai._TT_EXACT, 0.5, None)
            for i in range(8)
        }
        memo: ai._LeafMemo = {(i, 0, 0): float(i) for i in range(8)}
        with mock.patch.object(ai, "_TT_MAX_ENTRIES", 8):
            ai._tt_store(
                tt,
                (99, 0, 0, 1, 1.0, True),
                (ai._TT_EXACT, 0.7, None),
            )
            ai._memo_store(memo, (99, 0, 0), 0.9)
        self.assertEqual(len(tt), 7)
        self.assertIn((99, 0, 0, 1, 1.0, True), tt)
        self.assertNotIn((0, 0, 0, 1, 1.0, True), tt)
        self.assertNotIn((1, 0, 0, 1, 1.0, True), tt)
        self.assertIn((7, 0, 0, 1, 1.0, True), tt)
        self.assertEqual(len(memo), 7)
        self.assertIn((99, 0, 0), memo)
        self.assertNotIn((0, 0, 0), memo)
        self.assertNotIn((1, 0, 0), memo)
        self.assertIn((7, 0, 0), memo)

    def test_packed_inference_ok_checks_forward_layers(self) -> None:
        model = ai.ValueNetwork.create(hidden_dim=2, seed=105)
        self.assertTrue(ai.packed_inference_ok(model))

        def custom_fl(
            self: ai.ValueNetwork, features: Sequence[float]
        ) -> tuple[list[float], list[float], float]:
            return [0.0] * self.hidden_dim, [0.0] * self.hidden_dim, -50.0

        with mock.patch.object(ai.ValueNetwork, "forward_layers", custom_fl):
            self.assertFalse(ai.packed_inference_ok(model))
        model.forward_layers = custom_fl.__get__(model, ai.ValueNetwork)  # type: ignore[method-assign]
        self.assertFalse(ai.packed_inference_ok(model))

    def test_choose_gaps_fast_successive_halving(self) -> None:
        model = ai.ValueNetwork.create(hidden_dim=2, seed=104)
        seen_depths: dict[int, int] = {}
        orig_search = ai._search_core
        in_call = False

        def recording_search(*args: object, **kwargs: object) -> float:
            nonlocal in_call
            if not in_call:
                depth = int(args[5])  # type: ignore[arg-type]
                seen_depths[depth] = seen_depths.get(depth, 0) + 1
                in_call = True
                try:
                    return orig_search(*args, **kwargs)  # type: ignore[arg-type]
                finally:
                    in_call = False
            return orig_search(*args, **kwargs)  # type: ignore[arg-type]

        with mock.patch.object(ai, "_search_core", recording_search):
            pair = ai._choose_gaps_fast(model, search_depth=4)
        self.assertEqual(len(pair), 2)
        # Depth 4 screens all 32 canonical pairs directly (64 mirrored calls).
        self.assertEqual(seen_depths.get(4), 64)

        # Multi-stage halving for search_depth > 4: 32@d4 -> 12@d5 -> 6@d6 -> 3@d7.
        seen_depths_7: dict[int, int] = {}
        in_call_7 = False

        def recording_search_7(*args: object, **kwargs: object) -> float:
            nonlocal in_call_7
            if not in_call_7:
                depth = int(args[5])  # type: ignore[arg-type]
                seen_depths_7[depth] = seen_depths_7.get(depth, 0) + 1
                in_call_7 = True
                try:
                    return 0.5
                finally:
                    in_call_7 = False
            return 0.5

        with mock.patch.object(ai, "_search_core", recording_search_7):
            pair_7 = ai._choose_gaps_fast(model, search_depth=7)
        self.assertEqual(len(pair_7), 2)
        self.assertEqual(seen_depths_7.get(4), 64)
        self.assertEqual(seen_depths_7.get(5), 24)
        self.assertEqual(seen_depths_7.get(6), 12)
        self.assertEqual(seen_depths_7.get(7), 6)

    def test_make_chooser_works_with_pawnrace(self) -> None:
        model = ai.ValueNetwork.create(seed=13)
        chooser = ai.make_chooser(
            model, rng=random.Random(14), search_depth=2, time_limit=1.0
        )
        self.addCleanup(chooser.close)
        out = io.StringIO()
        pr.play_game("W", io.StringIO("aa\n"), out, chooser=chooser)
        lines = out.getvalue().splitlines()
        self.assertEqual(len(lines), 1)
        us, them, ep = pr.initial_position("a", "a")
        move = pr.parse_move(us, them, ep, lines[0], by_white=True)
        self.assertIsNotNone(move)
        if move is not None:
            self.assertIn(move, pr.generate_moves(us, them, ep))
        chooser.close()
        self.assertFalse(
            any(
                thread.name == "pawnrace-ponder"
                for thread in threading.enumerate()
            )
        )

    def test_documented_defaults(self) -> None:
        def default(func: object, name: str) -> object:
            signature = inspect.signature(func)  # type: ignore[arg-type]
            return signature.parameters[name].default

        self.assertIsNone(ai.DEFAULT_SEARCH_DEPTH)
        self.assertEqual(ai.DEFAULT_GAP_SEARCH_DEPTH, 7)
        self.assertIsNone(default(ai.choose_move, "search_depth"))
        self.assertEqual(default(ai.score_gap_pair, "search_depth"), 1)
        self.assertEqual(default(ai.score_gap_pairs, "search_depth"), 1)
        self.assertEqual(default(ai.choose_gaps, "search_depth"), 1)
        self.assertEqual(
            default(ai.make_gap_chooser, "search_depth"), 7
        )
        self.assertEqual(default(ai.choose_move, "win_delay_penalty"), 0.02)
        self.assertEqual(
            default(ai.choose_move, "time_limit"),
            ai.DEFAULT_MOVE_TIME_LIMIT,
        )
        self.assertEqual(ai.DEFAULT_MOVE_TIME_LIMIT, 4.0)
        self.assertTrue(default(ai.make_chooser, "use_numba"))
        self.assertTrue(default(ai.make_chooser, "exact_gate"))
        self.assertEqual(
            default(ai.make_chooser, "time_limit"),
            ai.DEFAULT_MOVE_TIME_LIMIT,
        )
        self.assertTrue(default(ai.make_chooser, "ponder"))

    def test_cli_play_missing_model_returns_1(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing.json"
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                code = ai.main(["play", "W", "--model", str(missing)])
            self.assertEqual(code, 1)
            self.assertIn("ai:", err.getvalue())

    def test_hybrid_screlu_roundtrip_packed_and_numba(self) -> None:
        model = ai.HybridSCReLUNetwork.create(hidden_dim=16, seed=314)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "hybrid.json"
            model.save(path)
            loaded = ai.ValueNetwork.load(path)
            # Wrong input width on v4 load.
            bad_dim = loaded.to_dict()
            bad_dim["input_dim"] = ai.FEATURE_DIM
            bad_dim["hidden_weights"] = [
                row[: ai.FEATURE_DIM] for row in bad_dim["hidden_weights"]  # type: ignore[index]
            ]
            bad_path = Path(directory) / "bad_dim.json"
            bad_path.write_text(json.dumps(bad_dim), encoding="utf-8")
            with self.assertRaises(ValueError):
                ai.ValueNetwork.load(bad_path)
            with self.assertRaises(ValueError):
                ai.HybridSCReLUNetwork.load(bad_path)
        self.assertIsInstance(loaded, ai.HybridSCReLUNetwork)
        self.assertEqual(loaded.input_dim, ai.HYBRID_FEATURE_DIM)
        self.assertEqual(loaded.hidden_dim, 16)
        packed = loaded._pack_inference()
        state = pr.initial_position("b", "d")
        feats = ai.position_features_hybrid(*state)
        self.assertEqual(len(feats), ai.HYBRID_FEATURE_DIM)
        self.assertEqual(feats[96:], ai.position_features(*state))
        self.assertAlmostEqual(
            loaded.predict(feats),
            loaded._predict_packed(feats, packed),
            places=12,
        )
        # Reject wrong activation, missing layers/activation, bool dims, non-numeric bias.
        for mutate in (
            lambda d: d.__setitem__("activation", "tanh"),
            lambda d: d.pop("activation"),
            lambda d: d.pop("layers"),
            lambda d: d.__setitem__("layers", 2),
            lambda d: d.__setitem__("output_bias", "0"),
            lambda d: d.__setitem__("hidden_dim", True),
        ):
            bad = loaded.to_dict()
            mutate(bad)
            with self.assertRaises(ValueError):
                ai.ValueNetwork.from_dict(bad)
        if ai.NumbaPlayBackend is not None:
            import numpy as np

            # Reject float64 weights that overflow float32.
            overflow_model = ai.HybridSCReLUNetwork(
                input_dim=ai.HYBRID_FEATURE_DIM,
                hidden_dim=2,
                hidden_weights=[
                    [1e39] * ai.HYBRID_FEATURE_DIM,
                    [0.0] * ai.HYBRID_FEATURE_DIM,
                ],
                hidden_bias=[0.0, 0.0],
                output_weights=[1.0, 0.0],
                output_bias=0.0,
            )
            with self.assertRaises(ValueError):
                ai.NumbaPlayBackend(overflow_model, discount=0.98)

            backend = ai.NumbaPlayBackend(loaded, discount=0.98)
            self.assertTrue(backend._exact_ready_event.wait(30.0))
            self.assertTrue(backend.exact_ready)
            # Multi-ply incremental accumulator exactness across captures, EP, and promotion.
            acc_us = np.empty((4, 16), dtype=np.float32)
            acc_opp = np.empty((4, 16), dtype=np.float32)
            ref_u = np.empty(16, dtype=np.float32)
            ref_o = np.empty(16, dtype=np.float32)
            scratch_f = np.empty(ai.FEATURE_DIM, dtype=np.float64)
            scratch_a = np.empty(16, dtype=np.float32)
            ep_pos = ((1 << 32) | (1 << 10), (1 << 33) | (1 << 50), 1 << 41)
            ai._NB_ACC_INIT(
                ai._NB_U64(ep_pos[0]),
                ai._NB_U64(ep_pos[1]),
                backend.W_hT_f32,
                backend.b_h_f32,
                acc_us[0],
                acc_opp[0],
            )
            max_err = 0.0
            max_pred_err = 0.0
            for mv1 in pr.generate_moves(*ep_pos):
                c1 = pr.make_child(*ep_pos, mv1)
                ai._NB_ACC_UPDATE(
                    0,
                    ai._NB_U64(mv1[0]),
                    ai._NB_U64(mv1[1]),
                    ai._NB_U64(mv1[2]),
                    backend.W_hT_f32,
                    acc_us,
                    acc_opp,
                )
                ai._NB_ACC_INIT(
                    ai._NB_U64(c1[0]),
                    ai._NB_U64(c1[1]),
                    backend.W_hT_f32,
                    backend.b_h_f32,
                    ref_u,
                    ref_o,
                )
                max_err = max(
                    max_err,
                    float(np.max(np.abs(acc_us[1] - ref_u))),
                    float(np.max(np.abs(acc_opp[1] - ref_o))),
                )
                ai._NB_FILL_FEATURES(
                    ai._NB_U64(c1[0]),
                    ai._NB_U64(c1[1]),
                    ai._NB_U64(c1[2]),
                    scratch_f,
                )
                p_nb = float(
                    ai._NB_HYBRID_SCRELU_FROM_ACC(
                        acc_us[1],
                        scratch_f,
                        backend.W_hT_f32,
                        backend.W_o_f32,
                        backend.b_o,
                        scratch_a,
                    )
                )
                p_py = loaded.predict(ai.position_features_hybrid(*c1))
                max_pred_err = max(max_pred_err, abs(p_nb - p_py))
                for mv2 in pr.generate_moves(*c1)[:3]:
                    c2 = pr.make_child(*c1, mv2)
                    ai._NB_ACC_UPDATE(
                        1,
                        ai._NB_U64(mv2[0]),
                        ai._NB_U64(mv2[1]),
                        ai._NB_U64(mv2[2]),
                        backend.W_hT_f32,
                        acc_us,
                        acc_opp,
                    )
                    ai._NB_ACC_INIT(
                        ai._NB_U64(c2[0]),
                        ai._NB_U64(c2[1]),
                        backend.W_hT_f32,
                        backend.b_h_f32,
                        ref_u,
                        ref_o,
                    )
                    max_err = max(
                        max_err,
                        float(np.max(np.abs(acc_us[2] - ref_u))),
                        float(np.max(np.abs(acc_opp[2] - ref_o))),
                    )
            # Promotion move directly into _NB_ACC_UPDATE.
            promo_pos = (1 << 48, 1 << 55, 0)
            promo_mv = (1 << 48, 1 << 56, 0)
            c_promo = pr.make_child(*promo_pos, promo_mv)
            ai._NB_ACC_INIT(
                ai._NB_U64(promo_pos[0]),
                ai._NB_U64(promo_pos[1]),
                backend.W_hT_f32,
                backend.b_h_f32,
                acc_us[0],
                acc_opp[0],
            )
            ai._NB_ACC_UPDATE(
                0,
                ai._NB_U64(promo_mv[0]),
                ai._NB_U64(promo_mv[1]),
                ai._NB_U64(promo_mv[2]),
                backend.W_hT_f32,
                acc_us,
                acc_opp,
            )
            ai._NB_ACC_INIT(
                ai._NB_U64(c_promo[0]),
                ai._NB_U64(c_promo[1]),
                backend.W_hT_f32,
                backend.b_h_f32,
                ref_u,
                ref_o,
            )
            max_err = max(
                max_err,
                float(np.max(np.abs(acc_us[1] - ref_u))),
                float(np.max(np.abs(acc_opp[1] - ref_o))),
            )
            self.assertLess(max_err, 1e-5)
            self.assertLess(max_pred_err, 1e-5)
            pv = ai._search_core(
                loaded, packed, *state, 3, 0.0, 1.0, {}, 0.98, {}, True, None,
                use_unstoppable=False,
            )
            nv, _ = backend.score_position(*state, 3)
            # Numba selective search (QS/RFP/FP/LMR) intentionally differs
            # from the stdlib alpha-beta fallback; verify both are valid.
            self.assertGreater(pv, 0.0)
            self.assertLess(pv, 1.0)
            self.assertGreater(nv, 0.0)
            self.assertLess(nv, 1.0)
            # Gap search via Numba backend + time_limit fallback + bool discount rejection.
            gaps_nb = ai._choose_gaps_fast(
                loaded, numba_backend=backend, search_depth=2
            )
            gaps_py = ai._choose_gaps_fast(loaded, search_depth=2)
            self.assertEqual(gaps_nb, gaps_py)
            self.assertIn(gaps_nb[0], pr.FILES)
            self.assertIn(gaps_nb[1], pr.FILES)
            gaps_tl = ai._choose_gaps_fast(
                loaded, numba_backend=backend, search_depth=7, time_limit=0.05
            )
            self.assertIn(gaps_tl[0], pr.FILES)
            self.assertIn(gaps_tl[1], pr.FILES)
            bad_backend = mock.Mock(model=loaded, discount=True)
            with self.assertRaises(ValueError):
                ai.make_gap_chooser(loaded, numba_backend=bad_backend)
            with self.assertRaises(ValueError):
                ai.make_gap_chooser(
                    loaded,
                    numba_backend=backend,
                    win_delay_penalty=0.5,
                )

    def test_sparse_screlu_features_roundtrip_and_numba(self) -> None:
        if ai.NumbaPlayBackend is None:
            self.skipTest("Numba is not available")
        import numpy as np

        self.assertTrue(ai._ensure_numba_play_helpers())

        def mirror_files(board: int) -> int:
            out = 0
            bits = board
            while bits:
                lsb = bits & -bits
                bits ^= lsb
                square = lsb.bit_length() - 1
                rank, file = divmod(square, 8)
                out |= 1 << (rank * 8 + (7 - file))
            return out

        model = ai.SparseSCReLUNetwork.create(hidden_dim=16, seed=314)
        state = pr.initial_position("a", "h")
        active = ai.sparse_feature_indices(*state)
        feats = ai.position_features_sparse(*state)
        self.assertEqual(len(feats), ai.SPARSE_FEATURE_DIM)
        self.assertEqual(
            {i for i, value in enumerate(feats) if value},
            set(active),
        )
        self.assertTrue(
            all(value in (0.0, 1.0) for value in feats)
        )
        mirror_state = (
            mirror_files(state[0]),
            mirror_files(state[1]),
            0,
        )
        mirror_active = ai.sparse_feature_indices(*mirror_state)
        self.assertEqual(
            set(mirror_active),
            {ai.SPARSE_MIRROR_INDEX[i] for i in active},
        )
        mirror_feats = ai.position_features_sparse(*mirror_state)
        self.assertAlmostEqual(
            model.predict(feats),
            model.predict(mirror_feats),
            places=12,
        )
        packed = model._pack_inference()
        self.assertTrue(ai.packed_inference_ok(model))
        self.assertAlmostEqual(
            model._predict_packed(feats, packed),
            model.predict(feats),
            places=14,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sparse.json"
            model.save(path)
            loaded = ai.ValueNetwork.load(path)
            bad_dim = loaded.to_dict()
            bad_dim["input_dim"] = ai.FEATURE_DIM
            bad_path = Path(directory) / "bad_dim.json"
            bad_path.write_text(json.dumps(bad_dim), encoding="utf-8")
            with self.assertRaises(ValueError):
                ai.ValueNetwork.load(bad_path)
            with self.assertRaises(ValueError):
                ai.SparseSCReLUNetwork.load(bad_path)
        self.assertIsInstance(loaded, ai.SparseSCReLUNetwork)
        self.assertEqual(loaded.input_dim, ai.SPARSE_FEATURE_DIM)
        self.assertEqual(loaded.hidden_dim, 16)
        self.assertAlmostEqual(
            loaded.predict(feats), model.predict(feats), delta=1e-12
        )
        for mutate in (
            lambda d: d.__setitem__("activation", "tanh"),
            lambda d: d.__setitem__("feature_encoding", "dense"),
            lambda d: d.__setitem__("symmetry", "none"),
            lambda d: d.__setitem__("phase_buckets", 1),
            lambda d: d.__setitem__("hidden_dim", 15),
            lambda d: d.__setitem__("output_bias", [0.0]),
            lambda d: d.__setitem__("input_dim", True),
        ):
            with self.subTest(mutate=mutate):
                bad = loaded.to_dict()
                mutate(bad)
                with self.assertRaises(ValueError):
                    ai.ValueNetwork.from_dict(bad)

        buf = np.empty(ai.SPARSE_FEATURE_DIM, dtype=np.int32)
        nnz = ai._NB_SPARSE_ACTIVE_INDICES(
            ai._NB_U64(state[0]), ai._NB_U64(state[1]), buf
        )
        self.assertEqual({int(x) for x in buf[:nnz]}, set(active))
        qa, qb, qscale = ai._sparse_quant_scales(
            loaded.input_weights,
            loaded.hidden_bias,
            loaded.output_weights,
        )
        W = np.rint(
            np.asarray(loaded.input_weights, dtype=np.float64) * qa
        ).astype(np.int16)
        b = np.rint(
            np.asarray(loaded.hidden_bias, dtype=np.float64) * qa
        ).astype(np.int16)
        Wo = np.rint(
            np.asarray(loaded.output_weights, dtype=np.float64) * qb
        ).astype(np.int16)
        bo = np.ascontiguousarray(
            loaded.output_bias, dtype=np.float32
        )
        acc_u = np.empty(8, dtype=np.int32)
        acc_v = np.empty(8, dtype=np.int32)
        p_nb = ai._NB_SPARSE_SCRELU_Q16(
            ai._NB_U64(state[0]),
            ai._NB_U64(state[1]),
            W,
            b,
            Wo,
            bo,
            np.int32(qa),
            np.float64(qscale),
            np.asarray(ai.SPARSE_MIRROR_INDEX, dtype=np.int32),
            buf,
            acc_u,
            acc_v,
        )
        self.assertAlmostEqual(
            float(p_nb), loaded.predict(feats), delta=1e-5
        )
        # Incremental int32 board accumulators must match quantized
        # recomputation across moves, captures, en passant, and promotion.
        Wm = np.ascontiguousarray(
            W[np.asarray(ai.SPARSE_MIRROR_INDEX, dtype=np.intp)]
        )
        stack = 4
        acc_us = np.empty((stack, 8), dtype=np.int32)
        acc_opp = np.empty((stack, 8), dtype=np.int32)
        mir_us = np.empty((stack, 8), dtype=np.int32)
        mir_opp = np.empty((stack, 8), dtype=np.int32)
        ai._NB_ACC_INIT(
            ai._NB_U64(state[0]),
            ai._NB_U64(state[1]),
            W,
            b,
            acc_us[0],
            acc_opp[0],
        )
        ai._NB_ACC_INIT(
            ai._NB_U64(state[0]),
            ai._NB_U64(state[1]),
            Wm,
            b,
            mir_us[0],
            mir_opp[0],
        )
        p_inc = ai._NB_SPARSE_SCRELU_INC_Q16(
            ai._NB_U64(state[0]),
            ai._NB_U64(state[1]),
            W,
            Wm,
            Wo,
            bo,
            np.int32(qa),
            np.float64(qscale),
            buf,
            acc_us[0],
            mir_us[0],
            acc_u,
            acc_v,
        )
        self.assertAlmostEqual(
            float(p_inc), loaded.predict(feats), delta=1e-5
        )
        ep_pos = (
            (1 << 32) | (1 << 10),
            (1 << 33) | (1 << 50),
            1 << 41,
        )
        ai._NB_ACC_INIT(
            ai._NB_U64(ep_pos[0]),
            ai._NB_U64(ep_pos[1]),
            W,
            b,
            acc_us[0],
            acc_opp[0],
        )
        ai._NB_ACC_INIT(
            ai._NB_U64(ep_pos[0]),
            ai._NB_U64(ep_pos[1]),
            Wm,
            b,
            mir_us[0],
            mir_opp[0],
        )
        for mv in pr.generate_moves(*ep_pos):
            child = pr.make_child(*ep_pos, mv)
            ai._NB_ACC_UPDATE(
                0,
                ai._NB_U64(mv[0]),
                ai._NB_U64(mv[1]),
                ai._NB_U64(mv[2]),
                W,
                acc_us,
                acc_opp,
            )
            ai._NB_ACC_UPDATE(
                0,
                ai._NB_U64(mv[0]),
                ai._NB_U64(mv[1]),
                ai._NB_U64(mv[2]),
                Wm,
                mir_us,
                mir_opp,
            )
            p_child = ai._NB_SPARSE_SCRELU_INC_Q16(
                ai._NB_U64(child[0]),
                ai._NB_U64(child[1]),
                W,
                Wm,
                Wo,
                bo,
                np.int32(qa),
                np.float64(qscale),
                buf,
                acc_us[1],
                mir_us[1],
                acc_u,
                acc_v,
            )
            self.assertAlmostEqual(
                float(p_child),
                loaded.predict(ai.position_features_sparse(*child)),
                delta=1e-5,
            )
        overflow_model = ai.SparseSCReLUNetwork(
            input_dim=ai.SPARSE_FEATURE_DIM,
            hidden_dim=2,
            input_weights=[[1e39] for _ in range(ai.SPARSE_FEATURE_DIM)],
            hidden_bias=[0.0],
            output_weights=[[1.0], [0.0], [0.0], [0.0]],
            output_bias=[0.0, 0.0, 0.0, 0.0],
        )
        with self.assertRaises(ValueError):
            ai.NumbaPlayBackend(overflow_model, discount=0.98)
        large_board_model = ai.SparseSCReLUNetwork(
            input_dim=ai.SPARSE_FEATURE_DIM,
            hidden_dim=2,
            input_weights=[[9.0] for _ in range(ai.SPARSE_FEATURE_DIM)],
            hidden_bias=[0.0],
            output_weights=[[1.0], [0.0], [0.0], [0.0]],
            output_bias=[0.0, 0.0, 0.0, 0.0],
        )
        large_backend = ai.NumbaPlayBackend(
            large_board_model, discount=0.98
        )
        self.assertEqual(large_backend.acc_us_stack.dtype, np.int32)
        tiny_model = ai.SparseSCReLUNetwork(
            input_dim=ai.SPARSE_FEATURE_DIM,
            hidden_dim=2,
            input_weights=[[1e-310] for _ in range(ai.SPARSE_FEATURE_DIM)],
            hidden_bias=[0.0],
            output_weights=[[1.0], [0.0], [0.0], [0.0]],
            output_bias=[0.0, 0.0, 0.0, 0.0],
        )
        self.assertGreaterEqual(
            tiny_model.predict(feats), 0.0
        )
        self.assertLessEqual(
            tiny_model.predict(feats), 1.0
        )
        backend = ai.NumbaPlayBackend(loaded, discount=0.98)
        self.assertTrue(backend._exact_ready_event.wait(30.0))
        self.assertEqual(backend.W_sparse_f32.dtype, np.int16)
        self.assertEqual(backend.W_sparse_mirror_f32.dtype, np.int16)
        self.assertEqual(backend.b_sparse_f32.dtype, np.int16)
        self.assertEqual(backend.Wo_sparse_f32.dtype, np.int16)
        self.assertEqual(backend.acc_us_stack.dtype, np.int32)
        self.assertEqual(backend.scratch_acc_f32.dtype, np.int32)
        move_nb = backend.choose_move(
            *state, max_depth=2, time_limit=None, stop_event=None
        )
        move_py = ai.choose_move(
            loaded,
            *state,
            search_depth=2,
            win_delay_penalty=0.02,
            exact_endgame=False,
            time_limit=None,
        )
        self.assertEqual(move_nb, move_py)
        self.assertIn(move_nb, pr.generate_moves(*state))
        score_nb, depth = backend.score_position(*state, 2)
        self.assertGreater(score_nb, 0.0)
        self.assertLess(score_nb, 1.0)
        self.assertEqual(depth, 2)

    def test_dfpn_child_eviction_and_zero_budget(self) -> None:
        if ai.NumbaPlayBackend is None:
            self.skipTest("Numba is not available")
        import numpy as np

        model = ai.ValueNetwork.create(hidden_dim=2, seed=315)
        backend = ai.NumbaPlayBackend(model, discount=0.98)
        self.assertTrue(backend._exact_ready_event.wait(30.0))
        self.assertTrue(backend.exact_ready)
        # node_budget=0 must return unresolved (-2) even on immediate win / 0-pawn draw.
        df_tt = backend._ensure_dfpn_tt()
        df_scratch = backend._ensure_dfpn_scratch()
        ctl = np.zeros(1, dtype=np.float64)
        for st in ((1 << 48, 1 << 55, 0), (1 << 40, 1 << 55, 0), (0, 1 << 55, 0)):
            res, used, mc = ai._NB_DFPN_FAST_KIND(
                ai._NB_U64(st[0]),
                ai._NB_U64(st[1]),
                ai._NB_U64(st[2]),
                np.int8(0),
                *df_tt,
                np.int64(0),
                np.int32(ai.EXACT_GATE_DFPN_EPS_NUM),
                ctl,
                *df_scratch,
            )
            self.assertEqual(int(res), -2)
            self.assertEqual(int(used), 0)
            self.assertEqual(int(mc), -1)
        # Multi-ply winning position: evict non-root child TT entries and verify re-proof recovers move.
        u = (1 << 24) | (1 << 29)  # a4, f4
        t = (1 << 40) | (1 << 46)  # a6, g6
        res1, _, mc1 = ai._NB_DFPN_FAST_KIND(
            ai._NB_U64(u), ai._NB_U64(t), ai._NB_U64(0), np.int8(0),
            *df_tt, np.int64(50_000), np.int32(ai.EXACT_GATE_DFPN_EPS_NUM),
            ctl, *df_scratch,
        )
        self.assertEqual(int(res1), 1)
        self.assertGreaterEqual(int(mc1), 0)
        root_idx = int(
            ai._NB_STATE_HASH(ai._NB_U64(u), ai._NB_U64(t), ai._NB_U64(0))
            & ai._NB_U64(df_tt[0].shape[0] - 1)
        )
        saved_valid = int(df_tt[7][root_idx])
        df_tt[7].fill(0)
        df_tt[7][root_idx] = saved_valid
        res2, _, mc2 = ai._NB_DFPN_FAST_KIND(
            ai._NB_U64(u), ai._NB_U64(t), ai._NB_U64(0), np.int8(0),
            *df_tt, np.int64(50_000), np.int32(ai.EXACT_GATE_DFPN_EPS_NUM),
            ctl, *df_scratch,
        )
        self.assertEqual(int(res2), 1)
        self.assertGreaterEqual(int(mc2), 0)
        mv = backend._decode_move_checked(u, t, 0, int(mc2))
        self.assertIsNotNone(mv)

    def test_packed_sparse_overflow_guard_and_parity(self) -> None:
        if ai.NumbaPlayBackend is None:
            self.skipTest("Numba is not available")
        import numpy as np

        rng_v5 = np.random.default_rng(11)
        h_v5 = 16
        half_v5 = h_v5 // 2
        model = ai.SparseSCReLUNetwork(
            input_dim=ai.SPARSE_FEATURE_DIM,
            hidden_dim=h_v5,
            input_weights=rng_v5.normal(
                0.0, 0.2, (ai.SPARSE_FEATURE_DIM, half_v5)
            ).tolist(),
            hidden_bias=rng_v5.normal(0.0, 0.1, (half_v5,)).tolist(),
            output_weights=rng_v5.normal(
                0.0, 0.25, (ai.SPARSE_PHASE_BUCKETS, half_v5)
            ).tolist(),
            output_bias=[0.0] * ai.SPARSE_PHASE_BUCKETS,
        )
        backend = ai.NumbaPlayBackend(model, discount=0.98)
        self.assertTrue(backend._exact_ready_event.wait(30.0))
        self.assertTrue(backend.sparse_use_i16_acc)

        # Legal 14-pawn 4x4-minus-corners board activates 36 pair608 features.
        us_36 = sum(
            1 << (r * 8 + f)
            for r in (1, 2)
            for f in range(4)
            if not (r == 1 and f == 0)
        )
        them_36 = sum(
            1 << (r * 8 + f)
            for r in (3, 4)
            for f in range(4)
            if not (r == 4 and f == 3)
        )
        pair_idx = [
            i
            for i in ai.sparse_feature_indices(us_36, them_36, 0)
            if i >= ai.SPARSE_PAIR_OFFSET
        ]
        self.assertEqual(len(pair_idx), 36)
        for weight in (1100, -1100):
            w_adv = np.zeros((ai.SPARSE_FEATURE_DIM, 2), dtype=np.int16)
            for i in pair_idx:
                w_adv[i, 0] = weight
            b_adv = np.zeros(1, dtype=np.int16)
            self.assertFalse(ai._sparse_i16_acc_is_safe(w_adv, b_adv, 1, 255))
        self.assertFalse(
            ai._sparse_i16_acc_is_safe(
                backend.W_sparse_pair_i16,
                backend.b_sparse_f32,
                model.half_hidden,
                32768,
            )
        )

        # Exact parity between PACKED_I16, PACKED_I32, and Q16 on boundary boards.
        states = (
            (us_36, them_36, 0),
            (1 << 8, 1 << 55, 0),
            (0x0000000000007F00, 0x007E000000000000, 0),
            (0x000000000000FE00, 0x00BF000000000000, 0),
            (0x0000000000000000, 1 << 48, 0),
        )
        for us, them, ep in states:
            buf = np.empty(ai.SPARSE_FEATURE_DIM, dtype=np.int32)
            nnz = ai._NB_SPARSE_ACTIVE_INDICES(
                np.uint64(us), np.uint64(them), buf
            )
            self.assertEqual(
                set(int(x) for x in buf[:nnz]),
                set(ai.sparse_feature_indices(us, them, ep)),
            )
            ai._NB_ACC_INIT(
                np.uint64(us), np.uint64(them),
                backend.W_sparse_f32, backend.b_sparse_f32,
                backend.acc_us_stack[0], backend.acc_opp_stack[0],
            )
            ai._NB_ACC_INIT(
                np.uint64(us), np.uint64(them),
                backend.W_sparse_mirror_f32, backend.b_sparse_f32,
                backend.acc_us_mirror_stack[0], backend.acc_opp_mirror_stack[0],
            )
            p_ref = ai._NB_SPARSE_SCRELU_INC_Q16(
                np.uint64(us), np.uint64(them),
                backend.W_sparse_f32, backend.W_sparse_mirror_f32,
                backend.Wo_sparse_f32, backend.bo_sparse_f32,
                backend.sparse_qa, backend.sparse_scale,
                backend.scratch_nz_idx,
                backend.acc_us_stack[0], backend.acc_us_mirror_stack[0],
                backend.scratch_acc_f32, backend.scratch_nz_val,
            )
            p_i16 = ai._NB_SPARSE_SCRELU_INC_PACKED_I16(
                np.uint64(us), np.uint64(them),
                backend.W_sparse_pair_i16, backend.Wo_sparse_pair_i16,
                backend.bo_sparse_f32, backend.sparse_qa, backend.sparse_scale,
                backend.scratch_nz_idx,
                backend.acc_us_stack[0], backend.acc_us_mirror_stack[0],
                backend.scratch_acc_uv_i16,
            )
            p_i32 = ai._NB_SPARSE_SCRELU_INC_PACKED_I32(
                np.uint64(us), np.uint64(them),
                backend.W_sparse_pair_i16, backend.Wo_sparse_pair_i16,
                backend.bo_sparse_f32, backend.sparse_qa, backend.sparse_scale,
                backend.scratch_nz_idx,
                backend.acc_us_stack[0], backend.acc_us_mirror_stack[0],
                backend.scratch_acc_uv_i32,
            )
            p_disp_i16 = ai._NB_SPARSE_SCRELU_INC_PACKED(
                np.uint64(us), np.uint64(them),
                backend.W_sparse_pair_i16, backend.Wo_sparse_pair_i16,
                backend.bo_sparse_f32, backend.sparse_qa, backend.sparse_scale,
                backend.scratch_nz_idx,
                backend.acc_us_stack[0], backend.acc_us_mirror_stack[0],
                backend.scratch_acc_uv_i16, backend.scratch_acc_uv_i32,
                True,
            )
            p_disp_i32 = ai._NB_SPARSE_SCRELU_INC_PACKED(
                np.uint64(us), np.uint64(them),
                backend.W_sparse_pair_i16, backend.Wo_sparse_pair_i16,
                backend.bo_sparse_f32, backend.sparse_qa, backend.sparse_scale,
                backend.scratch_nz_idx,
                backend.acc_us_stack[0], backend.acc_us_mirror_stack[0],
                backend.scratch_acc_uv_i16, backend.scratch_acc_uv_i32,
                False,
            )
            self.assertEqual(p_i16, p_ref)
            self.assertEqual(p_i32, p_ref)
            self.assertEqual(p_disp_i16, p_ref)
            self.assertEqual(p_disp_i32, p_ref)

    def test_sparse_pairwise_v6_roundtrip_and_parity(self) -> None:
        if ai.NumbaPlayBackend is None:
            self.skipTest("Numba is not available")
        import numpy as np

        rng = np.random.default_rng(19)
        h = 16
        half = h // 2
        pdim = half // 2
        model = ai.SparsePairwiseNetwork(
            input_dim=ai.SPARSE_V6_FEATURE_DIM,
            hidden_dim=h,
            input_weights=rng.normal(
                0.0, 0.2, (ai.SPARSE_V6_FEATURE_DIM, half)
            ).tolist(),
            hidden_bias=rng.normal(0.0, 0.1, (half,)).tolist(),
            output_weights=rng.normal(0.0, 0.25, (pdim,)).tolist(),
            output_bias=0.05,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "v6.json"
            model.save(path)
            loaded = ai.ValueNetwork.load(path)
        self.assertIsInstance(loaded, ai.SparsePairwiseNetwork)
        backend = ai.NumbaPlayBackend(loaded, discount=0.98)
        self.assertEqual(int(backend.model_kind), 4)
        self.assertTrue(backend.sparse_use_i16_acc)

        states = (
            (0x0000000000007F00, 0x007E000000000000, 0),
            (0x000000000000FE00, 0x00BF000000000000, 0),
            (0x0000000000000100, 0x0080000000000000, 0),
        )
        for us, them, ep in states:
            p_py = loaded.predict(ai.position_features_sparse_v6(us, them, ep))
            ai._NB_ACC_INIT(
                np.uint64(us), np.uint64(them),
                backend.W_sparse_f32, backend.b_sparse_f32,
                backend.acc_us_stack[0], backend.acc_opp_stack[0],
            )
            ai._NB_ACC_INIT(
                np.uint64(us), np.uint64(them),
                backend.W_sparse_mirror_f32, backend.b_sparse_f32,
                backend.acc_us_mirror_stack[0], backend.acc_opp_mirror_stack[0],
            )
            p_i16 = ai._NB_SPARSE_V6_PAIRWISE_INC_PACKED_I16(
                np.uint64(us), np.uint64(them),
                backend.W_sparse_pair_i16, backend.Wo_sparse_pair_i16,
                backend.bo_sparse_f32, backend.sparse_qa, backend.sparse_scale,
                backend.scratch_nz_idx,
                backend.acc_us_stack[0], backend.acc_us_mirror_stack[0],
                backend.scratch_acc_uv_i16,
            )
            p_i32 = ai._NB_SPARSE_V6_PAIRWISE_INC_PACKED_I32(
                np.uint64(us), np.uint64(them),
                backend.W_sparse_pair_i16, backend.Wo_sparse_pair_i16,
                backend.bo_sparse_f32, backend.sparse_qa, backend.sparse_scale,
                backend.scratch_nz_idx,
                backend.acc_us_stack[0], backend.acc_us_mirror_stack[0],
                backend.scratch_acc_uv_i32,
            )
            self.assertAlmostEqual(p_i16, p_py, places=12)
            self.assertAlmostEqual(p_i32, p_py, places=12)
            # Horizontal-mirror invariance check.
            def _mirror_files(bb: int) -> int:
                out = 0
                for sq in range(64):
                    if (bb >> sq) & 1:
                        r, f = divmod(sq, 8)
                        out |= 1 << (r * 8 + (7 - f))
                return out

            m_us = _mirror_files(us)
            m_them = _mirror_files(them)
            p_mir = loaded.predict(
                ai.position_features_sparse_v6(m_us, m_them, ep)
            )
            self.assertAlmostEqual(p_mir, p_py, places=12)

        # Cover all 8 filerel64 states (0=empty,1=own,2=opp,3=ahead,4=tied,5=behind,6=ram,7=stacked).
        fr_u = (
            (1 << (1 * 8 + 1))  # b2 own only (st=1)
            | (1 << (3 * 8 + 3))  # d4 own ahead vs d6 (st=3)
            | (1 << (2 * 8 + 4))  # e3 tied vs e6 (st=4)
            | (1 << (1 * 8 + 5))  # f2 behind vs f4 (st=5)
            | (1 << (2 * 8 + 6))  # g3 ram vs g4 (st=6)
            | (1 << (1 * 8 + 7)) | (1 << (2 * 8 + 7))  # h2,h3 stacked vs h7 (st=7)
        )
        fr_t = (
            (1 << (5 * 8 + 2))  # c6 opp only (st=2)
            | (1 << (5 * 8 + 3))  # d6
            | (1 << (5 * 8 + 4))  # e6
            | (1 << (3 * 8 + 5))  # f4
            | (1 << (3 * 8 + 6))  # g4
            | (1 << (6 * 8 + 7))  # h7
        )
        fr_buf = np.empty(ai.SPARSE_V6_FEATURE_DIM, dtype=np.int32)
        fr_nnz = ai._NB_APPEND_FILEREL64(
            np.uint64(fr_u), np.uint64(fr_t), fr_buf, 0
        )
        fr_got = {int(x) for x in fr_buf[:fr_nnz]}
        fr_exp = {
            i
            for i in ai.sparse_v6_feature_indices(fr_u, fr_t, 0)
            if i >= ai.SPARSE_FILEREL_OFFSET
        }
        self.assertEqual(fr_got, fr_exp)
        # End-to-end model_kind == 4 search check.
        mv_v6 = backend.choose_move(
            *states[0], max_depth=2, time_limit=None, stop_event=None
        )
        self.assertIn(mv_v6, pr.generate_moves(*states[0]))

    def test_lazy_smp_validation_and_partial_start_cleanup(self) -> None:
        if ai.NumbaPlayBackend is None:
            self.skipTest("Numba is not available")
        from unittest import mock

        model = ai.ValueNetwork.load(ai.DEFAULT_MODEL_PATH)
        for bad in (0, -1, True, False, 1.5, "3"):
            with self.assertRaises(ValueError):
                ai.NumbaPlayBackend(model, discount=0.98, threads=bad)  # type: ignore[arg-type]

        bk = ai.NumbaPlayBackend(model, discount=0.98, threads=3)
        self.assertEqual(bk.num_threads, 3)
        self.assertEqual(len(bk._smp_helpers), 2)
        st = pr.initial_position("c", "f")

        orig_start = threading.Thread.start
        calls = 0

        def flaky_start(self_th: threading.Thread) -> None:
            nonlocal calls
            if self_th.name.startswith("pawnrace-smp-"):
                calls += 1
                if calls == 2:
                    raise RuntimeError("injected thread start failure")
            orig_start(self_th)

        with mock.patch.object(threading.Thread, "start", flaky_start):
            with self.assertRaises(RuntimeError):
                bk.choose_move(
                    *st, max_depth=None, time_limit=0.5, stop_event=None
                )
        leaked = [
            t
            for t in threading.enumerate()
            if t.name.startswith("pawnrace-smp-")
        ]
        self.assertEqual(leaked, [])

        mv = bk.choose_move(
            *st, max_depth=None, time_limit=0.05, stop_event=None
        )
        self.assertIn(mv, pr.generate_moves(*st))

    def test_cli_play_malformed_model_returns_1(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.json"
            path.write_text("{}", encoding="utf-8")
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                code = ai.main(["play", "W", "--model", str(path)])
            self.assertEqual(code, 1)
            self.assertIn("ai:", err.getvalue())

if __name__ == "__main__":
    unittest.main()
