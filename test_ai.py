"""Tests for the Pawn Race self-play value network in ``ai.py``."""

from __future__ import annotations

import contextlib
import inspect
import io
import json
import math
import os
import random
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import ai
import pawnrace as pr


class _TtyBuffer(io.StringIO):
    encoding = "utf-8"

    def isatty(self) -> bool:
        return True


class _AsciiTtyBuffer(_TtyBuffer):
    encoding = "ascii"


class _PlainTtyBuffer(_TtyBuffer):
    encoding = None  # type: ignore[assignment]


def _terminal(width: int = 80):
    return mock.patch.object(
        ai.shutil,
        "get_terminal_size",
        return_value=os.terminal_size((width, 24)),
    )


class FeatureAndModelTest(unittest.TestCase):
    def test_shipped_model_loads_and_scores_positions(self) -> None:
        path = Path(ai.__file__).with_name("ai_model.json")
        self.assertLess(path.stat().st_size, 1_000_000)
        model = ai.ValueNetwork.load(path)
        self.assertEqual(model.input_dim, ai.FEATURE_DIM)
        self.assertEqual(model.hidden_dim, ai.DEFAULT_HIDDEN_DIM)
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
        self.assertEqual(child_features[44], 1.0)
        # No White pawn attacks d3, so no en passant capture is available.
        self.assertEqual(child_features[55], 0.0)

        # A White e5 pawn can capture en passant on d6 after Black d7-d5.
        ep_state = (1 << 36, 1 << 35, 1 << 43)
        self.assertEqual(ai.position_features(*ep_state)[55], 1.0)
        # With the en passant target on c6, e5 cannot capture and only the
        # generic en passant indicator changes.
        no_capture = ai.position_features(1 << 36, 1 << 35, 1 << 42)
        self.assertEqual(no_capture[55], 0.0)
        self.assertEqual(no_capture[44], 1.0)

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

        # a7 is a promotion-ready pawn.
        ready = ai.position_features(1 << 48, 1 << 55, 0)
        self.assertAlmostEqual(ready[53], 1.0 / 7.0)
        self.assertAlmostEqual(ready[54], 0.0)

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
        self.assertAlmostEqual(ready[53], 1.0 / 7.0)
        self.assertAlmostEqual(ready[54], 1.0 / 7.0)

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
        self.assertEqual(ep_a6[55], 1.0)
        ep_b6 = ai.position_features(1 << 32, 1 << 33, 1 << 41)
        self.assertEqual(ep_b6[55], 1.0)
        no_ep = ai.position_features(1 << 33, 1 << 32, 0)
        self.assertEqual(no_ep[55], 0.0)

    def test_mirror_features_is_involution_and_matches_mirrored_gaps(
        self,
    ) -> None:
        state = pr.initial_position("a", "c")
        features = ai.position_features(*state)
        mirrored = ai._mirror_features(features)
        self.assertEqual(len(mirrored), ai.FEATURE_DIM)
        self.assertEqual(ai._mirror_features(mirrored), features)
        expected = ai.position_features(*pr.initial_position("h", "f"))
        for got, want in zip(mirrored, expected, strict=True):
            self.assertAlmostEqual(got, want, delta=1e-12)

    def test_mirror_features_matches_reflected_midgame_positions(self) -> None:
        def mirror_bits(board: int) -> int:
            result = 0
            for rank in range(8):
                byte = (board >> (8 * rank)) & 0xFF
                reversed_byte = int(f"{byte:08b}"[::-1], 2)
                result |= reversed_byte << (8 * rank)
            return result

        rng = random.Random(77)
        checked = 0
        for _ in range(16):
            state = pr.initial_position(
                rng.choice(pr.FILES), rng.choice(pr.FILES)
            )
            for _ in range(rng.randrange(1, 26)):
                moves = pr.generate_moves(*state)
                if not moves:
                    break
                move = rng.choice(moves)
                if move[1] & pr.RANK_8:
                    break
                state = pr.make_child(*state, move)
                us, them, ep = state
                expected = ai._mirror_features(
                    ai.position_features(us, them, ep)
                )
                reflected = ai.position_features(
                    mirror_bits(us), mirror_bits(them), mirror_bits(ep)
                )
                for got, want in zip(expected, reflected, strict=True):
                    self.assertAlmostEqual(got, want, delta=1e-12)
                checked += 1
        self.assertGreater(checked, 50)

    def test_create_rejects_bad_dimensions(self) -> None:
        with self.assertRaises(ValueError):
            ai.ValueNetwork.create(input_dim=0)
        with self.assertRaises(ValueError):
            ai.ValueNetwork.create(hidden_dim=0)

    def test_predict_and_evaluate_bounds(self) -> None:
        model = ai.ValueNetwork.create(seed=1)
        us, them, ep = pr.initial_position("a", "a")
        evaluation = ai.evaluate_position(model, us, them, ep)
        self.assertGreater(evaluation, 0.0)
        self.assertLess(evaluation, 1.0)
        prediction = model.predict(ai.position_features(us, them, ep))
        self.assertAlmostEqual(prediction, evaluation, delta=1e-12)
        self.assertEqual(ai.evaluate_position(model, 0, them, 0), 0.0)
        self.assertEqual(ai.evaluate_position(model, us, 0, 0), 1.0)
        blocked = (1 << 8, 1 << 16, 0)
        self.assertEqual(ai.evaluate_position(model, *blocked), 0.0)
        with self.assertRaises(ValueError):
            model.predict((0.0, 1.0))

    def test_choose_move_is_legal_and_deterministic(self) -> None:
        model = ai.ValueNetwork.create(seed=2)
        us, them, ep = pr.initial_position("a", "a")
        moves = pr.generate_moves(us, them, ep)
        first = ai.choose_move(model, us, them, ep)
        second = ai.choose_move(model, us, them, ep)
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

    def test_ordered_moves_prioritises_promotions_captures_advancement(
        self,
    ) -> None:
        promotion = (1 << 48, 1 << 56, pr.QUIET)
        capture = (1 << 9, 1 << 18, pr.CAPTURE)
        advanced_quiet = (1 << 33, 1 << 41, pr.QUIET)
        shallow_quiet = (1 << 9, 1 << 17, pr.QUIET)
        ordered = ai._ordered_moves(
            [shallow_quiet, capture, advanced_quiet, promotion]
        )
        self.assertEqual(
            ordered,
            [promotion, capture, advanced_quiet, shallow_quiet],
        )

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
                return 0.0
            moves = pr.generate_moves(us, them, ep)
            if not moves:
                return 0.0
            if them == 0:
                return 1.0
            ep = ai._canonical_ep(us, them, ep)
            if depth <= 0:
                return leaf_value(model, us, them, ep)
            best = 0.0
            for move in moves:
                if move[1] & pr.RANK_8:
                    value = 1.0
                else:
                    child = pr.make_child(us, them, ep, move)
                    if not pr.has_legal_move(*child):
                        value = 1.0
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
            ep = ai._canonical_ep(us, them, ep)
            best = -1.0
            best_moves: list[pr.Move] = []
            for move in pr.generate_moves(us, them, ep):
                if move[1] & pr.RANK_8:
                    value = 1.0
                else:
                    child = pr.make_child(us, them, ep, move)
                    if not pr.has_legal_move(*child):
                        value = 1.0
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
                    ai._search_value(model, *state, depth, 0.0, 1.0),
                    oracle(model, *state, depth),
                    delta=1e-12,
                )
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
        self.assertEqual(ai.DEFAULT_SEARCH_DEPTH, 6)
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
            None,
        ]
        for depth in bad_depths:
            with self.subTest(search_depth=depth):
                with self.assertRaises(ValueError):
                    ai.choose_move(
                        model,
                        *state,
                        search_depth=depth,  # type: ignore[arg-type]
                    )
                with self.assertRaises(ValueError):
                    ai.self_play_game(
                        model,
                        white_gap="a",
                        black_gap="a",
                        max_plies=1,
                        search_depth=depth,  # type: ignore[arg-type]
                    )
        for factory in (ai.make_chooser, ai.make_gap_chooser):
            with self.assertRaises(ValueError):
                factory(model, search_depth=0)
        with mock.patch.object(ai, "choose_move", return_value=move) as choose:
            chooser = ai.make_chooser(model)
            self.assertEqual(chooser(*state), move)
        choose.assert_called_once_with(
            model,
            *state,
            rng=None,
            epsilon=0.0,
            search_depth=ai.DEFAULT_SEARCH_DEPTH,
            win_delay_penalty=ai.DEFAULT_WIN_DELAY_PENALTY,
        )
        with mock.patch.object(ai, "choose_move", return_value=move) as choose:
            ai.self_play_game(
                model,
                white_gap="a",
                black_gap="a",
                max_plies=1,
                search_depth=3,
            )
        self.assertEqual(choose.call_args.kwargs["search_depth"], 3)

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

    def test_choose_move_takes_terminal_win(self) -> None:
        model = ai.ValueNetwork.create(seed=3)
        # Promotion a8 is available alongside non-terminal b-pawn moves.
        us, them = (1 << 48) | (1 << 9), 1 << 19
        state = (us, them, 0)
        move = ai.choose_move(model, *state)
        self.assertEqual(pr.format_move(move, by_white=True), "a8")
        self.assertTrue(move[1] & pr.RANK_8)

        # Capturing the last enemy pawn also wins immediately.
        state = (1 << 8, 1 << 17, 0)
        move = ai.choose_move(model, *state)
        self.assertEqual(pr.format_move(move, by_white=True), "axb3")

        # A move leaving the opponent without legal moves is a terminal win.
        state = ((1 << 8) | (1 << 10), 1 << 16, 0)
        move = pr.generate_moves(*state)[0]
        child = pr.make_child(*state, move)
        self.assertFalse(pr.has_legal_move(*child))
        self.assertEqual(ai.score_move(model, *state, move), 1.0)
        for depth in (1, 2, 6):
            self.assertEqual(
                ai._search_move_value(model, *state, move, depth), 1.0
            )

        # Here every white move (b3, b4, or bxa3) wins immediately.
        state = ((1 << 8) | (1 << 9), 1 << 16, 0)
        scored = dict(ai.score_moves(model, *state))
        self.assertTrue(scored)
        self.assertTrue(all(score == 1.0 for score in scored.values()))
        move = ai.choose_move(model, *state)
        self.assertIn(move, scored)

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

    def test_self_play_uses_black_gap_choice(self) -> None:
        model = ai.ValueNetwork.create(seed=26)
        rng = random.Random(27)
        with mock.patch.object(
            ai, "choose_gaps", return_value=("f", "g")
        ) as choose:
            game = ai.self_play_game(
                model, rng=rng, epsilon=0.25, max_plies=5
            )
        self.assertEqual(game.gaps, ("f", "g"))
        choose.assert_called_once_with(
            model,
            rng=rng,
            epsilon=0.25,
            white_gap=None,
            black_gap=None,
        )
        self.assertGreater(len(game.examples), 0)
        state = pr.initial_position("f", "g")
        for move in game.moves:
            self.assertIn(move, pr.generate_moves(*state))
            state = pr.make_child(*state, move)

        with mock.patch.object(
            ai, "choose_gaps", side_effect=AssertionError("unexpected")
        ):
            explicit = ai.self_play_game(
                model,
                rng=random.Random(27),
                white_gap="A",
                black_gap="B",
                max_plies=2,
            )
        self.assertEqual(explicit.gaps, ("a", "b"))

        for white_gap, black_gap in (
            ("a", 3),
            (3, "a"),
            (3, None),
            (None, 3),
        ):
            with self.subTest(white_gap=white_gap, black_gap=black_gap):
                with self.assertRaises(ValueError):
                    ai.self_play_game(
                        model,
                        white_gap=white_gap,
                        black_gap=black_gap,
                        max_plies=2,
                    )

        partial_rng = random.Random(31)
        with mock.patch.object(
            ai, "choose_gaps", return_value=("a", "g")
        ) as choose:
            partial = ai.self_play_game(
                model,
                rng=partial_rng,
                white_gap="A",
                max_plies=2,
            )
        self.assertEqual(partial.gaps, ("a", "g"))
        choose.assert_called_once_with(
            model,
            rng=partial_rng,
            epsilon=0.0,
            white_gap="A",
            black_gap=None,
        )

    def test_self_play_validates_limits(self) -> None:
        model = ai.ValueNetwork.create(hidden_dim=4, seed=27)
        for bad in (0, -1, 2.5, float("nan"), float("inf"), True, "2"):
            with self.subTest(limit="max_plies", value=bad):
                with self.assertRaises(ValueError):
                    ai.self_play_game(
                        model,
                        white_gap="a",
                        black_gap="a",
                        max_plies=bad,  # type: ignore[arg-type]
                    )
            with self.subTest(limit="search_depth", value=bad):
                with self.assertRaises(ValueError):
                    ai.self_play_game(
                        model,
                        white_gap="a",
                        black_gap="a",
                        max_plies=2,
                        search_depth=bad,  # type: ignore[arg-type]
                    )
        for bad_lambda in (
            -0.1,
            1.1,
            float("nan"),
            float("inf"),
            True,
            False,
            "0.5",
            None,
            10**400,
            -(10**400),
        ):
            with self.subTest(td_lambda=bad_lambda):
                with self.assertRaises(ValueError):
                    ai.self_play_game(
                        model,
                        white_gap="a",
                        black_gap="a",
                        max_plies=2,
                        td_lambda=bad_lambda,  # type: ignore[arg-type]
                    )
        for bad_penalty in (-0.1, 1.0, 1.5, float("nan"), True, "0.1"):
            with self.subTest(win_delay_penalty=bad_penalty):
                with self.assertRaises(ValueError):
                    ai.self_play_game(
                        model,
                        white_gap="a",
                        black_gap="a",
                        max_plies=2,
                        win_delay_penalty=bad_penalty,  # type: ignore
                    )
                with self.assertRaises(ValueError):
                    ai.choose_move(
                        model,
                        *pr.initial_position("a", "a"),
                        win_delay_penalty=bad_penalty,  # type: ignore
                    )

    def test_make_gap_chooser_works_with_pawnrace(self) -> None:
        model = ai.ValueNetwork.create(seed=28)
        rng = random.Random(29)
        with mock.patch.object(
            ai, "choose_gaps", return_value=("c", "h")
        ) as choose:
            gap_chooser = ai.make_gap_chooser(
                model, rng=rng, epsilon=0.2
            )
            out = io.StringIO()
            pr.play_game(
                "B",
                io.StringIO("ch\n"),
                out,
                chooser=ai.make_chooser(model),
                gap_chooser=gap_chooser,
            )
        choose.assert_called_once_with(
            model,
            rng=rng,
            epsilon=0.2,
            search_depth=ai.DEFAULT_GAP_SEARCH_DEPTH,
        )
        self.assertEqual(out.getvalue(), "CH\n")
        with mock.patch.object(
            ai, "choose_gaps", return_value=("a", "a")
        ) as choose:
            chooser = ai.make_gap_chooser(model, search_depth=3)
            self.assertEqual(chooser(), "aa")
        choose.assert_called_once_with(
            model, rng=None, epsilon=0.0, search_depth=3
        )

    def test_cli_play_passes_gap_chooser(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            ai.ValueNetwork.create(hidden_dim=2, seed=30).save(path)
            for colour in ("W", "B"):
                with self.subTest(colour=colour):
                    with (
                        mock.patch.object(pr, "play_game") as play,
                        mock.patch.object(
                            ai, "choose_gaps", return_value=("c", "h")
                        ),
                    ):
                        code = ai.main(
                            ["play", colour, "--model", str(path)]
                        )
                        self.assertEqual(code, 0)
                        play.assert_called_once()
                        args, kwargs = play.call_args
                        self.assertEqual(args[0], colour)
                        self.assertTrue(callable(kwargs["chooser"]))
                        self.assertEqual(kwargs["gap_chooser"](), "ch")


class SelfPlayAndTrainingTest(unittest.TestCase):
    def test_self_play_game_records_and_labels_moves(self) -> None:
        model = ai.ValueNetwork.create(seed=6)
        game = ai.self_play_game(
            model,
            rng=random.Random(7),
            epsilon=0.5,
            white_gap="A",
            black_gap="A",
        )
        self.assertEqual(game.gaps, ("a", "a"))
        self.assertIsNotNone(game.winner)
        self.assertGreater(len(game.moves), 1)
        self.assertEqual(len(game.moves), len(game.examples))
        self.assertEqual(
            {example.outcome for example in game.examples},
            {0.0, 1.0},
        )

        state = pr.initial_position(*game.gaps)
        turn_white = True
        for move, example in zip(
            game.moves, game.examples, strict=True
        ):
            self.assertIn(move, pr.generate_moves(*state))
            expected = 1.0 if turn_white == game.winner else 0.0
            self.assertEqual(example.outcome, expected)
            self.assertEqual(len(example.features), ai.FEATURE_DIM)
            state = pr.make_child(*state, move)
            turn_white = not turn_white

    def test_self_play_td_lambda_targets(self) -> None:
        model = ai.ValueNetwork.create(seed=81)
        kwargs = {
            "white_gap": "a",
            "black_gap": "h",
            "epsilon": 0.0,
        }
        mc = ai.self_play_game(
            model, rng=random.Random(82), td_lambda=1.0, **kwargs
        )
        half = ai.self_play_game(
            model, rng=random.Random(82), td_lambda=0.5, **kwargs
        )
        td0 = ai.self_play_game(
            model, rng=random.Random(82), td_lambda=0.0, **kwargs
        )
        self.assertEqual(mc.moves, half.moves)
        self.assertEqual(mc.moves, td0.moves)
        count = len(mc.moves)
        self.assertGreater(count, 1)

        expected = [0.0] * count
        expected[-1] = mc.examples[-1].outcome
        for index in range(count - 2, -1, -1):
            next_value = model.predict(mc.examples[index + 1].features)
            expected[index] = (
                0.5 * (1.0 - next_value) + 0.5 * (1.0 - expected[index + 1])
            )
        for example, want in zip(half.examples, expected, strict=True):
            self.assertAlmostEqual(example.outcome, want, places=12)
        for index, example in enumerate(td0.examples[:-1]):
            next_value = model.predict(mc.examples[index + 1].features)
            self.assertAlmostEqual(
                example.outcome, 1.0 - next_value, places=12
            )
        self.assertEqual(
            td0.examples[-1].outcome, mc.examples[-1].outcome
        )
        capped = ai.self_play_game(
            model,
            rng=random.Random(83),
            white_gap="a",
            black_gap="a",
            max_plies=1,
            td_lambda=0.0,
        )
        self.assertEqual(capped.examples[0].outcome, 0.5)

    def test_self_play_td_lambda_matches_n_step_oracle(self) -> None:
        model = ai.ValueNetwork.create(hidden_dim=2, seed=85)

        def first_legal(
            model_arg: ai.ValueNetwork,
            us: int,
            them: int,
            ep: int,
            **kwargs: object,
        ) -> pr.Move:
            return pr.generate_moves(us, them, ep)[0]

        with (
            mock.patch.object(ai, "choose_move", side_effect=first_legal),
            mock.patch.object(
                model, "predict", side_effect=[0.7, 0.2]
            ) as predict,
        ):
            game = ai.self_play_game(
                model,
                rng=random.Random(86),
                white_gap="a",
                black_gap="a",
                max_plies=3,
                td_lambda=0.5,
            )
        self.assertIsNone(game.winner)
        self.assertEqual(len(game.examples), 3)
        self.assertEqual(predict.call_count, 2)
        # Capped tail z=0.5; V(s1)=0.2, V(s2)=0.7.
        expected = [
            0.5 * (1 - 0.2) + 0.5 * 0.5 * 0.7 + 0.25 * 0.5,
            0.5 * (1 - 0.7) + 0.5 * 0.5,
            0.5,
        ]
        for example, want in zip(game.examples, expected, strict=True):
            self.assertAlmostEqual(example.outcome, want, places=12)

    def test_self_play_cap_and_validation(self) -> None:
        model = ai.ValueNetwork.create(seed=8)
        game = ai.self_play_game(
            model,
            rng=random.Random(9),
            white_gap="a",
            black_gap="a",
            max_plies=1,
        )
        self.assertIsNone(game.winner)
        self.assertEqual(len(game.examples), 1)
        self.assertEqual(game.examples[0].outcome, 0.5)
        with self.assertRaises(ValueError):
            ai.self_play_game(model, epsilon=2.0)
        with self.assertRaises(ValueError):
            ai.self_play_game(model, max_plies=0)

    def test_fit_learns_simple_labels(self) -> None:
        model = ai.ValueNetwork.create(hidden_dim=4, seed=10)
        first_state = pr.initial_position("a", "a")
        second_state = pr.initial_position("h", "h")
        win_features = ai.position_features(*first_state)
        lose_features = ai.position_features(*second_state)
        examples = [
            ai.TrainingExample(win_features, 1.0),
            ai.TrainingExample(lose_features, 0.0),
        ]
        before = (
            model.predict(win_features) - 1.0
        ) ** 2 + model.predict(lose_features) ** 2
        loss = ai.fit(
            model,
            examples,
            epochs=50,
            batch_size=2,
            learning_rate=0.1,
            rng=random.Random(11),
        )
        after = (
            model.predict(win_features) - 1.0
        ) ** 2 + model.predict(lose_features) ** 2
        self.assertTrue(math.isfinite(loss))
        self.assertLess(after, before)
        self.assertGreater(model.predict(win_features), 0.5)
        self.assertLess(model.predict(lose_features), 0.5)

    def test_fit_adam_optimizer_learns_simple_labels(self) -> None:
        model = ai.ValueNetwork.create(hidden_dim=4, seed=25)
        win_features = ai.position_features(*pr.initial_position("a", "a"))
        lose_features = ai.position_features(*pr.initial_position("h", "h"))
        examples = [
            ai.TrainingExample(win_features, 1.0),
            ai.TrainingExample(lose_features, 0.0),
        ]
        optimizer = ai._AdamOptimizer(model)
        before = (
            model.predict(win_features) - 1.0
        ) ** 2 + model.predict(lose_features) ** 2
        loss = ai.fit(
            model,
            examples,
            epochs=20,
            batch_size=2,
            learning_rate=0.05,
            rng=random.Random(26),
            optimizer=optimizer,
        )
        after = (
            model.predict(win_features) - 1.0
        ) ** 2 + model.predict(lose_features) ** 2
        self.assertTrue(math.isfinite(loss))
        self.assertLess(after, before)
        self.assertGreater(model.predict(win_features), 0.5)
        self.assertLess(model.predict(lose_features), 0.5)
        self.assertEqual(optimizer.steps, 20)

    def test_batch_gradients_match_finite_differences(self) -> None:
        def batch_loss(network: ai.ValueNetwork, batch) -> float:
            total = 0.0
            for example in batch:
                _, logit = network._forward(example.features)
                probability = ai._sigmoid(logit)
                clamped = min(max(probability, 1e-12), 1.0 - 1e-12)
                total -= (
                    example.outcome * math.log(clamped)
                    + (1.0 - example.outcome) * math.log(1.0 - clamped)
                )
            return total / len(batch)

        rng = random.Random(101)
        batch = [
            ai.TrainingExample(
                tuple(rng.random() for _ in range(ai.FEATURE_DIM)),
                rng.random(),
            )
            for _ in range(4)
        ]
        base = ai.ValueNetwork.create(hidden_dim=3, seed=102)
        sgd_after = ai.ValueNetwork.from_dict(base.to_dict())
        lr = 0.5
        l2 = 0.05
        loss = ai.fit(
            sgd_after,
            batch,
            epochs=1,
            batch_size=len(batch),
            learning_rate=lr,
            l2=l2,
            rng=random.Random(103),
        )
        self.assertTrue(math.isfinite(loss))
        probe = ai.ValueNetwork.from_dict(base.to_dict())
        eps = 1e-6

        def numeric(setter, original: float) -> float:
            setter(original + eps)
            plus = batch_loss(probe, batch)
            setter(original - eps)
            minus = batch_loss(probe, batch)
            setter(original)
            return (plus - minus) / (2 * eps)

        checks = [
            (
                (base.output_bias - sgd_after.output_bias) / lr,
                numeric(
                    lambda value: setattr(probe, "output_bias", value),
                    base.output_bias,
                ),
            )
        ]
        for j in range(base.hidden_dim):
            checks.append(
                (
                    (base.output_weights[j] - sgd_after.output_weights[j])
                    / lr
                    - l2 * base.output_weights[j],
                    numeric(
                        lambda value, j=j: (
                            probe.output_weights.__setitem__(j, value)
                        ),
                        base.output_weights[j],
                    ),
                )
            )
            checks.append(
                (
                    (base.hidden_bias[j] - sgd_after.hidden_bias[j]) / lr,
                    numeric(
                        lambda value, j=j: (
                            probe.hidden_bias.__setitem__(j, value)
                        ),
                        base.hidden_bias[j],
                    ),
                )
            )
            for i in (0, 17, ai.FEATURE_DIM - 1):
                checks.append(
                    (
                        (
                            base.hidden_weights[j][i]
                            - sgd_after.hidden_weights[j][i]
                        )
                        / lr
                        - l2 * base.hidden_weights[j][i],
                        numeric(
                            lambda value, j=j, i=i: (
                                probe.hidden_weights[j].__setitem__(i, value)
                            ),
                            base.hidden_weights[j][i],
                        ),
                    )
                )
        for implied, expected in checks:
            self.assertAlmostEqual(implied, expected, places=6)

        adam_before = ai.ValueNetwork.from_dict(base.to_dict())
        adam_after = ai.ValueNetwork.from_dict(base.to_dict())
        optimizer = ai._AdamOptimizer(adam_after)
        ai.fit(
            adam_after,
            batch,
            epochs=1,
            batch_size=len(batch),
            learning_rate=0.01,
            l2=0.0,
            rng=random.Random(104),
            optimizer=optimizer,
        )
        self.assertEqual(optimizer.steps, 1)
        # Adam's first step moves each parameter in the descent direction.
        sgd_bias_delta = sgd_after.output_bias - base.output_bias
        adam_bias_delta = adam_after.output_bias - base.output_bias
        if abs(sgd_bias_delta) > 1e-12:
            self.assertGreater(adam_bias_delta * sgd_bias_delta, 0.0)
            self.assertAlmostEqual(abs(adam_bias_delta), 0.01, places=5)
        else:
            self.assertEqual(adam_bias_delta, 0.0)
        for j in range(base.hidden_dim):
            sgd_delta = sgd_after.output_weights[j] - base.output_weights[j]
            adam_delta = (
                adam_after.output_weights[j] - base.output_weights[j]
            )
            if abs(sgd_delta) > 1e-12:
                self.assertGreater(adam_delta * sgd_delta, 0.0)
            sgd_hidden = (
                sgd_after.hidden_weights[j][0]
                - base.hidden_weights[j][0]
            )
            adam_hidden = (
                adam_after.hidden_weights[j][0]
                - base.hidden_weights[j][0]
            )
            if abs(sgd_hidden) > 1e-12:
                self.assertGreater(adam_hidden * sgd_hidden, 0.0)
        ai.fit(
            adam_after,
            batch,
            epochs=1,
            batch_size=len(batch),
            learning_rate=0.01,
            l2=0.0,
            rng=random.Random(105),
            optimizer=optimizer,
        )
        self.assertEqual(optimizer.steps, 2)

    def test_fit_validates_before_empty_examples(self) -> None:
        model = ai.ValueNetwork.create(hidden_dim=2, seed=17)
        for kwargs in (
            {"epochs": 0},
            {"batch_size": 0},
            {"learning_rate": 0.0},
            {"learning_rate": float("nan")},
            {"learning_rate": float("inf")},
            {"l2": -1.0},
            {"l2": float("nan")},
            {"l2": float("inf")},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    ai.fit(model, [], **kwargs)

    def test_fit_l2_does_not_scale_with_batch_size(self) -> None:
        base = ai.ValueNetwork.create(hidden_dim=1, seed=5)
        features = ai.position_features(*pr.initial_position("a", "a"))
        outcome = base.predict(features)  # zero data gradient (p - y == 0)
        lr, l2 = 0.1, 0.01
        original = base.output_weights[0]
        adam_weights = []
        adam_dicts = []
        for count in (1, 3):
            examples = [ai.TrainingExample(features, outcome)] * count
            sgd = ai.ValueNetwork.from_dict(base.to_dict())
            ai.fit(
                sgd,
                examples,
                epochs=1,
                batch_size=count,
                learning_rate=lr,
                l2=l2,
                rng=random.Random(0),
            )
            self.assertAlmostEqual(
                (original - sgd.output_weights[0]) / original,
                lr * l2,
                places=12,
            )
            adam = ai.ValueNetwork.from_dict(base.to_dict())
            ai.fit(
                adam,
                examples,
                epochs=1,
                batch_size=count,
                learning_rate=lr,
                l2=l2,
                rng=random.Random(0),
                optimizer=ai._AdamOptimizer(adam),
            )
            self.assertLess(adam.output_weights[0], original)
            self.assertAlmostEqual(
                (original - adam.output_weights[0]) / original,
                lr * l2,
                delta=1e-12,
            )
            adam_weights.append(adam.output_weights[0])
            adam_dicts.append(adam.to_dict())
        self.assertEqual(adam_weights[0], adam_weights[1])
        self.assertEqual(adam_dicts[0], adam_dicts[1])

    def test_adamw_decouples_weight_decay(self) -> None:
        base = ai.ValueNetwork.create(hidden_dim=3, seed=7)
        rng = random.Random(8)
        batch = [
            ai.TrainingExample(
                tuple(rng.random() for _ in range(ai.FEATURE_DIM)),
                rng.random(),
            )
            for _ in range(4)
        ]
        lr = 0.02
        l2 = 0.3
        no_decay = ai.ValueNetwork.from_dict(base.to_dict())
        ai.fit(
            no_decay,
            batch,
            epochs=1,
            batch_size=len(batch),
            learning_rate=lr,
            l2=0.0,
            rng=random.Random(9),
            optimizer=ai._AdamOptimizer(no_decay),
        )
        decayed = ai.ValueNetwork.from_dict(base.to_dict())
        ai.fit(
            decayed,
            batch,
            epochs=1,
            batch_size=len(batch),
            learning_rate=lr,
            l2=l2,
            rng=random.Random(9),
            optimizer=ai._AdamOptimizer(decayed),
        )
        expected_output = (
            no_decay.output_weights[0]
            - base.output_weights[0] * lr * l2
        )
        self.assertAlmostEqual(
            decayed.output_weights[0], expected_output, places=12
        )
        expected_hidden = (
            no_decay.hidden_weights[0][0]
            - base.hidden_weights[0][0] * lr * l2
        )
        self.assertAlmostEqual(
            decayed.hidden_weights[0][0], expected_hidden, places=12
        )
        # Biases are not decayed by AdamW.
        self.assertEqual(decayed.output_bias, no_decay.output_bias)
        self.assertEqual(decayed.hidden_bias, no_decay.hidden_bias)

    def test_fit_rejects_optimizer_with_wrong_dimensions(self) -> None:
        features = ai.position_features(*pr.initial_position("a", "a"))
        examples = [ai.TrainingExample(features, 1.0)]
        mismatches = [
            ai.ValueNetwork.create(input_dim=45, hidden_dim=4, seed=51),
            ai.ValueNetwork.create(hidden_dim=2, seed=52),
        ]
        for other in mismatches:
            model = ai.ValueNetwork.create(hidden_dim=4, seed=50)
            before = model.to_dict()
            optimizer = ai._AdamOptimizer(other)
            with self.assertRaises(ValueError):
                ai.fit(
                    model,
                    examples,
                    epochs=1,
                    batch_size=1,
                    optimizer=optimizer,
                )
            self.assertEqual(model.to_dict(), before)
            self.assertEqual(optimizer.steps, 0)

    def test_fit_rejects_non_finite_data_without_mutating(self) -> None:
        model = ai.ValueNetwork.create(hidden_dim=2, seed=20)
        features = ai.position_features(*pr.initial_position("a", "a"))
        valid = ai.TrainingExample(features, 1.0)
        before = model.to_dict()
        bad_cases = (
            [ai.TrainingExample(features, float("nan"))],
            [ai.TrainingExample(features, 1.5)],
            [ai.TrainingExample((float("nan"),) + features[1:], 1.0)],
            [ai.TrainingExample(features[:-1], 1.0)],
        )
        for bad_examples in bad_cases:
            with self.subTest(bad_examples=bad_examples):
                with self.assertRaises(ValueError):
                    ai.fit(
                        model,
                        bad_examples,
                        epochs=1,
                        batch_size=1,
                        learning_rate=0.1,
                        rng=random.Random(21),
                    )
                self.assertEqual(model.to_dict(), before)
        for kwargs in (
            {"learning_rate": float("nan")},
            {"learning_rate": float("inf")},
            {"l2": float("nan")},
            {"l2": float("inf")},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    ai.fit(
                        model,
                        [valid],
                        epochs=1,
                        batch_size=1,
                        **kwargs,
                    )
                self.assertEqual(model.to_dict(), before)

    def test_train_runs_self_play_and_saves_model(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trained.json"
            model, history = ai.train(
                generations=2,
                games_per_generation=3,
                epochs=1,
                hidden_dim=6,
                seed=12,
                model_path=path,
            )
            self.assertTrue(path.exists())
            self.assertLess(path.stat().st_size, 1_000_000)
            loaded = ai.ValueNetwork.load(path)
        self.assertEqual(len(history), 2)
        self.assertEqual([stat.generation for stat in history], [1, 2])
        for stat in history:
            self.assertEqual(stat.games, 3)
            self.assertGreater(stat.examples, 0)
            self.assertTrue(math.isfinite(stat.loss))
            self.assertEqual(
                stat.white_wins + stat.black_wins + stat.draws, 3
            )
            self.assertGreaterEqual(stat.epsilon, 0.05)
            self.assertLessEqual(stat.epsilon, 0.35)
        self.assertEqual(loaded.hidden_dim, 6)
        us, them, ep = pr.initial_position("a", "a")
        prediction = ai.evaluate_position(model, us, them, ep)
        self.assertGreaterEqual(prediction, 0.0)
        self.assertLessEqual(prediction, 1.0)

    def test_train_verbose_shows_generation_progress_bar(self) -> None:
        out = _TtyBuffer()
        with _terminal(80), contextlib.redirect_stdout(out):
            ai.train(
                generations=3,
                games_per_generation=1,
                epochs=1,
                hidden_dim=4,
                seed=32,
                verbose=True,
            )
        text = out.getvalue()
        # One final newline: every frame is drawn in place on the same line.
        self.assertEqual(text.count("\n"), 1)
        self.assertTrue(text.endswith("\n"))
        frames = [frame for frame in text[:-1].split("\r") if frame]
        self.assertEqual(len(frames), 3)
        self.assertTrue(
            all(len(frame) == ai._PROGRESS_LINE_WIDTH for frame in frames)
        )
        self.assertIn("[" + "█" * 6 + "░" * 14 + "]", frames[0])
        self.assertIn("[" + "█" * 13 + "░" * 7 + "]", frames[1])
        self.assertIn("[" + "█" * 20 + "]", frames[2])
        self.assertNotIn("░", frames[2])
        self.assertIn("1/3", frames[0])
        self.assertIn("3/3", frames[-1])
        self.assertIn("100.0%", frames[-1])
        self.assertRegex(frames[-1], r"loss=\s*\d+\.\d{4} ")
        self.assertIn("eps=0.35", frames[0])
        self.assertIn("eps=0.10", frames[-1])
        self.assertRegex(frames[-1].strip(), r"\d+:\d{2}<\d+:\d{2}$")

    def test_progress_bar_fits_narrow_terminal(self) -> None:
        out = _TtyBuffer()
        with _terminal(50), contextlib.redirect_stdout(out):
            ai.train(
                generations=2,
                games_per_generation=1,
                epochs=1,
                hidden_dim=4,
                seed=33,
                verbose=True,
            )
        frames = [frame for frame in out.getvalue()[:-1].split("\r") if frame]
        self.assertEqual(len(frames), 2)
        self.assertTrue(all(len(frame) == 49 for frame in frames))
        self.assertIn("1/2", frames[0])
        self.assertIn("2/2", frames[1])

    def test_train_verbose_non_tty_prints_line_per_generation(self) -> None:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            ai.train(
                generations=2,
                games_per_generation=1,
                epochs=1,
                hidden_dim=4,
                seed=34,
                verbose=True,
            )
        text = out.getvalue()
        self.assertEqual(text.count("\n"), 2)
        self.assertNotIn("\r", text)
        lines = text.splitlines()
        self.assertEqual(len(lines), 2)
        self.assertTrue(lines[0].startswith("gen 1/2: examples="))
        self.assertTrue(lines[1].startswith("gen 2/2: examples="))
        self.assertRegex(lines[0], r"loss=\d+\.\d{4} W/B/D=\d+/\d+/\d+")
        self.assertIn("epsilon=0.35", lines[0])

    def test_train_verbose_false_is_silent(self) -> None:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            ai.train(
                generations=1,
                games_per_generation=1,
                epochs=1,
                hidden_dim=4,
                seed=35,
                verbose=False,
            )
        self.assertEqual(out.getvalue(), "")

    def test_progress_bar_falls_back_to_ascii_characters(self) -> None:
        out = _AsciiTtyBuffer()
        with _terminal(80), contextlib.redirect_stdout(out):
            ai.train(
                generations=1,
                games_per_generation=1,
                epochs=1,
                hidden_dim=4,
                seed=36,
                verbose=True,
            )
        text = out.getvalue()
        self.assertNotIn("█", text)
        self.assertNotIn("░", text)
        self.assertIn("[" + "#" * 20 + "]", text)
        self.assertEqual(ai._progress_chars(_PlainTtyBuffer()), ("#", "-"))
        self.assertEqual(ai._progress_chars(_TtyBuffer()), ("█", "░"))

    def test_train_progress_bar_closes_line_on_error(self) -> None:
        real_fit = ai.fit
        calls = 0

        def failing_fit(*args: object, **kwargs: object) -> float:
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("boom")
            return real_fit(*args, **kwargs)

        out = _TtyBuffer()
        with _terminal(80), contextlib.redirect_stdout(out):
            with mock.patch.object(ai, "fit", side_effect=failing_fit):
                with self.assertRaises(RuntimeError):
                    ai.train(
                        generations=2,
                        games_per_generation=1,
                        epochs=1,
                        hidden_dim=4,
                        seed=37,
                        verbose=True,
                    )
        text = out.getvalue()
        # Only the first generation completed before the error.
        self.assertEqual(text.count("\r"), 1)
        self.assertEqual(text.count("\n"), 1)
        self.assertTrue(text.endswith("\n"))
        self.assertIn("1/2", text)

        early_out = _TtyBuffer()
        with _terminal(80), contextlib.redirect_stdout(early_out):
            with mock.patch.object(
                ai, "fit", side_effect=RuntimeError("boom")
            ):
                with self.assertRaises(RuntimeError):
                    ai.train(
                        generations=2,
                        games_per_generation=1,
                        epochs=1,
                        hidden_dim=4,
                        seed=38,
                        verbose=True,
                    )
        # No frame was drawn, so no stray blank line is emitted.
        self.assertEqual(early_out.getvalue(), "")

    def test_format_duration_boundaries(self) -> None:
        cases = (
            (0.0, "0:00"),
            (-1.0, "0:00"),
            (59.999, "0:59"),
            (60.0, "1:00"),
            (3599.0, "59:59"),
            (3600.0, "1:00:00"),
            (86399.0, "23:59:59"),
        )
        for seconds, expected in cases:
            with self.subTest(seconds=seconds):
                self.assertEqual(ai._format_duration(seconds), expected)

    def test_render_progress_bar_rejects_non_positive_total(self) -> None:
        stats = ai.GenerationStats(
            generation=1,
            games=1,
            examples=1,
            loss=0.5,
            epsilon=0.1,
            white_wins=1,
            black_wins=0,
            draws=0,
        )
        with self.assertRaises(ValueError):
            ai._render_progress_bar(stats, 0, 0.0, 0.0)
        with self.assertRaises(ValueError):
            ai._render_progress_bar(stats, 1, 0.0, 0.0, width=-1)

    def test_train_validation(self) -> None:
        with self.assertRaises(ValueError):
            ai.train(generations=0)
        with self.assertRaises(ValueError):
            ai.train(games_per_generation=0)
        with self.assertRaises(ValueError):
            ai.train(epochs=0)
        with self.assertRaises(ValueError):
            ai.train(epsilon_start=0.1, epsilon_end=0.2)
        with self.assertRaises(ValueError):
            ai.train(learning_rate=0.0)
        with self.assertRaises(ValueError):
            ai.train(learning_rate=float("nan"))
        with self.assertRaises(ValueError):
            ai.train(learning_rate=float("inf"))
        with self.assertRaises(ValueError):
            ai.train(l2=float("nan"))
        with self.assertRaises(ValueError):
            ai.train(l2=float("inf"))
        with self.assertRaises(ValueError):
            ai.train(replay_size=0)
        with self.assertRaises(ValueError):
            ai.train(replay_sample=0)
        with self.assertRaises(ValueError):
            ai.train(optimizer="rmsprop")
        with self.assertRaises(ValueError):
            ai.train(hidden_dim=0)
        with self.assertRaises(ValueError):
            ai.train(epsilon_end=-0.1)
        with self.assertRaises(ValueError):
            ai.train(epsilon_start=1.1)
        for bad_lambda in (
            -0.1,
            1.1,
            float("nan"),
            float("inf"),
            True,
            "0.5",
            None,
            10**400,
            -(10**400),
        ):
            with self.subTest(td_lambda=bad_lambda):
                with self.assertRaises(ValueError):
                    ai.train(td_lambda=bad_lambda)  # type: ignore[arg-type]
        for bad_penalty in (-0.1, 1.0, float("nan"), True):
            with self.subTest(win_delay_penalty=bad_penalty):
                with self.assertRaises(ValueError):
                    ai.train(
                        win_delay_penalty=bad_penalty  # type: ignore[arg-type]
                    )
        with self.assertRaises(ValueError):
            ai.train(checkpoint_every=-1)
        wrong_model = ai.ValueNetwork.create(input_dim=45, hidden_dim=3)
        with self.assertRaises(ValueError):
            ai.train(model=wrong_model)
        with tempfile.TemporaryDirectory() as directory:
            unused = Path(directory) / "checkpoints"
            with self.assertRaises(ValueError):
                ai.train(checkpoint_dir=unused, checkpoint_every=0)
            self.assertFalse(unused.exists())
            with self.assertRaises(ValueError):
                ai.train(
                    model=wrong_model,
                    checkpoint_dir=unused,
                    checkpoint_every=1,
                )
            self.assertFalse(unused.exists())

    def test_train_saves_periodic_checkpoints(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            checkpoint_dir = Path(directory) / "checkpoints"
            final_path = Path(directory) / "final.json"
            model, _ = ai.train(
                generations=5,
                games_per_generation=1,
                epochs=1,
                hidden_dim=4,
                seed=40,
                model_path=final_path,
                checkpoint_dir=checkpoint_dir,
                checkpoint_every=2,
            )
            names = sorted(path.name for path in checkpoint_dir.iterdir())
            self.assertEqual(
                names,
                ["model_gen000002.json", "model_gen000004.json"],
            )
            for name in names:
                loaded = ai.ValueNetwork.load(checkpoint_dir / name)
                self.assertEqual(loaded.input_dim, ai.FEATURE_DIM)
            self.assertTrue(final_path.exists())
            self.assertEqual(
                ai.ValueNetwork.load(final_path).to_dict(), model.to_dict()
            )

    def test_train_accepts_model_and_trims_replay_buffer(self) -> None:
        model = ai.ValueNetwork.create(hidden_dim=3, seed=41)
        with mock.patch.object(ai, "fit", wraps=ai.fit) as fit_mock:
            trained, history = ai.train(
                model=model,
                generations=3,
                games_per_generation=2,
                epochs=1,
                hidden_dim=0,
                replay_size=5,
                replay_sample=5000,
                seed=42,
            )
        self.assertIs(trained, model)
        self.assertEqual(model.hidden_dim, 3)
        self.assertEqual(len(history), 3)
        self.assertTrue(all(stat.examples > 0 for stat in history))
        samples = [call.args[1] for call in fit_mock.call_args_list]
        self.assertEqual(len(samples), 3)
        self.assertTrue(all(len(sample) <= 5 for sample in samples))
        self.assertEqual(len(samples[-1]), 5)
        self.assertIsInstance(
            fit_mock.call_args_list[0].kwargs["optimizer"],
            ai._AdamOptimizer,
        )
        self.assertGreaterEqual(len(samples[0]), 5)

    def test_train_accepts_sgd_without_mirror(self) -> None:
        def fail_mirror(features: ai.Features) -> ai.Features:
            raise AssertionError("mirror augmentation should be disabled")

        with (
            mock.patch.object(ai, "_mirror_features", side_effect=fail_mirror),
            mock.patch.object(ai, "fit", wraps=ai.fit) as fit_mock,
        ):
            model, history = ai.train(
                generations=2,
                games_per_generation=2,
                epochs=1,
                hidden_dim=4,
                optimizer="sgd",
                mirror=False,
                replay_size=50,
                replay_sample=10,
                seed=39,
            )
        self.assertEqual(len(history), 2)
        self.assertEqual(model.hidden_dim, 4)
        self.assertGreater(history[0].examples, 0)
        samples = [call.args[1] for call in fit_mock.call_args_list]
        self.assertTrue(all(len(sample) <= 10 for sample in samples))
        self.assertTrue(
            all(
                call.kwargs["optimizer"] is None
                for call in fit_mock.call_args_list
            )
        )

    def test_train_passes_td_lambda_to_self_play(self) -> None:
        with mock.patch.object(
            ai, "self_play_game", wraps=ai.self_play_game
        ) as spy:
            ai.train(
                generations=1,
                games_per_generation=1,
                epochs=1,
                hidden_dim=4,
                seed=84,
                td_lambda=0.5,
            )
        self.assertTrue(spy.call_args_list)
        for call in spy.call_args_list:
            self.assertEqual(call.kwargs["td_lambda"], 0.5)

    def test_train_mirror_doubles_fresh_examples(self) -> None:
        with mock.patch.object(ai, "fit", wraps=ai.fit) as fit_mock:
            _, history = ai.train(
                generations=1,
                games_per_generation=2,
                epochs=1,
                hidden_dim=4,
                replay_size=1000,
                replay_sample=1000,
                seed=46,
            )
        sampled = fit_mock.call_args.args[1]
        self.assertEqual(len(sampled), 2 * history[0].examples)

    def test_make_chooser_works_with_pawnrace(self) -> None:
        model = ai.ValueNetwork.create(seed=13)
        chooser = ai.make_chooser(model, rng=random.Random(14))
        out = io.StringIO()
        pr.play_game("W", io.StringIO("aa\n"), out, chooser=chooser)
        lines = out.getvalue().splitlines()
        self.assertEqual(len(lines), 1)
        us, them, ep = pr.initial_position("a", "a")
        move = pr.parse_move(us, them, ep, lines[0], by_white=True)
        self.assertIsNotNone(move)
        if move is not None:
            self.assertIn(move, pr.generate_moves(us, them, ep))

    def test_cli_train_saves_model(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cli_model.json"
            checkpoints = Path(directory) / "checkpoints"
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = ai.main(
                    [
                        "train",
                        "--generations",
                        "1",
                        "--games",
                        "1",
                        "--epochs",
                        "1",
                        "--hidden-dim",
                        "4",
                        "--seed",
                        "15",
                        "--checkpoint-dir",
                        str(checkpoints),
                        "--checkpoint-every",
                        "1",
                        "--model",
                        str(path),
                    ]
                )
            self.assertEqual(code, 0)
            self.assertTrue(path.exists())
            self.assertTrue(
                (checkpoints / "model_gen000001.json").exists()
            )
            text = out.getvalue()
            self.assertTrue(text.startswith("gen 1/1: "))
            self.assertIn("\nsaved ", text)
            self.assertNotIn("\r", text)

    def test_documented_defaults(self) -> None:
        def default(func: object, name: str) -> object:
            signature = inspect.signature(func)  # type: ignore[arg-type]
            return signature.parameters[name].default

        self.assertEqual(ai.DEFAULT_SEARCH_DEPTH, 6)
        self.assertEqual(ai.DEFAULT_GAP_SEARCH_DEPTH, 2)
        self.assertEqual(default(ai.choose_move, "search_depth"), 6)
        self.assertEqual(default(ai.score_gap_pair, "search_depth"), 1)
        self.assertEqual(default(ai.score_gap_pairs, "search_depth"), 1)
        self.assertEqual(default(ai.choose_gaps, "search_depth"), 1)
        self.assertEqual(
            default(ai.make_gap_chooser, "search_depth"), 2
        )
        self.assertEqual(default(ai.self_play_game, "td_lambda"), 1.0)
        self.assertEqual(default(ai.choose_move, "win_delay_penalty"), 0.02)
        self.assertEqual(default(ai.train, "td_lambda"), 0.9)
        self.assertEqual(
            default(ai.train, "win_delay_penalty"), 0.02
        )

    def test_cli_train_forwards_td_lambda(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            model = ai.ValueNetwork.create(hidden_dim=2, seed=87)

            def fake_train(**kwargs: object) -> tuple[ai.ValueNetwork, list]:
                model.save(kwargs["model_path"])  # type: ignore[arg-type]
                return model, []

            out = io.StringIO()
            with (
                mock.patch.object(
                    ai, "train", side_effect=fake_train
                ) as train,
                contextlib.redirect_stdout(out),
            ):
                code = ai.main(
                    [
                        "train",
                        "--generations",
                        "1",
                        "--games",
                        "1",
                        "--td-lambda",
                        "0.5",
                        "--model",
                        str(path),
                    ]
                )
            self.assertEqual(code, 0)
            self.assertEqual(train.call_args.kwargs["td_lambda"], 0.5)
            self.assertTrue(path.exists())

    def test_cli_train_invalid_td_lambda_returns_1(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                code = ai.main(
                    [
                        "train",
                        "--generations",
                        "1",
                        "--games",
                        "1",
                        "--td-lambda",
                        "1.5",
                        "--model",
                        str(path),
                    ]
                )
            self.assertEqual(code, 1)
            self.assertIn("ai:", err.getvalue())
            self.assertFalse(path.exists())

    def test_cli_train_invalid_args_returns_1(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                code = ai.main(
                    [
                        "train",
                        "--generations",
                        "0",
                        "--model",
                        str(path),
                    ]
                )
            self.assertEqual(code, 1)
            self.assertIn("ai:", err.getvalue())
            self.assertFalse(path.exists())

    def test_cli_train_non_finite_lr_returns_1(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nan.json"
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                code = ai.main(
                    [
                        "train",
                        "--generations",
                        "1",
                        "--games",
                        "1",
                        "--epochs",
                        "1",
                        "--hidden-dim",
                        "4",
                        "--learning-rate",
                        "nan",
                        "--model",
                        str(path),
                    ]
                )
            self.assertEqual(code, 1)
            self.assertIn("ai:", err.getvalue())
            self.assertFalse(path.exists())

    def test_cli_train_unwritable_path_returns_1(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "missing" / "model.json"
            out = io.StringIO()
            err = io.StringIO()
            with (
                contextlib.redirect_stdout(out),
                contextlib.redirect_stderr(err),
            ):
                code = ai.main(
                    [
                        "train",
                        "--generations",
                        "1",
                        "--games",
                        "1",
                        "--epochs",
                        "1",
                        "--hidden-dim",
                        "4",
                        "--model",
                        str(path),
                    ]
                )
            self.assertEqual(code, 1)
            self.assertIn("ai:", err.getvalue())

    def test_cli_play_missing_model_returns_1(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing.json"
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                code = ai.main(["play", "W", "--model", str(missing)])
            self.assertEqual(code, 1)
            self.assertIn("ai:", err.getvalue())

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
