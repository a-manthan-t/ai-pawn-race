"""Tests for Pawn Race self-play training in ``train.py``."""

from __future__ import annotations

import contextlib
import inspect
import io
import math
import os
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import ai
import pawnrace as pr
import train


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
        train.shutil,
        "get_terminal_size",
        return_value=os.terminal_size((width, 24)),
    )


class SelfPlayAndTrainingTest(unittest.TestCase):
    def test_mirror_features_is_involution_and_matches_mirrored_gaps(
        self,
    ) -> None:
        state = pr.initial_position("a", "c")
        features = ai.position_features(*state)
        mirrored = train._mirror_features(features)
        self.assertEqual(len(mirrored), ai.FEATURE_DIM)
        self.assertEqual(train._mirror_features(mirrored), features)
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
                expected = train._mirror_features(
                    ai.position_features(us, them, ep)
                )
                reflected = ai.position_features(
                    mirror_bits(us), mirror_bits(them), mirror_bits(ep)
                )
                for got, want in zip(expected, reflected, strict=True):
                    self.assertAlmostEqual(got, want, delta=1e-12)
                checked += 1
        self.assertGreater(checked, 50)

    def test_self_play_uses_black_gap_choice(self) -> None:
        model = ai.ValueNetwork.create(seed=26)
        rng = random.Random(27)
        with mock.patch.object(
            ai, "choose_gaps", return_value=("f", "g")
        ) as choose:
            game = train.self_play_game(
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
            explicit = train.self_play_game(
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
                    train.self_play_game(
                        model,
                        white_gap=white_gap,
                        black_gap=black_gap,
                        max_plies=2,
                    )

        partial_rng = random.Random(31)
        with mock.patch.object(
            ai, "choose_gaps", return_value=("a", "g")
        ) as choose:
            partial = train.self_play_game(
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
                    train.self_play_game(
                        model,
                        white_gap="a",
                        black_gap="a",
                        max_plies=bad,  # type: ignore[arg-type]
                    )
            with self.subTest(limit="search_depth", value=bad):
                with self.assertRaises(ValueError):
                    train.self_play_game(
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
                    train.self_play_game(
                        model,
                        white_gap="a",
                        black_gap="a",
                        max_plies=2,
                        td_lambda=bad_lambda,  # type: ignore[arg-type]
                    )
        for bad_penalty in (-0.1, 1.0, 1.5, float("nan"), True, "0.1"):
            with self.subTest(win_delay_penalty=bad_penalty):
                with self.assertRaises(ValueError):
                    train.self_play_game(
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

    def test_self_play_game_records_and_labels_moves(self) -> None:
        model = ai.ValueNetwork.create(seed=6)
        game = train.self_play_game(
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
        mc = train.self_play_game(
            model, rng=random.Random(82), td_lambda=1.0, **kwargs
        )
        half = train.self_play_game(
            model, rng=random.Random(82), td_lambda=0.5, **kwargs
        )
        td0 = train.self_play_game(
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
        capped = train.self_play_game(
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
            game = train.self_play_game(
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

    def test_self_play_no_legal_move_draw(self) -> None:
        model = ai.ValueNetwork.create(seed=12)
        moves = [
            "g4", "d5", "a4", "c5", "f4", "g6", "a5", "g5",
            "fxg5", "d4", "b3", "e6", "h4", "e5", "h5", "e4",
            "h6", "e3", "g6", "fxg6", "g5", "c4", "bxc4", "d3",
            "cxd3", "b5", "cxb5",
        ]
        turn = {"white": True}

        def scripted(
            model_arg: ai.ValueNetwork,
            us: int,
            them: int,
            ep: int,
            **kwargs: object,
        ) -> pr.Move:
            san = moves[len(played)]
            move = pr.parse_move(
                us, them, ep, san, by_white=turn["white"]
            )
            self.assertIsNotNone(move, san)
            if move is None:
                self.fail(san)
            played.append(move)
            turn["white"] = not turn["white"]
            return move

        played: list[pr.Move] = []
        with mock.patch.object(ai, "choose_move", side_effect=scripted):
            game = train.self_play_game(
                model,
                rng=random.Random(13),
                white_gap="d",
                black_gap="a",
            )
        self.assertIsNone(game.winner)
        self.assertEqual(len(game.moves), len(moves))
        self.assertEqual(len(game.examples), len(moves))
        self.assertTrue(
            all(example.outcome == 0.5 for example in game.examples)
        )

    def test_self_play_cap_and_validation(self) -> None:
        model = ai.ValueNetwork.create(seed=8)
        game = train.self_play_game(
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
            train.self_play_game(model, epsilon=2.0)
        with self.assertRaises(ValueError):
            train.self_play_game(model, max_plies=0)

    def test_fit_learns_simple_labels(self) -> None:
        model = ai.ValueNetwork.create(hidden_dim=4, seed=10)
        first_state = pr.initial_position("a", "a")
        second_state = pr.initial_position("h", "h")
        win_features = ai.position_features(*first_state)
        lose_features = ai.position_features(*second_state)
        examples = [
            train.TrainingExample(win_features, 1.0),
            train.TrainingExample(lose_features, 0.0),
        ]
        before = (
            model.predict(win_features) - 1.0
        ) ** 2 + model.predict(lose_features) ** 2
        loss = train.fit(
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
            train.TrainingExample(win_features, 1.0),
            train.TrainingExample(lose_features, 0.0),
        ]
        optimizer = train._AdamOptimizer(model)
        before = (
            model.predict(win_features) - 1.0
        ) ** 2 + model.predict(lose_features) ** 2
        loss = train.fit(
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
            train.TrainingExample(
                tuple(rng.random() for _ in range(ai.FEATURE_DIM)),
                rng.random(),
            )
            for _ in range(4)
        ]
        base = ai.ValueNetwork.create(hidden_dim=3, seed=102)
        sgd_after = ai.ValueNetwork.from_dict(base.to_dict())
        lr = 0.5
        l2 = 0.05
        loss = train.fit(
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
            checks.append(
                (
                    (
                        base.hidden2_bias[j]
                        - sgd_after.hidden2_bias[j]
                    )
                    / lr,
                    numeric(
                        lambda value, j=j: (
                            probe.hidden2_bias.__setitem__(j, value)
                        ),
                        base.hidden2_bias[j],
                    ),
                )
            )
            for i in (0, base.hidden_dim - 1):
                checks.append(
                    (
                        (
                            base.hidden2_weights[j][i]
                            - sgd_after.hidden2_weights[j][i]
                        )
                        / lr
                        - l2 * base.hidden2_weights[j][i],
                        numeric(
                            lambda value, j=j, i=i: (
                                probe.hidden2_weights[j].__setitem__(
                                    i, value
                                )
                            ),
                            base.hidden2_weights[j][i],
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

        sgd_plain = ai.ValueNetwork.from_dict(base.to_dict())
        train.fit(
            sgd_plain,
            batch,
            epochs=1,
            batch_size=len(batch),
            learning_rate=0.01,
            l2=0.0,
            rng=random.Random(103),
        )
        adam_before = ai.ValueNetwork.from_dict(base.to_dict())
        adam_after = ai.ValueNetwork.from_dict(base.to_dict())
        optimizer = train._AdamOptimizer(adam_after)
        train.fit(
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
        sgd_bias_delta = sgd_plain.output_bias - base.output_bias
        adam_bias_delta = adam_after.output_bias - base.output_bias
        if abs(sgd_bias_delta) > 1e-9:
            self.assertGreater(adam_bias_delta * sgd_bias_delta, 0.0)
            self.assertAlmostEqual(abs(adam_bias_delta), 0.01, places=5)
        else:
            self.assertEqual(adam_bias_delta, 0.0)
        for j in range(base.hidden_dim):
            sgd_delta = (
                sgd_plain.output_weights[j] - base.output_weights[j]
            )
            adam_delta = (
                adam_after.output_weights[j] - base.output_weights[j]
            )
            if abs(sgd_delta) > 1e-9:
                self.assertGreater(adam_delta * sgd_delta, 0.0)
            sgd_hidden = (
                sgd_plain.hidden_weights[j][0]
                - base.hidden_weights[j][0]
            )
            adam_hidden = (
                adam_after.hidden_weights[j][0]
                - base.hidden_weights[j][0]
            )
            if abs(sgd_hidden) > 1e-9:
                self.assertGreater(adam_hidden * sgd_hidden, 0.0)
        train.fit(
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
            {"epochs": 1.5},
            {"epochs": None},
            {"batch_size": 0},
            {"batch_size": 1.5},
            {"batch_size": None},
            {"learning_rate": 0.0},
            {"learning_rate": float("nan")},
            {"learning_rate": float("inf")},
            {"learning_rate": 10**400},
            {"learning_rate": True},
            {"learning_rate": "0.1"},
            {"l2": -1.0},
            {"l2": float("nan")},
            {"l2": float("inf")},
            {"l2": 10**400},
            {"l2": True},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    train.fit(model, [], **kwargs)

    def test_fit_l2_does_not_scale_with_batch_size(self) -> None:
        base = ai.ValueNetwork.create(hidden_dim=1, seed=5)
        features = ai.position_features(*pr.initial_position("a", "a"))
        outcome = base.predict(features)  # zero data gradient (p - y == 0)
        lr, l2 = 0.1, 0.01
        original = base.output_weights[0]
        adam_weights = []
        adam_dicts = []
        for count in (1, 3):
            examples = [train.TrainingExample(features, outcome)] * count
            sgd = ai.ValueNetwork.from_dict(base.to_dict())
            train.fit(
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
            train.fit(
                adam,
                examples,
                epochs=1,
                batch_size=count,
                learning_rate=lr,
                l2=l2,
                rng=random.Random(0),
                optimizer=train._AdamOptimizer(adam),
            )
            self.assertLess(
                abs(adam.output_weights[0]), abs(original)
            )
            self.assertAlmostEqual(
                (original - adam.output_weights[0]) / original,
                lr * l2,
                delta=1e-9,
            )
            adam_weights.append(adam.output_weights[0])
            adam_dicts.append(adam.to_dict())
        self.assertEqual(adam_weights[0], adam_weights[1])
        self.assertEqual(adam_dicts[0], adam_dicts[1])

    def test_adamw_decouples_weight_decay(self) -> None:
        base = ai.ValueNetwork.create(hidden_dim=3, seed=7)
        rng = random.Random(8)
        batch = [
            train.TrainingExample(
                tuple(rng.random() for _ in range(ai.FEATURE_DIM)),
                rng.random(),
            )
            for _ in range(4)
        ]
        lr = 0.02
        l2 = 0.3
        no_decay = ai.ValueNetwork.from_dict(base.to_dict())
        train.fit(
            no_decay,
            batch,
            epochs=1,
            batch_size=len(batch),
            learning_rate=lr,
            l2=0.0,
            rng=random.Random(9),
            optimizer=train._AdamOptimizer(no_decay),
        )
        decayed = ai.ValueNetwork.from_dict(base.to_dict())
        train.fit(
            decayed,
            batch,
            epochs=1,
            batch_size=len(batch),
            learning_rate=lr,
            l2=l2,
            rng=random.Random(9),
            optimizer=train._AdamOptimizer(decayed),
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
        examples = [train.TrainingExample(features, 1.0)]
        mismatches = [
            ai.ValueNetwork.create(input_dim=45, hidden_dim=4, seed=51),
            ai.ValueNetwork.create(hidden_dim=2, seed=52),
        ]
        for other in mismatches:
            model = ai.ValueNetwork.create(hidden_dim=4, seed=50)
            before = model.to_dict()
            optimizer = train._AdamOptimizer(other)
            with self.assertRaises(ValueError):
                train.fit(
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
        valid = train.TrainingExample(features, 1.0)
        before = model.to_dict()
        bad_cases = (
            [train.TrainingExample(features, float("nan"))],
            [train.TrainingExample(features, 1.5)],
            [train.TrainingExample((float("nan"),) + features[1:], 1.0)],
            [train.TrainingExample(features[:-1], 1.0)],
        )
        for bad_examples in bad_cases:
            with self.subTest(bad_examples=bad_examples):
                with self.assertRaises(ValueError):
                    train.fit(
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
                    train.fit(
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
            model, history = train.train(
                generations=2,
                games_per_generation=3,
                epochs=1,
                search_depth=1,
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
            train.train(
                generations=3,
                games_per_generation=1,
                epochs=1,
                search_depth=1,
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
            all(len(frame) == train._PROGRESS_LINE_WIDTH for frame in frames)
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
            train.train(
                generations=2,
                games_per_generation=1,
                epochs=1,
                search_depth=1,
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
            train.train(
                generations=2,
                games_per_generation=1,
                epochs=1,
                search_depth=1,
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
            train.train(
                generations=1,
                games_per_generation=1,
                epochs=1,
                search_depth=1,
                hidden_dim=4,
                seed=35,
                verbose=False,
            )
        self.assertEqual(out.getvalue(), "")

    def test_progress_bar_falls_back_to_ascii_characters(self) -> None:
        out = _AsciiTtyBuffer()
        with _terminal(80), contextlib.redirect_stdout(out):
            train.train(
                generations=1,
                games_per_generation=1,
                epochs=1,
                search_depth=1,
                hidden_dim=4,
                seed=36,
                verbose=True,
            )
        text = out.getvalue()
        self.assertNotIn("█", text)
        self.assertNotIn("░", text)
        self.assertIn("[" + "#" * 20 + "]", text)
        self.assertEqual(train._progress_chars(_PlainTtyBuffer()), ("#", "-"))
        self.assertEqual(train._progress_chars(_TtyBuffer()), ("█", "░"))

    def test_train_progress_bar_closes_line_on_error(self) -> None:
        real_fit = train.fit
        calls = 0

        def failing_fit(*args: object, **kwargs: object) -> float:
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("boom")
            return real_fit(*args, **kwargs)

        out = _TtyBuffer()
        with _terminal(80), contextlib.redirect_stdout(out):
            with mock.patch.object(train, "fit", side_effect=failing_fit):
                with self.assertRaises(RuntimeError):
                    train.train(
                        generations=2,
                        games_per_generation=1,
                        epochs=1,
                        search_depth=1,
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
                train, "fit", side_effect=RuntimeError("boom")
            ):
                with self.assertRaises(RuntimeError):
                    train.train(
                        generations=2,
                        games_per_generation=1,
                        epochs=1,
                        search_depth=1,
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
                self.assertEqual(train._format_duration(seconds), expected)

    def test_render_progress_bar_rejects_non_positive_total(self) -> None:
        stats = train.GenerationStats(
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
            train._render_progress_bar(stats, 0, 0.0, 0.0)
        with self.assertRaises(ValueError):
            train._render_progress_bar(stats, 1, 0.0, 0.0, width=-1)

    def test_train_validation(self) -> None:
        with self.assertRaises(ValueError):
            train.train(generations=0)
        with self.assertRaises(ValueError):
            train.train(games_per_generation=0)
        with self.assertRaises(ValueError):
            train.train(epochs=0)
        with self.assertRaises(ValueError):
            train.train(epsilon_start=0.1, epsilon_end=0.2)
        with self.assertRaises(ValueError):
            train.train(learning_rate=0.0)
        with self.assertRaises(ValueError):
            train.train(learning_rate=float("nan"))
        with self.assertRaises(ValueError):
            train.train(learning_rate=float("inf"))
        with self.assertRaises(ValueError):
            train.train(l2=float("nan"))
        with self.assertRaises(ValueError):
            train.train(l2=float("inf"))
        with self.assertRaises(ValueError):
            train.train(replay_size=0)
        with self.assertRaises(ValueError):
            train.train(replay_sample=0)
        with self.assertRaises(ValueError):
            train.train(optimizer="rmsprop")
        with self.assertRaises(ValueError):
            train.train(hidden_dim=0)
        with self.assertRaises(ValueError):
            train.train(epsilon_end=-0.1)
        with self.assertRaises(ValueError):
            train.train(epsilon_start=1.1)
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
                    train.train(td_lambda=bad_lambda)  # type: ignore[arg-type]
        for bad_penalty in (-0.1, 1.0, float("nan"), True):
            with self.subTest(win_delay_penalty=bad_penalty):
                with self.assertRaises(ValueError):
                    train.train(
                        win_delay_penalty=bad_penalty  # type: ignore[arg-type]
                    )
        for bad_lr_end in (
            0.0,
            -0.1,
            float("nan"),
            float("inf"),
            True,
            "0.5",
        ):
            with self.subTest(lr_end=bad_lr_end):
                with self.assertRaises(ValueError):
                    train.train(lr_end=bad_lr_end)  # type: ignore[arg-type]
        for bad_depth in (0, -1, 1.5, True, "2"):
            with self.subTest(search_depth=bad_depth):
                with self.assertRaises(ValueError):
                    train.train(
                        search_depth=bad_depth  # type: ignore[arg-type]
                    )
        for bad_workers in (0, -1, 1.5, True, "2"):
            with self.subTest(workers=bad_workers):
                with self.assertRaises(ValueError):
                    train.train(workers=bad_workers)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            train.train(round_robin_gaps="yes")  # type: ignore[arg-type]
        for bad_int in (1.5, None, "2", True):
            for name in (
                "generations",
                "games_per_generation",
                "epochs",
                "batch_size",
                "replay_size",
                "replay_sample",
                "checkpoint_every",
            ):
                with self.subTest(name=name, value=bad_int):
                    with self.assertRaises(ValueError):
                        train.train(
                            **{name: bad_int}  # type: ignore[arg-type]
                        )
        for bad_hidden in (2.5, 10**400, 10**12, None):
            with self.subTest(hidden_dim=bad_hidden):
                with self.assertRaises(ValueError):
                    train.train(
                        hidden_dim=bad_hidden  # type: ignore[arg-type]
                    )
        for bad_max_plies in (0, -1, 1.5, True):
            with self.subTest(max_plies=bad_max_plies):
                with self.assertRaises(ValueError):
                    train.train(
                        max_plies=bad_max_plies  # type: ignore[arg-type]
                    )
        for bad_seed in (1.5, bytearray(b"x"), True):
            with self.subTest(seed=bad_seed):
                with self.assertRaises(ValueError):
                    train.train(seed=bad_seed)  # type: ignore[arg-type]
        for bad_float in (
            10**400,
            True,
            "0.1",
            float("nan"),
            float("inf"),
        ):
            for name in (
                "learning_rate",
                "l2",
                "epsilon_start",
                "epsilon_end",
                "lr_end",
            ):
                with self.subTest(name=name, value=bad_float):
                    with self.assertRaises(ValueError):
                        train.train(
                            **{name: bad_float}  # type: ignore[arg-type]
                        )
        with self.assertRaises(ValueError):
            train.train(epsilon_start=0.1, epsilon_end=0.2)
        with self.assertRaises(ValueError):
            train.train(mirror="yes")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            train.train(checkpoint_every=-1)
        wrong_model = ai.ValueNetwork.create(input_dim=45, hidden_dim=3)
        with self.assertRaises(ValueError):
            train.train(model=wrong_model)
        with tempfile.TemporaryDirectory() as directory:
            unused = Path(directory) / "checkpoints"
            with self.assertRaises(ValueError):
                train.train(checkpoint_dir=unused, checkpoint_every=0)
            self.assertFalse(unused.exists())
            with self.assertRaises(ValueError):
                train.train(
                    model=wrong_model,
                    checkpoint_dir=unused,
                    checkpoint_every=1,
                )
            self.assertFalse(unused.exists())

    def test_train_saves_periodic_checkpoints(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            checkpoint_dir = Path(directory) / "checkpoints"
            final_path = Path(directory) / "final.json"
            model, _ = train.train(
                generations=5,
                games_per_generation=1,
                epochs=1,
                search_depth=1,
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
        with mock.patch.object(train, "fit", wraps=train.fit) as fit_mock:
            trained, history = train.train(
                model=model,
                generations=3,
                games_per_generation=2,
                epochs=1,
                search_depth=1,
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
            train._AdamOptimizer,
        )
        self.assertGreaterEqual(len(samples[0]), 5)

    def test_train_accepts_sgd_without_mirror(self) -> None:
        def fail_mirror(features: ai.Features) -> ai.Features:
            raise AssertionError("mirror augmentation should be disabled")

        with (
            mock.patch.object(
                train, "_mirror_features", side_effect=fail_mirror
            ),
            mock.patch.object(train, "fit", wraps=train.fit) as fit_mock,
        ):
            model, history = train.train(
                generations=2,
                games_per_generation=2,
                epochs=1,
                search_depth=1,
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
            train, "self_play_game", wraps=train.self_play_game
        ) as spy:
            train.train(
                generations=1,
                games_per_generation=1,
                epochs=1,
                search_depth=1,
                hidden_dim=4,
                seed=84,
                td_lambda=0.5,
            )
        self.assertTrue(spy.call_args_list)
        for call in spy.call_args_list:
            self.assertEqual(call.kwargs["td_lambda"], 0.5)

    def test_train_mirror_doubles_fresh_examples(self) -> None:
        with mock.patch.object(train, "fit", wraps=train.fit) as fit_mock:
            _, history = train.train(
                generations=1,
                games_per_generation=2,
                epochs=1,
                search_depth=1,
                hidden_dim=4,
                replay_size=1000,
                replay_sample=1000,
                seed=46,
            )
        sampled = fit_mock.call_args.args[1]
        self.assertEqual(len(sampled), 2 * history[0].examples)

    def test_cli_train_saves_model(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cli_model.json"
            checkpoints = Path(directory) / "checkpoints"
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = train.main(
                    [
                        "--generations",
                        "1",
                        "--games",
                        "1",
                        "--epochs",
                        "1",
                        "--search-depth",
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
                    train, "train", side_effect=fake_train
                ) as train_mock,
                contextlib.redirect_stdout(out),
            ):
                code = train.main(
                    [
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
            self.assertEqual(train_mock.call_args.kwargs["td_lambda"], 0.5)
            self.assertTrue(path.exists())

    def test_cli_train_invalid_td_lambda_returns_1(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                code = train.main(
                    [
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
            self.assertIn("train:", err.getvalue())
            self.assertFalse(path.exists())

    def test_cli_train_invalid_args_returns_1(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                code = train.main(
                    [
                        "--generations",
                        "0",
                        "--model",
                        str(path),
                    ]
                )
            self.assertEqual(code, 1)
            self.assertIn("train:", err.getvalue())
            self.assertFalse(path.exists())

    def test_cli_train_non_finite_lr_returns_1(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nan.json"
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                code = train.main(
                    [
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
            self.assertIn("train:", err.getvalue())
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
                code = train.main(
                    [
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
            self.assertIn("train:", err.getvalue())

    def test_train_cosine_lr_and_round_robin_gaps(self) -> None:
        empty_game = train.SelfPlayGame(
            gaps=("a", "a"), moves=(), winner=None, examples=()
        )
        captured_lrs: list[float] = []

        def record_fit(
            model: ai.ValueNetwork,
            sample: object,
            **kwargs: object,
        ) -> float:
            captured_lrs.append(
                float(kwargs["learning_rate"])  # type: ignore[arg-type]
            )
            return 0.0

        with (
            mock.patch.object(
                train, "self_play_game", return_value=empty_game
            ),
            mock.patch.object(train, "fit", side_effect=record_fit),
        ):
            train.train(
                generations=3,
                games_per_generation=1,
                epochs=1,
                hidden_dim=2,
                learning_rate=0.01,
                lr_end=0.001,
                seed=5,
            )
        expected_lrs = [
            0.001
            + 0.5
            * (0.01 - 0.001)
            * (1.0 + math.cos(math.pi * generation / 2))
            for generation in range(3)
        ]
        for got, want in zip(captured_lrs, expected_lrs, strict=True):
            self.assertAlmostEqual(got, want, places=12)

        seen_gaps: list[tuple[str | None, str | None]] = []

        def record_self_play(
            model: ai.ValueNetwork, **kwargs: object
        ) -> train.SelfPlayGame:
            seen_gaps.append(
                (
                    kwargs["white_gap"],  # type: ignore[arg-type]
                    kwargs["black_gap"],  # type: ignore[arg-type]
                )
            )
            return empty_game

        with mock.patch.object(
            train, "self_play_game", side_effect=record_self_play
        ):
            train.train(
                generations=1,
                games_per_generation=32,
                epochs=1,
                hidden_dim=2,
                round_robin_gaps=True,
                seed=11,
            )
        self.assertEqual(len(seen_gaps), 32)
        self.assertTrue(
            all(
                white is not None and black is not None
                for white, black in seen_gaps
            )
        )
        files = pr.FILES
        orbits = set()
        for white_gap, black_gap in seen_gaps:
            pair = (white_gap, black_gap)
            mirror = (
                files[7 - files.index(white_gap)],
                files[7 - files.index(black_gap)],
            )
            orbits.add(min(pair, mirror))
        self.assertEqual(orbits, set(ai._CANONICAL_GAP_PAIRS))
        self.assertEqual(len(set(seen_gaps)), 32)

    def test_train_workers_parallel_smoke(self) -> None:
        from concurrent.futures import ProcessPoolExecutor

        created = 0

        class RecordingPool(ProcessPoolExecutor):
            def __init__(self, *args: object, **kwargs: object) -> None:
                nonlocal created
                created += 1
                super().__init__(*args, **kwargs)  # type: ignore[arg-type]

        with mock.patch(
            "concurrent.futures.ProcessPoolExecutor", RecordingPool
        ):
            model, history = train.train(
                generations=1,
                games_per_generation=2,
                epochs=1,
                hidden_dim=2,
                seed=33,
                workers=2,
                replay_size=100,
                replay_sample=100,
            )
        self.assertEqual(created, 1)
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0].games, 2)
        self.assertEqual(
            history[0].white_wins + history[0].black_wins + history[0].draws,
            2,
        )
        self.assertGreater(history[0].examples, 0)
        self.assertTrue(math.isfinite(history[0].loss))
        self.assertEqual(model.hidden_dim, 2)

    def test_train_workers_guard_rejects_stdin_spawn(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            unused = Path(directory) / "checkpoints"
            with (
                mock.patch(
                    "multiprocessing.get_start_method",
                    return_value="spawn",
                ),
                mock.patch.object(
                    sys.modules["__main__"],
                    "__file__",
                    "<stdin>",
                    create=True,
                ),
            ):
                with self.assertRaises(ValueError):
                    train.train(
                        generations=1,
                        games_per_generation=1,
                        epochs=1,
                        hidden_dim=2,
                        workers=2,
                        checkpoint_dir=unused,
                        checkpoint_every=1,
                    )
            self.assertFalse(unused.exists())

    def test_fit_rejects_bytes_features_consistently(self) -> None:
        base = ai.ValueNetwork.create(hidden_dim=2, seed=56)
        example = train.TrainingExample(bytes(ai.FEATURE_DIM), 0.5)
        for use_numpy in (False, True):
            if use_numpy and not train._HAS_NUMPY:
                continue
            with self.subTest(use_numpy=use_numpy):
                model = ai.ValueNetwork.from_dict(base.to_dict())
                with mock.patch.object(
                    train, "_HAS_NUMPY", use_numpy
                ):
                    with self.assertRaises(ValueError):
                        train.fit(
                            model,
                            [example],
                            epochs=1,
                            batch_size=1,
                            learning_rate=0.1,
                            l2=0.0,
                            rng=random.Random(57),
                        )

    @unittest.skipUnless(train._HAS_NUMBA, "Numba is not installed")
    def test_workers_fall_back_for_patched_self_play(self) -> None:
        empty = train.SelfPlayGame(("a", "a"), (), None, ())
        with mock.patch.object(
            train, "self_play_game", return_value=empty
        ) as spy:
            _, history = train.train(
                generations=1,
                games_per_generation=2,
                epochs=1,
                hidden_dim=4,
                seed=58,
                workers=2,
                search_depth=1,
                replay_size=50,
                replay_sample=50,
            )
        self.assertEqual(spy.call_count, 2)
        self.assertEqual(history[0].examples, 0)

    @unittest.skipUnless(train._HAS_NUMBA, "Numba is not installed")
    def test_kernel_feature_and_move_parity(self) -> None:
        import numpy as np

        rng = random.Random(59)
        checked = 0
        for _ in range(4):
            state = pr.initial_position(
                rng.choice(pr.FILES), rng.choice(pr.FILES)
            )
            for _ in range(12):
                us, them, ep = state
                feats_ref = ai.position_features(us, them, ep)
                feats_nb = np.empty(ai.FEATURE_DIM, dtype=np.float64)
                train._fill_features_nb(
                    np.uint64(us),
                    np.uint64(them),
                    np.uint64(ep),
                    feats_nb,
                )
                for a, b in zip(feats_ref, feats_nb, strict=True):
                    self.assertAlmostEqual(a, b, delta=1e-12)
                moves_ref = pr.generate_moves(us, them, ep)
                buf = np.empty((64, 3), dtype=np.uint64)
                count = train._gen_moves_nb(
                    np.uint64(us),
                    np.uint64(them),
                    np.uint64(ep),
                    buf,
                )
                got = {
                    (int(buf[i, 0]), int(buf[i, 1]), int(buf[i, 2]))
                    for i in range(count)
                }
                self.assertEqual(got, set(moves_ref))
                ordered_buf = np.empty((64, 3), dtype=np.uint64)
                ordered_count = train._gen_ordered_nb(
                    np.uint64(us),
                    np.uint64(them),
                    np.uint64(ep),
                    ordered_buf,
                )
                ordered_ref = ai._gen_ordered(us, them, ep)
                self.assertEqual(ordered_count, len(ordered_ref))
                for i, move in enumerate(ordered_ref):
                    self.assertEqual(
                        (
                            int(ordered_buf[i, 0]),
                            int(ordered_buf[i, 1]),
                            int(ordered_buf[i, 2]),
                        ),
                        move,
                    )
                for move in moves_ref:
                    child_ref = pr.make_child(us, them, ep, move)
                    child_nb = train._apply_move_nb(
                        np.uint64(us),
                        np.uint64(them),
                        np.uint64(ep),
                        np.uint64(move[0]),
                        np.uint64(move[1]),
                        np.uint64(move[2]),
                    )
                    self.assertEqual(
                        tuple(int(v) for v in child_nb), child_ref
                    )
                checked += 1
                if not moves_ref:
                    break
                move = rng.choice(moves_ref)
                if move[1] & pr.RANK_8:
                    break
                state = pr.make_child(*state, move)
        self.assertGreater(checked, 10)

    @unittest.skipUnless(train._HAS_NUMBA, "Numba is not installed")
    def test_kernel_feature_parity_on_sparse_and_ep_states(self) -> None:
        import numpy as np

        rng = random.Random(2026)
        buf = np.empty(ai.FEATURE_DIM, dtype=np.float64)
        for _ in range(120):
            us = 0
            them = 0
            for square in rng.sample(range(64), rng.randrange(0, 10)):
                if rng.random() < 0.5:
                    us |= 1 << square
                else:
                    them |= 1 << square
            ep = (1 << rng.randrange(8, 56)) if rng.random() < 0.35 else 0
            ref = ai.position_features(us, them, ep)
            train._fill_features_nb(
                np.uint64(us), np.uint64(them), np.uint64(ep), buf
            )
            for a, b in zip(ref, buf, strict=True):
                self.assertAlmostEqual(a, b, delta=1e-12)
            mirrored = train._mirror_features(ref)
            self.assertEqual(
                tuple(ref[i] for i in train._MIRROR_IDX), mirrored
            )
            self.assertEqual(train._mirror_features(mirrored), ref)

    @unittest.skipUnless(train._HAS_NUMBA, "Numba is not installed")
    def test_accelerated_self_play_matches_pure(self) -> None:
        model = ai.ValueNetwork.create(hidden_dim=8, seed=44)

        def make_kwargs(**overrides: object) -> dict[str, object]:
            kwargs: dict[str, object] = {
                "rng": random.Random(45),
                "epsilon": 0.0,
                "white_gap": "c",
                "black_gap": "f",
                "td_lambda": 0.5,
                "win_delay_penalty": 0.02,
            }
            kwargs.update(overrides)
            return kwargs

        fast = train.self_play_game(model, **make_kwargs())
        with mock.patch.object(train, "_HAS_NUMBA", False):
            pure = train.self_play_game(model, **make_kwargs())
        self.assertEqual(fast.gaps, pure.gaps)
        self.assertEqual(fast.winner, pure.winner)
        self.assertEqual(fast.moves, pure.moves)
        self.assertEqual(len(fast.examples), len(pure.examples))
        for got, want in zip(
            fast.examples, pure.examples, strict=True
        ):
            self.assertEqual(got.features, want.features)
            self.assertAlmostEqual(got.outcome, want.outcome, places=12)
        for search_depth in (2, 3):
            for penalty in (0.02, 0.0):
                with self.subTest(
                    search_depth=search_depth, penalty=penalty
                ):
                    kwargs_depth = make_kwargs(
                        max_plies=3,
                        search_depth=search_depth,
                        win_delay_penalty=penalty,
                    )
                    fast_depth = train.self_play_game(
                        model, **kwargs_depth
                    )
                    with mock.patch.object(train, "_HAS_NUMBA", False):
                        pure_depth = train.self_play_game(
                            model, **make_kwargs(
                                max_plies=3,
                                search_depth=search_depth,
                                win_delay_penalty=penalty,
                            )
                        )
                    self.assertEqual(
                        fast_depth.moves, pure_depth.moves
                    )
                    self.assertEqual(
                        fast_depth.winner, pure_depth.winner
                    )
                    for got, want in zip(
                        fast_depth.examples,
                        pure_depth.examples,
                        strict=True,
                    ):
                        self.assertEqual(got.features, want.features)
                        self.assertAlmostEqual(
                            got.outcome, want.outcome, places=12
                        )

    def test_self_play_supports_one_layer_model_fallback(self) -> None:
        model = ai.OneLayerValueNetwork.create(hidden_dim=4, seed=5)
        game = train.self_play_game(
            model,
            rng=random.Random(1),
            white_gap="a",
            black_gap="a",
            max_plies=2,
            search_depth=1,
        )
        self.assertLessEqual(len(game.moves), 2)
        self.assertTrue(
            all(
                len(example.features) == ai.FEATURE_DIM
                for example in game.examples
            )
        )

    @unittest.skipUnless(train._HAS_NUMBA, "Numba is not installed")
    def test_accelerated_self_play_rejects_bad_model_width(self) -> None:
        for width in (44, 78):
            with self.subTest(width=width):
                model = ai.ValueNetwork.create(
                    input_dim=width, hidden_dim=4, seed=63
                )
                with self.assertRaises(ValueError):
                    train.self_play_game(
                        model,
                        white_gap="a",
                        black_gap="a",
                        max_plies=2,
                    )

    @unittest.skipUnless(train._HAS_NUMBA, "Numba is not installed")
    def test_accelerated_self_play_handles_large_max_plies(self) -> None:
        model = ai.ValueNetwork.create(hidden_dim=4, seed=62)
        for max_plies in (10, 10**400):
            with self.subTest(max_plies=max_plies):
                def make_kwargs() -> dict[str, object]:
                    return {
                        "rng": random.Random(61),
                        "epsilon": 0.0,
                        "white_gap": "a",
                        "black_gap": "a",
                        "max_plies": max_plies,
                        "search_depth": 1,
                    }

                fast = train.self_play_game(model, **make_kwargs())
                with mock.patch.object(train, "_HAS_NUMBA", False):
                    pure = train.self_play_game(model, **make_kwargs())
                self.assertEqual(fast.moves, pure.moves)
                self.assertEqual(fast.winner, pure.winner)
                self.assertLessEqual(len(fast.moves), max_plies)

    @unittest.skipUnless(train._HAS_NUMBA, "Numba is not installed")
    def test_accelerated_search_matches_pure_depth_values(self) -> None:
        import numpy as np

        model = ai.ValueNetwork.create(hidden_dim=8, seed=61)
        prepared = train._prepare_model(model)
        W_h, b_h, W_h2, b_h2, W_o, b_o = prepared
        states = [
            ((1 << 32) | (1 << 10), (1 << 41) | (1 << 51), 0),
            ((1 << 24) | (1 << 39), (1 << 25) | (1 << 52), 0),
            (1 << 8, 1 << 47, 0),
            # Every move leaves Black with no legal move: draw (0.5).
            ((1 << 8) | (1 << 10), 1 << 16, 0),
        ]
        tt_keys = np.zeros(train._TT_SIZE, dtype=np.uint64)
        tt_flags = np.zeros(train._TT_SIZE, dtype=np.int8)
        tt_values = np.zeros(train._TT_SIZE, dtype=np.float64)
        tt_moves = np.full(train._TT_SIZE, -1, dtype=np.int32)
        for us, them, ep in states:
            moves_buf = np.empty((64, 3), dtype=np.uint64)
            num_moves = train._gen_ordered_nb(
                np.uint64(us), np.uint64(them), np.uint64(ep), moves_buf
            )
            ordered = ai._gen_ordered(us, them, ep)
            self.assertEqual(num_moves, len(ordered))
            for depth in (2, 3):
                for discount in (1.0, 0.98):
                    for k in range(num_moves):
                        from_bit, to_bit, flags = moves_buf[k]
                        fast = train._root_move_score_nb(
                            np.uint64(us),
                            np.uint64(them),
                            np.uint64(ep),
                            from_bit,
                            to_bit,
                            flags,
                            depth,
                            discount,
                            W_h,
                            b_h,
                            W_h2,
                            b_h2,
                            W_o,
                            b_o,
                            tt_keys,
                            tt_flags,
                            tt_values,
                            tt_moves,
                        )
                        move = (int(from_bit), int(to_bit), int(flags))
                        if move[1] & pr.RANK_8:
                            pure = 1.0
                        else:
                            child = pr.make_child(us, them, ep, move)
                            if not pr.has_legal_move(*child):
                                pure = 0.5
                            else:
                                opponent = ai._search_value(
                                    model,
                                    *child,
                                    depth - 1,
                                    0.0,
                                    1.0,
                                    discount=discount,
                                    use_unstoppable=True,
                                )
                                if discount == 1.0:
                                    pure = 1.0 - opponent
                                else:
                                    pure = (
                                        0.5 * (1.0 - discount)
                                        + discount * (1.0 - opponent)
                                    )
                                pure = min(
                                    pure, math.nextafter(1.0, 0.0)
                                )
                        self.assertAlmostEqual(
                            fast, pure, places=10
                        )

    @unittest.skipUnless(train._HAS_NUMPY, "NumPy is not installed")
    def test_numpy_fit_matches_pure(self) -> None:
        rng = random.Random(46)
        examples = [
            train.TrainingExample(
                ai.position_features(
                    *pr.initial_position(
                        rng.choice(pr.FILES), rng.choice(pr.FILES)
                    )
                ),
                rng.random(),
            )
            for _ in range(40)
        ]
        pure_model = ai.ValueNetwork.create(hidden_dim=8, seed=47)
        with mock.patch.object(train, "_HAS_NUMPY", False):
            pure_loss = train.fit(
                pure_model,
                examples,
                epochs=2,
                batch_size=16,
                learning_rate=0.01,
                l2=0.001,
                rng=random.Random(48),
                optimizer=train.AdamOptimizer(pure_model),
            )
        fast_model = ai.ValueNetwork.create(hidden_dim=8, seed=47)
        fast_loss = train.fit(
            fast_model,
            examples,
            epochs=2,
            batch_size=16,
            learning_rate=0.01,
            l2=0.001,
            rng=random.Random(48),
            optimizer=train.AdamOptimizer(fast_model),
        )
        self.assertAlmostEqual(pure_loss, fast_loss, places=12)
        self.assertEqual(
            pure_model.hidden_dim, fast_model.hidden_dim
        )
        for pure_rows, fast_rows in (
            (pure_model.hidden_weights, fast_model.hidden_weights),
            (pure_model.hidden2_weights, fast_model.hidden2_weights),
        ):
            for row_a, row_b in zip(pure_rows, fast_rows, strict=True):
                for a, b in zip(row_a, row_b, strict=True):
                    self.assertAlmostEqual(a, b, places=12)
        for a, b in zip(
            pure_model.hidden2_bias,
            fast_model.hidden2_bias,
            strict=True,
        ):
            self.assertAlmostEqual(a, b, places=12)
        self.assertAlmostEqual(
            pure_model.output_bias, fast_model.output_bias, places=12
        )

    @unittest.skipUnless(train._HAS_NUMPY, "NumPy is not installed")
    def test_numpy_fit_falls_back_for_forward_override(self) -> None:
        class OverriddenForward(ai.ValueNetwork):
            def forward(
                self, features: object
            ) -> tuple[list[float], float]:
                return [0.0] * self.hidden_dim, -50.0

        base = ai.ValueNetwork.create(hidden_dim=2, seed=49)
        features = ai.position_features(*pr.initial_position("a", "a"))
        examples = [train.TrainingExample(features, 1.0)]
        pure_model = OverriddenForward.from_dict(base.to_dict())
        with mock.patch.object(train, "_HAS_NUMPY", False):
            pure_loss = train.fit(
                pure_model,
                examples,
                epochs=1,
                batch_size=1,
                learning_rate=0.1,
                l2=0.0,
                rng=random.Random(50),
            )
        fast_model = OverriddenForward.from_dict(base.to_dict())
        fast_loss = train.fit(
            fast_model,
            examples,
            epochs=1,
            batch_size=1,
            learning_rate=0.1,
            l2=0.0,
            rng=random.Random(50),
        )
        self.assertAlmostEqual(pure_loss, fast_loss, places=12)
        self.assertAlmostEqual(
            pure_model.output_bias, fast_model.output_bias, places=12
        )

    @unittest.skipUnless(train._HAS_NUMPY, "NumPy is not installed")
    def test_numpy_fit_falls_back_for_sigmoid_patch(self) -> None:
        base = ai.ValueNetwork.create(hidden_dim=2, seed=54)
        features = ai.position_features(*pr.initial_position("a", "a"))
        examples = [train.TrainingExample(features, 1.0)]
        pure_model = ai.ValueNetwork.from_dict(base.to_dict())
        fast_model = ai.ValueNetwork.from_dict(base.to_dict())
        with mock.patch.object(ai, "sigmoid", lambda logit: 0.75):
            with mock.patch.object(train, "_HAS_NUMPY", False):
                pure_loss = train.fit(
                    pure_model,
                    examples,
                    epochs=1,
                    batch_size=1,
                    learning_rate=0.1,
                    l2=0.0,
                    rng=random.Random(55),
                )
            fast_loss = train.fit(
                fast_model,
                examples,
                epochs=1,
                batch_size=1,
                learning_rate=0.1,
                l2=0.0,
                rng=random.Random(55),
            )
        self.assertAlmostEqual(pure_loss, fast_loss, places=12)
        self.assertAlmostEqual(
            pure_model.output_bias, fast_model.output_bias, places=12
        )

    @unittest.skipUnless(train._HAS_NUMPY, "NumPy is not installed")
    def test_numpy_sgd_matches_pure(self) -> None:
        rng = random.Random(51)
        examples = [
            train.TrainingExample(
                ai.position_features(
                    *pr.initial_position(
                        rng.choice(pr.FILES), rng.choice(pr.FILES)
                    )
                ),
                rng.random(),
            )
            for _ in range(24)
        ]
        pure_model = ai.ValueNetwork.create(hidden_dim=6, seed=52)
        with mock.patch.object(train, "_HAS_NUMPY", False):
            pure_loss = train.fit(
                pure_model,
                examples,
                epochs=2,
                batch_size=8,
                learning_rate=0.02,
                l2=0.002,
                rng=random.Random(53),
            )
        fast_model = ai.ValueNetwork.create(hidden_dim=6, seed=52)
        fast_loss = train.fit(
            fast_model,
            examples,
            epochs=2,
            batch_size=8,
            learning_rate=0.02,
            l2=0.002,
            rng=random.Random(53),
        )
        self.assertAlmostEqual(pure_loss, fast_loss, places=12)
        for row_a, row_b in zip(
            pure_model.hidden_weights,
            fast_model.hidden_weights,
            strict=True,
        ):
            for a, b in zip(row_a, row_b, strict=True):
                self.assertAlmostEqual(a, b, places=12)

    @unittest.skipUnless(train._HAS_NUMBA, "Numba is not installed")
    def test_workers_fall_back_for_custom_model(self) -> None:
        class CountingModel(ai.ValueNetwork):
            calls = 0

            def predict(self, features: object) -> float:
                CountingModel.calls += 1
                return super().predict(features)  # type: ignore[arg-type]

        base = ai.ValueNetwork.create(hidden_dim=4, seed=71)
        first = CountingModel.from_dict(base.to_dict())
        fallback = CountingModel.from_dict(base.to_dict())
        kwargs = {
            "generations": 1,
            "games_per_generation": 2,
            "epochs": 1,
            "seed": 72,
            "search_depth": 1,
            "replay_size": 100,
            "replay_sample": 100,
        }
        first_model, first_history = train.train(model=first, **kwargs)
        fallback_model, fallback_history = train.train(
            model=fallback, workers=2, **kwargs
        )
        self.assertGreater(CountingModel.calls, 0)
        self.assertEqual(first_model.to_dict(), fallback_model.to_dict())
        self.assertEqual(first_history, fallback_history)

    @unittest.skipUnless(train._HAS_NUMBA, "Numba is not installed")
    def test_accelerated_train_is_deterministic(self) -> None:
        first, first_history = train.train(
            generations=1,
            games_per_generation=4,
            epochs=1,
            hidden_dim=4,
            seed=55,
            replay_size=100,
            replay_sample=50,
        )
        second, second_history = train.train(
            generations=1,
            games_per_generation=4,
            epochs=1,
            hidden_dim=4,
            seed=55,
            replay_size=100,
            replay_sample=50,
        )
        self.assertEqual(first.to_dict(), second.to_dict())
        self.assertEqual(first_history, second_history)

    def test_cli_train_forwards_advanced_options(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            model = ai.ValueNetwork.create(hidden_dim=2, seed=88)

            def fake_train(**kwargs: object) -> tuple[ai.ValueNetwork, list]:
                model.save(kwargs["model_path"])  # type: ignore[arg-type]
                return model, []

            out = io.StringIO()
            with (
                mock.patch.object(
                    train, "train", side_effect=fake_train
                ) as train_mock,
                contextlib.redirect_stdout(out),
            ):
                code = train.main(
                    [
                        "--generations",
                        "1",
                        "--games",
                        "1",
                        "--learning-rate",
                        "0.005",
                        "--lr-end",
                        "0.0003",
                        "--epsilon-start",
                        "0.4",
                        "--epsilon-end",
                        "0.05",
                        "--td-lambda",
                        "0.8",
                        "--win-delay-penalty",
                        "0.01",
                        "--search-depth",
                        "2",
                        "--max-plies",
                        "50",
                        "--round-robin-gaps",
                        "--workers",
                        "3",
                        "--model",
                        str(path),
                    ]
                )
            self.assertEqual(code, 0)
            kwargs = train_mock.call_args.kwargs
            self.assertEqual(kwargs["learning_rate"], 0.005)
            self.assertEqual(kwargs["lr_end"], 0.0003)
            self.assertEqual(kwargs["epsilon_start"], 0.4)
            self.assertEqual(kwargs["epsilon_end"], 0.05)
            self.assertEqual(kwargs["td_lambda"], 0.8)
            self.assertEqual(kwargs["win_delay_penalty"], 0.01)
            self.assertEqual(kwargs["search_depth"], 2)
            self.assertEqual(kwargs["max_plies"], 50)
            self.assertTrue(kwargs["round_robin_gaps"])
            self.assertEqual(kwargs["workers"], 3)
            self.assertTrue(path.exists())

    def test_documented_defaults(self) -> None:
        def default(func: object, name: str) -> object:
            signature = inspect.signature(func)  # type: ignore[arg-type]
            return signature.parameters[name].default

        self.assertEqual(default(train.self_play_game, "td_lambda"), 1.0)
        self.assertEqual(default(train.train, "td_lambda"), 0.9)
        self.assertEqual(default(train.train, "win_delay_penalty"), 0.02)
        self.assertIsNone(default(train.train, "lr_end"))
        self.assertEqual(default(train.train, "search_depth"), 1)
        self.assertFalse(default(train.train, "round_robin_gaps"))
        self.assertEqual(default(train.train, "workers"), 1)
        parsed = train._build_parser().parse_args([])
        self.assertEqual(parsed.generations, 20)
        self.assertEqual(parsed.games, 30)
        self.assertEqual(parsed.epochs, 1)
        self.assertEqual(parsed.hidden_dim, ai.DEFAULT_HIDDEN_DIM)
        self.assertEqual(parsed.learning_rate, 0.003)
        self.assertIsNone(parsed.lr_end)
        self.assertEqual(parsed.epsilon_start, 0.35)
        self.assertEqual(parsed.epsilon_end, 0.10)
        self.assertEqual(parsed.td_lambda, 0.9)
        self.assertEqual(
            parsed.win_delay_penalty, ai.DEFAULT_WIN_DELAY_PENALTY
        )
        self.assertEqual(parsed.search_depth, 1)
        self.assertEqual(parsed.max_plies, 200)
        self.assertFalse(parsed.round_robin_gaps)
        self.assertEqual(parsed.workers, 1)
        self.assertEqual(parsed.seed, 42)
        self.assertEqual(parsed.checkpoint_every, 0)

    def test_self_play_rejects_bad_model_width(self) -> None:
        for width in (44, 78):
            with self.subTest(width=width):
                model = ai.ValueNetwork.create(
                    input_dim=width, hidden_dim=4, seed=63
                )
                with self.assertRaises(ValueError):
                    train.self_play_game(
                        model,
                        white_gap="a",
                        black_gap="a",
                        max_plies=2,
                    )

    def test_self_play_search_depth_validation_and_forwarding(self) -> None:
        model = ai.ValueNetwork.create(hidden_dim=4, seed=132)
        state = pr.initial_position("a", "a")
        move = pr.generate_moves(*state)[0]
        for depth in (0, -1, 0.5, True, "4", None):
            with self.subTest(search_depth=depth):
                with self.assertRaises(ValueError):
                    train.self_play_game(
                        model,
                        white_gap="a",
                        black_gap="a",
                        max_plies=1,
                        search_depth=depth,  # type: ignore[arg-type]
                    )
        with mock.patch.object(ai, "choose_move", return_value=move) as choose:
            train.self_play_game(
                model,
                white_gap="a",
                black_gap="a",
                max_plies=1,
                search_depth=3,
            )
        self.assertEqual(choose.call_args.kwargs["search_depth"], 3)

    @unittest.skipUnless(train._HAS_NUMBA, "requires NumPy and Numba")
    def test_tt_size_and_pool_reuse_across_games(self) -> None:
        self.assertEqual(train._TT_SIZE, 1 << 19)
        model = ai.ValueNetwork.create(hidden_dim=2, seed=201)
        prepared = train._prepare_model(model)
        pool = train._alloc_tt_pool(2, train._TT_SIZE)
        # Sentinel key ensures _simulate_games_accel zeroes keys per call.
        pool[0][0, 0] = 12345
        res1 = train._simulate_games_accel(
            prepared,
            [0, 1, 2, 3],
            [0, 1, 2, 3],
            [11, 22, 33, 44],
            0.0,
            0.9,
            0.98,
            2,
            40,
            parallel=True,
            tt_pool=pool,
        )
        self.assertEqual(int(pool[0][0, 0]), 0)
        # Non-zero keys should now be populated in both per-thread buffers.
        self.assertGreater(int((pool[0][0] != 0).sum()), 0)
        self.assertGreater(int((pool[0][1] != 0).sum()), 0)
        # Cross-generation isolation: different weights reusing the same pool
        # must match a fresh pool across moves, features, and outcomes.
        other_model = ai.ValueNetwork.create(hidden_dim=2, seed=299)
        other_prepared = train._prepare_model(other_model)
        res_other_reused = train._simulate_games_accel(
            other_prepared,
            [0, 1, 2, 3],
            [0, 1, 2, 3],
            [11, 22, 33, 44],
            0.0,
            0.9,
            0.98,
            2,
            40,
            parallel=True,
            tt_pool=pool,
        )
        res_other_fresh = train._simulate_games_accel(
            other_prepared,
            [0, 1, 2, 3],
            [0, 1, 2, 3],
            [11, 22, 33, 44],
            0.0,
            0.9,
            0.98,
            2,
            40,
            parallel=True,
        )
        self.assertTrue((res_other_reused[3] == res_other_fresh[3]).all())
        self.assertTrue((res_other_reused[4] == res_other_fresh[4]).all())
        for g in range(4):
            c = int(res_other_fresh[3][g])
            self.assertTrue((res_other_reused[0][g, :c] == res_other_fresh[0][g, :c]).all())
            self.assertTrue((res_other_reused[1][g, :c] == res_other_fresh[1][g, :c]).all())
            self.assertTrue((res_other_reused[2][g, :c] == res_other_fresh[2][g, :c]).all())

        # Same call with fresh pool must match deterministically.
        res2 = train._simulate_games_accel(
            prepared,
            [0, 1, 2, 3],
            [0, 1, 2, 3],
            [11, 22, 33, 44],
            0.0,
            0.9,
            0.98,
            2,
            40,
            parallel=True,
        )
        self.assertTrue((res1[3] == res2[3]).all())
        self.assertTrue((res1[4] == res2[4]).all())

    @unittest.skipUnless(train._HAS_NUMBA, "requires NumPy and Numba")
    def test_search_fast_nb_matches_python_search(self) -> None:
        model = ai.ValueNetwork.create(hidden_dim=4, seed=202)
        prepared = train._prepare_model(model)
        tt_keys, tt_flags, tt_values, tt_moves = train._alloc_tt_pool(
            1, train._TT_SIZE
        )
        # Exact terminal draw (0.5) and 2-ply forced draw (0.5).
        nb_sw = train._search_value_nb(
            train._U64((1 << 8) | (1 << 10)),
            train._U64(1 << 16),
            train._U64(0),
            1, 0.0, 1.0, 1.0, *prepared,
            tt_keys[0], tt_flags[0], tt_values[0], tt_moves[0],
        )
        self.assertEqual(nb_sw, 0.5)
        tt_keys[0].fill(0)
        nb_sl = train._search_value_nb(
            train._U64(1 << 24),
            train._U64(1 << 48),
            train._U64(0),
            2, 0.0, 1.0, 1.0, *prepared,
            tt_keys[0], tt_flags[0], tt_values[0], tt_moves[0],
        )
        self.assertEqual(nb_sl, 0.5)
        # Close discounts must not collide in _tt_key_nb.
        s_cf = pr.initial_position("c", "f")
        k1 = int(train._tt_key_nb(train._U64(s_cf[0]), train._U64(s_cf[1]), train._U64(0), 3, 0.5))
        k2 = int(train._tt_key_nb(train._U64(s_cf[0]), train._U64(s_cf[1]), train._U64(0), 3, 0.5 + 9e-7))
        self.assertNotEqual(k1, k2)
        states = [
            pr.initial_position("a", "a"),
            pr.initial_position("d", "e"),
            pr.initial_position("g", "b"),
            # En passant available (White e5, Black d5->ep d6)
            (1 << (4 * 8 + 4), 1 << (4 * 8 + 3), 1 << (5 * 8 + 3)),
            # Unstoppable passer (White a6, Black h7)
            (1 << (5 * 8 + 0), 1 << (6 * 8 + 7), 0),
            # Stalemate (White a2 blocked by Black a3)
            (1 << (1 * 8 + 0), 1 << (2 * 8 + 0), 0),
        ]
        for state in states:
            for wd in (0.0, 0.02):
                discount = 1.0 - wd
                tt_keys[0].fill(0)
                nb_val = train._search_value_nb(
                    train._U64(state[0]),
                    train._U64(state[1]),
                    train._U64(state[2]),
                    3,
                    0.0,
                    1.0,
                    discount,
                    *prepared,
                    tt_keys[0],
                    tt_flags[0],
                    tt_values[0],
                    tt_moves[0],
                )
                py_val = ai._search_value(
                    model, *state, 3, 0.0, 1.0, discount=discount
                )
                self.assertAlmostEqual(nb_val, py_val, delta=1e-9)

    @unittest.skipUnless(train._HAS_NUMBA, "requires NumPy and Numba")
    def test_fit_numpy_arrays_matches_fit_numpy(self) -> None:
        import numpy as np

        model_a = ai.ValueNetwork.create(hidden_dim=4, seed=203)
        model_b = ai.ValueNetwork.from_dict(model_a.to_dict())
        adam_a = train.AdamOptimizer(model_a)
        adam_b = train.AdamOptimizer(model_b)
        rng_ex = random.Random(204)
        examples = [
            train.TrainingExample(
                tuple(rng_ex.uniform(-1.0, 1.0) for _ in range(ai.FEATURE_DIM)),
                rng_ex.random(),
            )
            for _ in range(20)
        ]
        loss_a = train._fit_numpy(
            model_a,
            examples,
            epochs=2,
            batch_size=8,
            learning_rate=0.01,
            l2=1e-4,
            rng=random.Random(205),
            optimizer=adam_a,
        )
        feats = np.asarray([e.features for e in examples], dtype=np.float64)
        outs = np.asarray([e.outcome for e in examples], dtype=np.float64)
        weights = [
            np.asarray(model_b.hidden_weights, dtype=np.float64),
            np.asarray(model_b.hidden_bias, dtype=np.float64),
            np.asarray(model_b.hidden2_weights, dtype=np.float64),
            np.asarray(model_b.hidden2_bias, dtype=np.float64),
            np.asarray(model_b.output_weights, dtype=np.float64),
            [float(model_b.output_bias)],
        ]
        opt_arr = [
            np.asarray(adam_b.m_hidden_w, dtype=np.float64),
            np.asarray(adam_b.v_hidden_w, dtype=np.float64),
            np.asarray(adam_b.m_hidden_b, dtype=np.float64),
            np.asarray(adam_b.v_hidden_b, dtype=np.float64),
            np.asarray(adam_b.m_hidden2_w, dtype=np.float64),
            np.asarray(adam_b.v_hidden2_w, dtype=np.float64),
            np.asarray(adam_b.m_hidden2_b, dtype=np.float64),
            np.asarray(adam_b.v_hidden2_b, dtype=np.float64),
            np.asarray(adam_b.m_output_w, dtype=np.float64),
            np.asarray(adam_b.v_output_w, dtype=np.float64),
            [float(adam_b.m_output_b)],
            [float(adam_b.v_output_b)],
        ]
        loss_b, steps_b = train._fit_numpy_arrays(
            feats,
            outs,
            weights,
            opt_arr,
            epochs=2,
            batch_size=8,
            learning_rate=0.01,
            l2=1e-4,
            rng=random.Random(205),
        )
        self.assertAlmostEqual(loss_a, loss_b, places=12)
        self.assertEqual(steps_b, adam_a.steps)
        self.assertTrue(
            np.allclose(weights[0], model_a.hidden_weights, atol=1e-12)
        )
        self.assertAlmostEqual(weights[5][0], model_a.output_bias, places=12)

    @unittest.skipUnless(train._HAS_NUMBA, "requires NumPy and Numba")
    def test_train_softmax_and_ema_smoke(self) -> None:
        model, history = train.train(
            generations=2,
            games_per_generation=2,
            hidden_dim=2,
            exploration="softmax",
            temperature_start=0.12,
            temperature_end=0.02,
            ema_decay=0.5,
            seed=206,
            replay_size=200,
            replay_sample=100,
        )
        self.assertEqual(len(history), 2)
        self.assertTrue(math.isfinite(history[-1].loss))
        self.assertEqual(model.hidden_dim, 2)
        # Tiny softmax temperature must stay greedy past ply 10 (no upward jump).
        prepared = train._prepare_model(model)
        res_g = train._simulate_games_accel(
            prepared, [0, 1], [0, 1], [11, 22], 0.0, 0.9, 1.0, 1, 40,
            parallel=False, temperature=0.0,
        )
        res_t = train._simulate_games_accel(
            prepared, [0, 1], [0, 1], [11, 22], 0.0, 0.9, 1.0, 1, 40,
            parallel=False, temperature=1e-9,
        )
        self.assertTrue((res_g[3] == res_t[3]).all())
        for g in range(2):
            c = int(res_g[3][g])
            self.assertTrue((res_g[0][g, :c] == res_t[0][g, :c]).all())
        with self.assertRaises(ValueError):
            train.train(
                generations=1,
                games_per_generation=1,
                hidden_dim=2,
                exploration="softmax",
                dedupe_replay=True,
                seed=207,
            )

    def test_train_dedupe_replay_and_ema_pure_path(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            ckpt_dir = Path(directory) / "ckpts"
            model, history = train.train(
                generations=2,
                games_per_generation=2,
                hidden_dim=2,
                dedupe_replay=True,
                ema_decay=0.5,
                seed=208,
                replay_size=200,
                replay_sample=100,
                checkpoint_dir=ckpt_dir,
                checkpoint_every=2,
            )
            self.assertEqual(len(history), 2)
            self.assertTrue(math.isfinite(history[-1].loss))
            self.assertEqual(model.hidden_dim, 2)
            ckpt_model = ai.ValueNetwork.load(ckpt_dir / "model_gen000002.json")
            self.assertEqual(ckpt_model.hidden_weights, model.hidden_weights)
            self.assertEqual(ckpt_model.output_bias, model.output_bias)
