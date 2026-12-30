"""Algebra and state isolation only. No model or training backend."""

from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import math
import unittest
from unittest.mock import Mock

from model_posttraining.discovery import (
    Annotation, ConstraintPolicy, Measurement, Pair, Probe, acquire, constrain,
)


def probe(name="g", suffix="0"):
    family = name + suffix
    return Probe(name, "train", (family,), sha256(family.encode()).hexdigest(),
                 0.125, 0.5, 0.125, 2.0)


def policy(**changes):
    return replace(ConstraintPolicy("a" * 64, "b" * 64, (probe(),), 1, 2., 3., 1, 4), **changes)


def step(settings, nll=0.5, previous=None):
    group, = settings.probes
    return constrain(settings, dpo_loss=math.log(2), dpo_gradient=(-0.5,),
                     observed={group.name: Measurement(group.target_sha256, nll, (1.,))},
                     checkpoint=previous.checkpoint if previous else None,
                     checkpoint_sha256=previous.report["checkpoint_sha256"] if previous else None)


class ConstraintTests(unittest.TestCase):
    def test_detached_dual_derivative_against_centered_difference(self):
        result = step(policy())
        self.assertEqual(result.report["ceilings"], {"g": 0.25})
        self.assertEqual(result.report["dual"], {"g": 0.5})
        self.assertEqual(result.action, "apply_gradient")

        def loss(x):
            return math.log1p(math.exp(-x)) + 2 * 0.5 * max(0, (x + 1)**2 / 2 - 0.25)

        self.assertAlmostEqual(result.loss, loss(0))
        delta = 1e-5
        self.assertAlmostEqual(result.gradient[0], (loss(delta) - loss(-delta)) / (2 * delta))

    def test_invalid_anchor_is_excluded_and_unsupported_group_holds(self):
        only_parent = replace(probe(), anchor_nll=None)
        settings = policy(probes=(only_parent,))
        self.assertEqual(step(settings).report["ceilings"], {"g": 0.625})
        for unsupported in (replace(settings, min_families=2),
                            policy(probes=(replace(only_parent, parent_nll=None),))):
            result = step(unsupported)
            self.assertEqual(result.action, "retain_parent")
            self.assertIsNone(result.gradient)
            self.assertEqual(result.report["unsupported"], ["g"])

    def test_disjoint_groups_accumulate_independent_gradients(self):
        second = replace(probe("h"), weight=1.)
        settings = policy(probes=(probe(), second))
        observed = {"g": Measurement(probe().target_sha256, 0.5, (1., 0.)),
                    "h": Measurement(second.target_sha256, 0.75, (2., -1.))}
        result = constrain(settings, dpo_loss=1., dpo_gradient=(0., 0.), observed=observed)
        self.assertEqual(result.report["dual"], {"g": 0.5, "h": 1.0})
        self.assertEqual(result.loss, 1.75)
        self.assertEqual(result.gradient, (3., -1.))
        overlap = replace(second, families=probe().families)
        with self.assertRaisesRegex(ValueError, "overlapping"):
            constrain(policy(probes=(probe(), overlap)), dpo_loss=1.,
                      dpo_gradient=(0., 0.), observed=observed)

    def test_interval_mean_streak_reset_saturation_and_stop(self):
        settings = policy(interval=2, cap=0.9, patience=3)
        first = step(settings)
        self.assertEqual(first.report["dual"], {"g": 0.})
        second = step(settings, 0.75, first)
        self.assertEqual(second.report["dual"], {"g": 0.75})
        self.assertEqual(second.checkpoint, step(settings, 0.75, first).checkpoint)
        reset = step(settings, 0.25, second)
        self.assertEqual(reset.gradient, (-0.5,))
        fourth = step(settings, 1., reset)
        self.assertEqual(fourth.report["saturated"], ["g"])
        stopped = step(settings, 1., step(settings, 1., fourth))
        self.assertEqual(stopped.action, "retain_parent")
        self.assertEqual(stopped.report["persistent"], ["g"])
        self.assertIsNone(stopped.gradient)
        with self.assertRaisesRegex(ValueError, "stopped"):
            step(settings, 1., stopped)

    def test_binding_and_input_validation(self):
        first = step(policy())
        for changed in (policy(eta=1.), policy(anchor_sha256="c" * 64),
                        policy(probes=(replace(probe(), tolerance=0.2),))):
            with self.assertRaisesRegex(ValueError, "identity"):
                step(changed, previous=first)
        with self.assertRaisesRegex(ValueError, "digest"):
            step(policy(), previous=replace(first, checkpoint=first.checkpoint + b" "))
        for invalid in (policy(patience=0), policy(cap=math.inf), policy(min_families=True),
                        policy(probes=(replace(probe(), split="test"),))):
            with self.assertRaises(ValueError):
                step(invalid)
        for invalid in (Measurement("c" * 64, 0.5, (1.,)),
                        Measurement(probe().target_sha256, 0.5, (1., 2.)),
                        Measurement(probe().target_sha256, math.nan, (1.,))):
            with self.assertRaises(ValueError):
                constrain(policy(), dpo_loss=1., dpo_gradient=(1.,), observed={"g": invalid})


def pair(name):
    return Pair(name, "family-" + name, "group", "train", 1.)


def state():
    return {"adapter": {"rank": 2, "loss": [1., 0.25]}, "optimizer": {"step": 3},
            "rng": {"index": 5}, "sampler": {"cursor": 2}}


def evaluate(snapshot, panel):
    return {p.name: Measurement(p.target_sha256, value)
            for p, value in zip(panel, snapshot["adapter"]["loss"], strict=True)}


class AcquisitionTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.args = {
            "pool": (pair("risk"), pair("safe")),
            "pilot": tuple(Annotation(pair(str(i)), verdict) for i, verdict in enumerate(
                ["left", "left", "left", "right", "tie", "discard"])),
            "panels": tuple((replace(probe("g", i), tolerance=0.875), probe("h", i)) for i in "01"),
            "lagging": frozenset({"g"}), "snapshot": state(), "evaluate": evaluate,
            "virtual_step": self.virtual, "round_index": 0, "size": 1,
            "seed": 5, "max_simulations": 4, "min_families": 1,
        }

    def virtual(self, trial, candidate, choice):
        self.assertEqual(trial, state())
        self.calls.append((candidate.pair_id, choice))
        trial["optimizer"]["step"] += 1
        trial["sampler"]["cursor"] += 1
        trial["rng"]["index"] += 1
        if candidate.pair_id == "risk":
            trial["adapter"]["loss"] = [0.2, 0.25 if choice == "left" else 1.25]
        else:
            trial["adapter"]["loss"] = [0.6 if choice == "left" else 1.2, 0.25]

    def test_signed_gains_worst_risk_and_disposable_states(self):
        original = deepcopy(self.args["snapshot"])
        result = acquire(**self.args)
        safe, risk = result["pool"]
        self.assertEqual(self.args["snapshot"], original)
        self.assertEqual(self.calls, [("risk", "left"), ("risk", "right"),
                                      ("safe", "left"), ("safe", "right")])
        self.assertEqual(result["requested"], ["safe"])
        self.assertEqual(result["pilot_labels"], 6)
        self.assertEqual(result["pilot_minutes"], 6.)
        self.assertEqual(result["requested_minutes"], 1.)
        self.assertEqual(result["simulations"], 4)
        self.assertEqual(safe["p_left"], 0.75)
        self.assertAlmostEqual(safe["gain"]["right"], -0.2)
        self.assertAlmostEqual(safe["score"], 0.75 * 0.4 - 0.25 * 0.2 - 0.2)
        self.assertAlmostEqual(risk["score"], 0.8 - 1.0)
        self.assertEqual(result["exploration"], [])

    def test_uniform_quota_carries_across_batches_and_panel_rotation(self):
        args = dict(self.args, pool=tuple(pair(f"sample{i}") for i in range(10)),
                    max_simulations=20, size=6, prior_requests=4, round_index=1)
        first = acquire(**args)
        second = acquire(**{**args, "pool": tuple(reversed(args["pool"]))})
        self.assertEqual(first, second)
        self.assertEqual(first["panel"], 1)
        self.assertEqual(first["targets"]["g"], probe("g", "1").target_sha256)
        self.assertEqual(len(first["exploration"]), 1)
        self.assertEqual(len(set(first["requested"])), 6)
        self.assertIn(first["exploration"][0], first["requested"])

    def test_preflight_fails_before_backend_calls(self):
        evaluator = Mock(side_effect=AssertionError)
        for changes in ({"max_simulations": 3}, {"pool": (replace(pair("a"), split="test"),)},
                        {"pool": (replace(pair("a"), family="h0"),)}, {"pool": (pair("0"),)},
                        {"pilot": ()}, {"pool": (replace(pair("a"), review_minutes=0),)},
                        {"panels": self.args["panels"] * 2}, {"snapshot": {}}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                acquire(**{**self.args, "evaluate": evaluator, **changes})
        evaluator.assert_not_called()
        self.assertFalse(self.calls)

    def test_rejects_rank_change_and_discards_failed_virtual_step(self):
        def change_rank(trial, pair, side):
            trial["adapter"]["rank"] += 1

        def fail(trial, pair, side):
            trial.clear()
            raise RuntimeError("interrupted")

        for function, error in ((change_rank, ValueError), (fail, RuntimeError)):
            with self.assertRaises(error):
                acquire(**{**self.args, "virtual_step": function})
            self.assertEqual(self.args["snapshot"], state())
