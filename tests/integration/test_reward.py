"""T2. Reward-weighted gradients, replay, and provenance using portable CPU weights."""

from dataclasses import replace
import json
import math
import unittest

from . import test_sft
from model_posttraining.reward import Rollout, run_reward


class RewardTests(unittest.TestCase):
    def setUp(self):
        fixture = test_sft.SFTTests()
        fixture.setUp()
        self.params = replace(fixture.parameters, values=(0.,) * len(fixture.parameters.values))
        self.backend = fixture.backend
        base = self.backend.architecture.serialize_model(self.params, fixture.tokenizer)
        self.training = (Rollout("high", (7,), (12,), 1, "1" * 64),
                         Rollout("low", (7,), (13, 13), -1, "2" * 64))
        self.options = dict(base_model=base, base_sha256=test_sft.digest(base), tokenizer=fixture.tokenizer,
                            vocabulary_artifact=fixture.vocab, config=fixture.config, backend=fixture.backend,
                            training=self.training, heldout=(Rollout("held", (8,), (12,), 0, "3" * 64),),
                            environment_sha256="e" * 64, evaluator_sha256="f" * 64,
                            policy=fixture.policy, temperature=1.)

    def fit(self, **kw):
        return run_reward(**{**self.options, **kw})

    def test_exact_first_moment_is_sequence_weighted(self):
        result = self.fit(until_update=1)
        state = json.loads(result.checkpoint)["state"]
        bias = self.backend.architecture.parameter_sections(self.params)[-1]
        share = 1 / (1 + math.exp(-2))
        for token, fraction in ((12, share), (13, 1 - share)):
            expected = (1 - self.options["config"].beta1) * (1/16 - fraction)
            self.assertAlmostEqual(state["adam_m"][bias.start + token], expected)
        self.assertEqual(result.report["training_rollouts_seen"], 2)

    def test_resume_and_changed_contract(self):
        partial = self.fit(until_update=2)
        pins = dict(checkpoint=partial.checkpoint, checkpoint_sha256=partial.report["checkpoint_sha256"])
        result = self.fit(**pins)
        self.assertEqual(result, self.fit())
        self.backend.architecture.load_model(result.model, expected_sha256=result.report["model_sha256"],
                                             expected_tokenizer=self.options["tokenizer"])
        for change in ({"environment_sha256": "0"*64}, {"evaluator_sha256": "0"*64}, {"temperature": 2},
                       {"training": (replace(self.training[0], reward=0), self.training[1])}):
            with self.assertRaises(ValueError):
                self.fit(**pins, **change)

    def test_rejects_bad_rewards_duplicate_traces_and_heldout_overlap(self):
        for reward in (True, math.nan, 2):
            with self.assertRaises(ValueError):
                self.fit(training=[replace(self.training[0], reward=reward)])
        for row in (replace(self.training[0], prompt=(9,), episode_id="another"),
                    replace(self.training[0], trace_sha256="0"*64, episode_id="another")):
            with self.assertRaises(ValueError):
                self.fit(heldout=[row])
