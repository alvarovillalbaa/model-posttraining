"""T2 assistant-target behavior with explicit real CPU backend packages."""

from dataclasses import replace
from hashlib import sha256
import json
import math
import unittest
from unittest.mock import patch

import model_architectures as model
import model_data as packing
import model_pretraining as optimizer
from model_posttraining import SFTBackend, run_sft


def digest(raw):
    return sha256(raw).hexdigest()


class SFTTests(unittest.TestCase):
    def setUp(self):
        self.parameters = model.make_parameters(16, 10, seed=9)
        self.tokenizer = {"revision": "authored/v1", "sha256": "a" * 64}
        raw = json.dumps({"schema": "token-vocabulary/v1", "vocab_size": 16, "special_ids": {
            "system": 0, "user": 1, "assistant": 2, "end": 3, "pad": 4, "start": 5, "bos": 6,
        }}).encode()
        self.vocab = packing.load_tokenizer_artifact(raw, expected_sha256=digest(raw),
                                                    revision=self.tokenizer["revision"])
        self.base = model.serialize_model(self.parameters, self.tokenizer)
        self.policy = packing.PackingPolicy(10, 10, include_bos=True)
        self.config = optimizer.RunConfig(total_updates=4, warmup_updates=0, batch_size=1, accumulation_steps=2)
        self.backend = SFTBackend(model, packing, optimizer, "b" * 64)
        self.train = (self.chat("fit1", (7,)), self.chat("fit2", (8,)))
        self.heldout = (self.chat("eval", (9,)),)

    def chat(self, name, user, answer=(12, 13)):
        return packing.ChatExample(name, (packing.ChatMessage("user", user),
                                           packing.ChatMessage("assistant", answer)))

    def run_fit(self, **override):
        args = {"base_model": self.base, "base_sha256": digest(self.base), "tokenizer": self.tokenizer,
                "vocabulary_artifact": self.vocab, "training": self.train, "heldout": self.heldout,
                "policy": self.policy, "config": self.config, "backend": self.backend}
        return run_sft(**{**args, **override})

    def test_uniform_head_and_assistant_target_count(self):
        zeros = replace(self.parameters, values=(0.0,) * len(self.parameters.values))
        raw = model.serialize_model(zeros, self.tokenizer)
        result = self.run_fit(base_model=raw, base_sha256=digest(raw), until_update=1)
        before = result.report["heldout_before"]
        self.assertEqual(before["targets"], 2)
        self.assertAlmostEqual(before["loss_sum_nats"], 2 * math.log(16))
        self.assertAlmostEqual(before["loss_nats_per_target"], math.log(16))
        self.assertEqual(result.report["training_targets_seen"], 4)
        self.assertEqual(result.report["identity"]["base_sha256"], digest(raw))

    def test_masked_user_tokens_still_supply_context(self):
        a = self.run_fit(until_update=1)
        b = self.run_fit(until_update=1, heldout=(self.chat("eval", (10,)),))
        self.assertEqual(a.report["heldout_before"]["targets"], b.report["heldout_before"]["targets"])
        self.assertNotEqual(a.report["heldout_before"]["loss_sum_nats"], b.report["heldout_before"]["loss_sum_nats"])

    def test_objective_weight_is_the_total_targets_across_unequal_blocks(self):
        zeros = replace(self.parameters, values=(0.0,) * len(self.parameters.values))
        base = model.serialize_model(zeros, self.tokenizer)
        training = (self.chat("short", (7,), (12,)), self.chat("long", (8,), (12, 13, 14)))
        result = self.run_fit(base_model=base, base_sha256=digest(base), training=training, until_update=1)
        checkpoint = optimizer.inspect_checkpoint(result.checkpoint, expected_sha256=digest(result.checkpoint))
        bias = next(section for section in model.parameter_sections(zeros) if section.name == "bias")
        # Token 13 appears once in four targets. Only the output biases have nonzero gradients.
        mean_gradient = 1 / 16 - 1 / 4
        self.assertEqual(result.report["training_targets_seen"], 4)
        self.assertAlmostEqual(checkpoint["state"]["adam_m"][bias.start + 13],
                               (1 - self.config.beta1) * mean_gradient, places=15)

    def test_each_scoring_phase_checks_the_audited_count_before_serializing(self):
        evaluate = model.evaluate
        for phase, wrong_count in (("training", 1), ("heldout_before", 3), ("heldout_after", 2.0)):
            def evaluate_with_wrong_count(tokens, positions, mask, targets, params, *, gradient):
                actual = evaluate(tokens, positions, mask, targets, params, gradient=gradient)
                if gradient:
                    current_phase = "training"
                else:
                    current_phase = "heldout_before" if params == self.parameters else "heldout_after"
                return replace(actual, count=wrong_count) if current_phase == phase else actual

            with self.subTest(phase=phase):
                with (patch.object(model, "evaluate", evaluate_with_wrong_count),
                      patch.object(model, "serialize_model", wraps=model.serialize_model) as serialize):
                    with self.assertRaisesRegex(ValueError, "SFT target count differs from the audited block"):
                        self.run_fit(until_update=1)
                    serialize.assert_not_called()

    def test_resume_reproduces_checkpoint_model_and_exact_lineage(self):
        partial = self.run_fit(until_update=2)
        full = self.run_fit()
        resumed = self.run_fit(checkpoint=partial.checkpoint, checkpoint_sha256=digest(partial.checkpoint))
        self.assertEqual(full, resumed)
        self.assertNotEqual(full.model, self.base)
        export = model.load_model(full.model, expected_sha256=digest(full.model), expected_tokenizer=self.tokenizer)
        self.assertEqual(export.checkpoint_sha256, digest(full.checkpoint))
        self.assertEqual(export.run_identity_sha256, full.report["run_identity_sha256"])
        self.assertEqual(optimizer.inspect_checkpoint(full.checkpoint,
                         expected_sha256=digest(full.checkpoint))["identity"]["caller"]["base_sha256"],
                         digest(self.base))

    def test_resume_rejects_changed_heldout_policy_backend_or_base(self):
        partial = self.run_fit(until_update=2)
        new_base = model.serialize_model(model.make_parameters(16, 10, seed=10), self.tokenizer)
        cases = (
            {"heldout": (self.chat("different", (10,)),)},
            {"training": (self.chat("different", (10,)), self.train[1])},
            {"policy": replace(self.policy, padding_side="left")},
            {"backend": replace(self.backend, source_sha256="c" * 64)},
            {"base_model": new_base, "base_sha256": digest(new_base)},
        )
        for overrides in cases:
            with self.subTest(field=next(iter(overrides))), self.assertRaisesRegex(ValueError, "identity mismatch"):
                self.run_fit(checkpoint=partial.checkpoint, checkpoint_sha256=digest(partial.checkpoint), **overrides)
        with self.assertRaisesRegex(ValueError, "target precedes"):
            self.run_fit(checkpoint=partial.checkpoint, checkpoint_sha256=digest(partial.checkpoint), until_update=1)

    def test_base_tokenizer_projection_and_checkpoint_pins(self):
        for overrides, message in (
            ({"base_sha256": "0" * 64}, "base model SHA-256 mismatch"),
            ({"tokenizer": {**self.tokenizer, "sha256": "0" * 64}}, "tokenizer identity mismatch"),
            ({"vocabulary_artifact": replace(self.vocab, revision="other/v1")}, "projection disagrees"),
            ({"backend": replace(self.backend, source_sha256=None)}, "backend source SHA-256"),
            ({"checkpoint": b"bad"}, "checkpoint bytes and SHA-256"),
            ({"checkpoint": b"bad", "checkpoint_sha256": "0" * 64}, "checkpoint content hash"),
        ):
            with self.subTest(field=next(iter(overrides))), self.assertRaisesRegex(ValueError, message):
                self.run_fit(**overrides)

    def test_split_mask_truncation_and_update_bounds(self):
        for overrides, message in (
            ({"heldout": (replace(self.train[0], example_id="renamed"),)}, "heldout split"),
            ({"heldout": (replace(self.heldout[0], example_id="fit1"),)}, "heldout split"),
            ({"training": (self.train[0], self.chat("empty", (8,), ()))}, "assistant-content target"),
            ({"policy": replace(self.policy, max_example_tokens=2)}, "without truncation"),
            ({"policy": replace(self.policy, supervise_message_end=True)}, "without message ends"),
            ({"until_update": True}, "target update"),
            ({"config": replace(self.config, total_updates=33)}, "budget of 1"),
        ):
            with self.subTest(field=next(iter(overrides))), self.assertRaisesRegex(ValueError, message):
                self.run_fit(**overrides)

    def test_split_rejects_same_supervised_work_with_unscored_suffixes_before_training_or_resume(self):
        short = self.chat("training", (7,), (12,))
        longer = packing.ChatExample("heldout", (*short.messages, packing.ChatMessage("user", (9,))))
        for pad_side in ("left", "right"):
            policy = replace(self.policy, padding_side=pad_side)
            for resume in (False, True):
                options = {"checkpoint": b"opaque", "checkpoint_sha256": digest(b"opaque")} if resume else {}
                with self.subTest(padding_side=pad_side, resume=resume), patch.object(
                    optimizer, "Trainer", side_effect=AssertionError("split validation must precede optimizer use"),
                ) as trainer:
                    trainer.restore.side_effect = AssertionError("split validation must precede checkpoint restore")
                    with self.assertRaisesRegex(ValueError, "heldout split.*same supervised work"):
                        self.run_fit(training=(short,), heldout=(longer,), policy=policy, **options)
                    trainer.assert_not_called()
                    trainer.restore.assert_not_called()

    def test_matching_context_with_a_different_supervised_label_is_distinct_work(self):
        first, second = self.chat("first", (7,), (12,)), self.chat("second", (7,), (13,))
        report = self.run_fit(training=(first,), heldout=(second,), until_update=1).report
        self.assertEqual(report["heldout_before"]["targets"], 1)
        self.assertEqual(report["completed_updates"], 1)

    def test_rejects_native_checkpoint_inside_gradient_accumulation(self):
        checked = self.run_fit(until_update=1)
        layout = packing.pack_examples(self.train, vocabulary=self.vocab.vocabulary,
                                       policy=self.policy, artifact=self.vocab)
        records = [{"id": f"block/{i}", "payload": {
            "token_ids": block.token_ids, "position_ids": block.position_ids,
            "attention_mask": block.attention_mask, "targets": block.targets,
        }} for i, block in enumerate(layout.blocks)]

        def objective(values, batch, _rng):
            block = batch[0]["payload"]
            result = model.evaluate(block["token_ids"], block["position_ids"], block["attention_mask"],
                                    block["targets"], replace(self.parameters, values=values))
            return optimizer.ObjectiveResult(result.loss_sum, result.count, result.gradient)

        native = optimizer.Trainer(self.parameters.values, records, objective, config=self.config,
                                   context=checked.report["identity"])
        native.step()
        checkpoint = native.checkpoint_bytes()
        self.assertEqual(native.state["pending_microbatches"], 1)
        with self.assertRaisesRegex(ValueError, "completed optimizer-update boundary"):
            self.run_fit(checkpoint=checkpoint, checkpoint_sha256=digest(checkpoint))
