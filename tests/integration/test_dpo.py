"""T2 direct preference optimization against the real packing and CPU backend."""

from dataclasses import replace
from decimal import Decimal, localcontext
from hashlib import sha256
import json
import math
import unittest
from unittest.mock import patch

import model_architectures as model
import model_data as packing
import model_pretraining as optimizer
from model_posttraining import SFTBackend, TokenizedPreference, run_dpo
from model_posttraining.dpo import _loss_scale


class DPOTests(unittest.TestCase):
    def setUp(self):
        self.parameters = model.make_parameters(16, 10, dimension=2, seed=9)
        self.tokenizer = {"revision": "authored/v1", "sha256": "a" * 64}
        raw = json.dumps({"schema": "token-vocabulary/v1", "vocab_size": 16, "special_ids": {
            "system": 0, "user": 1, "assistant": 2, "end": 3, "pad": 4, "start": 5, "bos": 6,
        }}).encode()
        self.vocab = packing.load_tokenizer_artifact(raw, expected_sha256=sha256(raw).hexdigest(),
                                                    revision=self.tokenizer["revision"])
        self.base = model.serialize_model(self.parameters, self.tokenizer)
        self.policy = packing.PackingPolicy(10, 10, include_bos=True, supervise_message_end=True)
        self.config = optimizer.RunConfig(total_updates=4, warmup_updates=0, batch_size=2, accumulation_steps=2)
        self.backend = SFTBackend(model, packing, optimizer, "b" * 64)
        # Include a strict prefix and unequal lengths to expose EOS or averaging bugs.
        self.training = (TokenizedPreference("train", (7,), (12,), (12, 13), "c" * 64),
                         TokenizedPreference("train2", (8,), (12,), (13,), "d" * 64),
                         TokenizedPreference("train3", (11,), (12,), (13,), "e" * 64))
        self.heldout = (TokenizedPreference("heldout", (9,), (12,), (12, 13), "f" * 64),)

    def fit(self, **override):
        args = {"base_model": self.base, "base_sha256": sha256(self.base).hexdigest(),
                "tokenizer": self.tokenizer, "vocabulary_artifact": self.vocab, "training": self.training,
                "heldout": self.heldout, "policy": self.policy, "config": self.config,
                "backend": self.backend, "beta": 0.7}
        return run_dpo(**{**args, **override})

    def test_branches_sum_token_log_probs_and_supervise_exactly_one_end(self):
        zero = replace(self.parameters, values=(0.0,) * len(self.parameters.values))
        raw = model.serialize_model(zero, self.tokenizer)
        report = self.fit(base_model=raw, base_sha256=sha256(raw).hexdigest(), until_update=1).report
        before = report["heldout_before"]
        row, = before["records"]
        self.assertAlmostEqual(before["loss_nats_per_pair"], math.log(2))
        self.assertEqual((row["chosen_targets"], row["rejected_targets"]), (2, 3))
        self.assertAlmostEqual(row["chosen_logp"], -2 * math.log(16))
        self.assertAlmostEqual(row["rejected_logp"], -3 * math.log(16))
        self.assertEqual(row["relative_margin"], 0)
        self.assertEqual(report["training_pairs_seen"], 3)

    def test_backend_target_counts_must_match_each_audited_branch(self):
        reference = model.serialize_model(model.make_parameters(16, 10, dimension=3, seed=20), self.tokenizer)
        fitted = self.fit(until_update=1, reference_model=reference, reference_sha256=sha256(reference).hexdigest())
        after = model.load_model(fitted.model, expected_sha256=fitted.report["model_sha256"],
                                 expected_tokenizer=self.tokenizer).parameters
        original = model.evaluate
        for phase in ("reference", "training", "adapted heldout", "count type"):
            seen = []

            def evaluate(tokens, positions, visibility, targets, params, *, gradient):
                affected = ((phase == "reference" and params.dimension == 3)
                            or (phase == "training" and gradient and 13 in targets)
                            or (phase == "adapted heldout" and not gradient and params == after))
                if affected:
                    seen.append(phase)
                    targets = tuple(packing.IGNORE_TARGET if token == self.vocab.vocabulary.end_id else token
                                    for token in targets)
                result = original(tokens, positions, visibility, targets, params, gradient=gradient)
                if phase == "count type":
                    seen.append(phase)
                    return replace(result, count=float(result.count))
                return result

            with self.subTest(phase=phase), patch.object(model, "evaluate", evaluate):
                with self.assertRaisesRegex(ValueError, "target count differs from the audited"):
                    self.fit(until_update=1, reference_model=reference, reference_sha256=sha256(reference).hexdigest())
                self.assertEqual(seen, [phase])

    def test_analytic_gradient_matches_independent_finite_differences(self):
        pair = self.training[0]
        base, architecture = self.parameters, model
        reference = model.make_parameters(16, 11, dimension=3, seed=20)
        reference_raw = model.serialize_model(reference, self.tokenizer)
        captured = {}

        class ProbeTrainer(optimizer.Trainer):
            def __init__(self, initial, records, objective, **kwargs):
                values = list(initial)
                selected = next(section for section in architecture.parameter_sections(base) if section.name == "bias")
                values[selected.start + 13] += 0.17
                captured["result"] = objective(tuple(values), records, None)
                captured["values"] = values
                captured["index"] = selected.start + 13
                super().__init__(initial, records, objective, **kwargs)

        class ProbeBackend:
            Trainer = ProbeTrainer
            ObjectiveResult = optimizer.ObjectiveResult
            digest = staticmethod(optimizer.digest)

        self.fit(training=(pair,), beta=0.7, until_update=1, backend=replace(self.backend, optimizer=ProbeBackend),
                 reference_model=reference_raw, reference_sha256=sha256(reference_raw).hexdigest())

        def logp(answer, params):
            prefix = [6, 1, 7, 3, 2]
            total = 0.0
            for token in (*answer, 3):
                logits = architecture.forward(tuple(prefix), params).logits[-1]
                total += logits[token] - math.log(sum(math.exp(value) for value in logits))
                prefix.append(token)
            return total

        def loss(values):
            params = replace(base, values=tuple(values))
            policy_gap = logp(pair.chosen, params) - logp(pair.rejected, params)
            reference_gap = logp(pair.chosen, reference) - logp(pair.rejected, reference)
            return math.log1p(math.exp(-0.7 * (policy_gap - reference_gap)))

        values, index = captured["values"], captured["index"]
        left, right = values[:], values[:]
        left[index] -= 1e-5
        right[index] += 1e-5
        result = captured["result"]
        self.assertEqual(result.count, 1)
        self.assertAlmostEqual(result.loss_sum, loss(values), places=12)
        self.assertAlmostEqual(result.gradient[index], (loss(right) - loss(left)) / 2e-5, places=9)

    def test_pair_order_changes_update_direction(self):
        pair = self.training[1]
        heldout = (replace(self.heldout[0], rejected=pair.rejected),)
        reversed_pair = replace(pair, chosen=pair.rejected, rejected=pair.chosen)
        prefer = self.fit(training=(pair,), heldout=heldout, until_update=1)
        reject = self.fit(training=(reversed_pair,), heldout=heldout, until_update=1)
        self.assertGreater(prefer.report["heldout_after"]["records"][0]["relative_margin"], 0)
        self.assertLess(reject.report["heldout_after"]["records"][0]["relative_margin"], 0)

    def test_resume_equivalence_and_source_binding_for_both_splits(self):
        initial = self.fit(until_update=2)
        checkpoint = {"checkpoint": initial.checkpoint, "checkpoint_sha256": sha256(initial.checkpoint).hexdigest()}
        full = self.fit()
        self.assertEqual(full, self.fit(**checkpoint))
        for override in ({"beta": 0.8}, {"policy": replace(self.policy, padding_side="left")},
                         {"training": (replace(self.training[0], source_sha256="0" * 64), *self.training[1:])},
                         {"heldout": (replace(self.heldout[0], source_sha256="0" * 64),)},
                         {"heldout": (replace(self.heldout[0], rejected=(11,)),)},
                         {"backend": replace(self.backend, source_sha256="1" * 64)}):
            with self.subTest(field=next(iter(override))), self.assertRaisesRegex(ValueError, "identity mismatch"):
                self.fit(**checkpoint, **override)
        loaded = model.load_model(full.model, expected_sha256=full.report["model_sha256"],
                                  expected_tokenizer=self.tokenizer)
        self.assertNotEqual(loaded.parameters.values, self.parameters.values)
        self.assertEqual(loaded.checkpoint_sha256, sha256(full.checkpoint).hexdigest())
        self.assertEqual(loaded.run_identity_sha256, full.report["run_identity_sha256"])

    def test_invalid_resume_fails_before_any_model_scoring(self):
        partial = self.fit(until_update=2)
        checkpoint = {"checkpoint": partial.checkpoint, "checkpoint_sha256": partial.report["checkpoint_sha256"]}
        changed = (replace(self.heldout[0], source_sha256="0" * 64),)
        cases = (({"checkpoint_sha256": "0" * 64}, "checkpoint content hash mismatch"),
                 ({"heldout": changed}, "identity mismatch"),
                 ({"until_update": 1}, "target precedes the restored update"))
        for override, message in cases:
            with self.subTest(message=message), patch.object(model, "evaluate", wraps=model.evaluate) as evaluate:
                with self.assertRaisesRegex(ValueError, message):
                    self.fit(**{**checkpoint, **override})
                self.assertEqual(evaluate.call_count, 0)

    def test_independent_reference_resume_binds_bytes_and_checkpoint_roles(self):
        reference_params = model.make_parameters(16, 10, dimension=2, seed=21)
        reference = model.serialize_model(reference_params, self.tokenizer)
        reference_args = {"reference_model": reference, "reference_sha256": sha256(reference).hexdigest()}
        partial = self.fit(until_update=2, **reference_args)
        checkpoint = {"checkpoint": partial.checkpoint, "checkpoint_sha256": partial.report["checkpoint_sha256"]}
        full = self.fit(**reference_args)
        with patch.object(model, "evaluate", wraps=model.evaluate) as evaluate:
            self.assertEqual(full, self.fit(**checkpoint, **reference_args))
        reference_calls = [call for call in evaluate.call_args_list if call.args[-1] == reference_params]
        self.assertEqual(len(reference_calls), 2 * (len(self.training) + len(self.heldout)))
        self.assertTrue(all(call.kwargs["gradient"] is False for call in reference_calls))
        self.assertEqual(full.report["identity"]["base_sha256"], sha256(self.base).hexdigest())
        self.assertEqual(full.report["identity"]["reference_sha256"], reference_args["reference_sha256"])
        before, = full.report["heldout_before"]["records"]
        after, = full.report["heldout_after"]["records"]
        self.assertNotEqual(before["relative_margin"], 0)
        for field in ("reference_chosen_logp", "reference_rejected_logp"):
            self.assertEqual(before[field], after[field])
        # Changing just the artifact lineage leaves the weight vector and scores intact.
        reissued = model.serialize_model(reference_params, self.tokenizer, checkpoint_sha256="c" * 64,
                                         run_identity_sha256="d" * 64)
        for override in ({}, {"reference_model": reissued, "reference_sha256": sha256(reissued).hexdigest()},
                         {"base_model": reference, "base_sha256": reference_args["reference_sha256"],
                          "reference_model": self.base, "reference_sha256": sha256(self.base).hexdigest()}):
            with self.subTest(fields=tuple(override)), self.assertRaisesRegex(ValueError, "identity mismatch"):
                self.fit(**checkpoint, **override)

    def test_explicit_same_reference_preserves_the_default_result(self):
        self.assertEqual(self.fit(), self.fit(reference_model=self.base, reference_sha256=sha256(self.base).hexdigest()))

    def test_invalid_reference_artifacts_are_rejected_before_pair_processing(self):
        base_sha = sha256(self.base).hexdigest()
        cases = [(self.base, None, "together"), (None, base_sha, "together"),
                 (self.base, "0" * 64, "content hash mismatch"),
                 (b"{}", sha256(b"{}").hexdigest(), "portable model|weights/v1")]
        for params, tokenizer, message in (
                (self.parameters, {**self.tokenizer, "sha256": "c" * 64}, "tokenizer identity mismatch"),
                (model.make_parameters(17, 10, dimension=2), self.tokenizer, "reference vocabulary size"),
                (model.make_parameters(16, 9, dimension=2), self.tokenizer, "reference context"),
                (model.make_parameters(16, 10, dimension=9), self.tokenizer, "dimension")):
            raw = model.serialize_model(params, tokenizer)
            cases.append((raw, sha256(raw).hexdigest(), message))
        for raw, digest, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                self.fit(reference_model=raw, reference_sha256=digest, training=())

    def test_invalid_pairs_policy_budget_and_split_are_rejected(self):
        pair = self.training[0]
        cases = (
            ({"training": (replace(pair, rejected=pair.chosen),)}, "distinct"),
            ({"training": (replace(pair, rejected=()),)}, "nonempty"),
            ({"training": (replace(pair, chosen=(True,)),)}, "token"),
            ({"training": (replace(pair, source_sha256="stale"),)}, "SHA-256"),
            ({"training": (pair, pair)}, "unique"),
            ({"heldout": (replace(self.heldout[0], prompt=pair.prompt),)}, "disjoint"),
            ({"heldout": (replace(self.heldout[0], pair_id=pair.pair_id),)}, "disjoint"),
            ({"policy": replace(self.policy, supervise_message_end=False)}, "assistant"),
            ({"policy": replace(self.policy, max_example_tokens=6)}, "truncation"),
            ({"config": replace(self.config, total_updates=40)}, "micro-steps"),
            ({"beta": True}, "beta"),
            ({"beta": float("nan")}, "beta"),
            ({"base_sha256": "0" * 64}, "base model SHA-256"),
            ({"checkpoint": b"{}"}, "together"),
        )
        for override, message in cases:
            with self.subTest(override=override), self.assertRaisesRegex(ValueError, message):
                self.fit(**override)

    def test_large_margins_use_stable_logistic_loss(self):
        self.assertEqual(_loss_scale(1000, 0.5), (0.0, 0.0))
        self.assertEqual(_loss_scale(-1000, 0.5), (1000.0, 0.5))
        self.assertEqual(_loss_scale(0, 0.5), (math.log(2), 0.25))

    def test_large_branch_gradients_are_scaled_before_rounding_the_difference(self):
        head, bias = model.parameter_sections(self.parameters)[-2:]
        position = next(section for section in model.parameter_sections(self.parameters)
                        if section.name == "position_embedding")
        magnitude = 1e308
        base_values = [0.0] * len(self.parameters.values)
        base_values[head.start + 12] = magnitude
        base_values[head.start + 13] = -magnitude
        base = model.serialize_model(replace(self.parameters, values=tuple(base_values)), self.tokenizer)
        reference_values = [0.0] * len(base_values)
        reference_values[bias.start + 12] = -800.0
        reference = model.serialize_model(replace(self.parameters, values=tuple(reference_values)), self.tokenizer)
        pair = self.training[1]
        heldout = replace(self.heldout[0], rejected=pair.rejected)
        config = replace(self.config, batch_size=1, accumulation_steps=1, weight_decay=0.0)
        options = dict(base_model=base, base_sha256=sha256(base).hexdigest(), training=(pair,), heldout=(heldout,),
                       config=config, until_update=1)
        # Position four predicts the first assistant token in both completions.
        coordinate = position.start + 4 * self.parameters.dimension
        with localcontext() as context:
            context.prec = 80
            tail = Decimal(-800).exp()
            saturated = float(-2 * Decimal(magnitude) * tail / (1 + tail))
        cases = (
            (0.5, {}, 0.0, -1.0 / math.sqrt(2.0)),
            (1.0, {"reference_model": reference, "reference_sha256": sha256(reference).hexdigest()}, 800.0, saturated),
            (math.ulp(0.0), {}, 0.0, -math.ulp(0.0) * magnitude),
        )
        for beta, reference_args, expected_margin, clipped in cases:
            with self.subTest(beta=beta):
                result = self.fit(**options, beta=beta, **reference_args)
                row, = result.report["heldout_before"]["records"]
                self.assertEqual(row["relative_margin"], expected_margin)
                if expected_margin == 800.0:
                    self.assertEqual(row["loss_nats"], 0.0)
                state = optimizer.inspect_checkpoint(result.checkpoint,
                                                     expected_sha256=result.report["checkpoint_sha256"])["state"]
                self.assertTrue(math.isclose(state["adam_m"][coordinate], (1 - config.beta1) * clipped,
                                             rel_tol=2e-14))
        with self.assertRaisesRegex(ValueError, "DPO preference gradient is outside the finite"):
            self.fit(**options, beta=2.0)

    def test_finite_margin_survives_overflow_before_reference_cancellation(self):
        penalty = 1e308
        beta = 0.0625
        bias = next(section for section in model.parameter_sections(self.parameters) if section.name == "bias")
        values = [0.0] * len(self.parameters.values)
        values[bias.start + 13] = -penalty
        base = model.serialize_model(replace(self.parameters, values=tuple(values)), self.tokenizer)
        values[bias.start + 12] = -penalty
        reference = model.serialize_model(replace(self.parameters, values=tuple(values)), self.tokenizer)
        training = (self.training[1], replace(self.training[2], chosen=(13,), rejected=(12,)))
        positive = replace(self.heldout[0], rejected=(13,))
        negative = replace(positive, pair_id="opposite", prompt=(10,), chosen=(13,), rejected=(12,))
        result = self.fit(base_model=base, base_sha256=sha256(base).hexdigest(),
                          reference_model=reference, reference_sha256=sha256(reference).hexdigest(),
                          training=training, heldout=(positive, negative), beta=beta, until_update=1)

        for phase in ("heldout_before", "heldout_after"):
            report = result.report[phase]
            up, down = report["records"]
            self.assertEqual((up["relative_margin"], down["relative_margin"]), (penalty, -penalty))
            self.assertEqual((up["loss_nats"], down["loss_nats"]), (0.0, beta * penalty))
            self.assertEqual(report["loss_nats_per_pair"], beta * penalty / 2)

        values[bias.start + 13] = 0.0
        wider_gap = model.serialize_model(replace(self.parameters, values=tuple(values)), self.tokenizer)
        with self.assertRaisesRegex(ValueError, "relative margin is outside the finite"):
            self.fit(base_model=base, base_sha256=sha256(base).hexdigest(),
                     reference_model=wider_gap, reference_sha256=sha256(wider_gap).hexdigest(),
                     training=training, heldout=(positive, negative), beta=beta, until_update=1)
