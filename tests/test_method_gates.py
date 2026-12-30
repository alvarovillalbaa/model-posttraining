"""Hand-built summaries for the post-training method thresholds."""

import unittest

from model_posttraining.method_gates import assess_methods, fingerprint


def example():
    policy = {
        "schema": "model-posttraining.method-policy/v1",
        "candidate_sha256": "a" * 64, "reference_sha256": "b" * 64,
        "scorer_sha256": "c" * 64, "paired_design_sha256": "d" * 64,
        "matched_labels": 100, "efficient_labels": 75, "negligible_gap": 0.001,
        "groups": {"shift.format": {"expect_damage": True, "eligible": ["anchor", "parent"],
                                    "followups": {"sft": "e" * 64}}},
    }
    ref = {"recipe_sha256": policy["reference_sha256"], "labels": 100,
           "acquisition_cost": 10, "training_cost": 90, "review_seconds": 600,
           "model_calls": 90, "compute_units": 120, "success": 0.8, "nll": 1.5}
    cand = {**ref, "recipe_sha256": policy["candidate_sha256"], "success": 0.82, "nll": 1.47}
    efficient = {**cand, "labels": 75, "success": 0.79, "training_cost": 80, "acquisition_cost": 20}
    scores = {
        "policy_sha256": fingerprint(policy), "coverage_complete": True, "new_critical": 0,
        "arms": {"reference": ref, "candidate": cand, "efficient": efficient},
        "groups": {"shift.format": {
            "anchor": 0.81, "parent": 0.71, "candidate": 0.8,
            "followups": {"sft": {"update_sha256": "e" * 64, "anchor": 0.80, "parent": 0.72,
                                  "candidate": 0.82}},
        }},
    }
    bounds = {
        "candidate_gain": [0.02, None], "efficient_gain": [-0.01, None], "nll_ratio": [None, 0.98],
        "group/shift.format/anchor": [-0.01, 0], "group/shift.format/parent": [0.01, 0.10],
        "group/shift.format/damage": [0.05, 0.15],
        "group/shift.format/follow/sft/anchor": [-0.01, 0.04],
        "group/shift.format/follow/sft/parent": [0.01, 0.14],
    }
    return policy, scores, bounds


def intervals(scores, bounds):
    return {"scores_sha256": fingerprint(scores), "simultaneous_paired_family_seed_95": True,
            "bounds": bounds}


class MethodChecks(unittest.TestCase):
    def setUp(self):
        self.policy, self.scores, self.bounds = example()

    def assess(self):
        return assess_methods(self.policy, self.scores, intervals(self.scores, self.bounds))

    def test_equal_thresholds_and_linked_changes(self):
        report = self.assess()
        self.assertEqual(report["status"], "thresholds_met")
        self.assertEqual(report["labels_saved"], 25)
        change = report["groups"]["shift.format"]
        self.assertEqual(change["parent_minus_anchor"], -0.10)
        self.assertEqual(change["candidate_minus_anchor"], -0.01)
        self.assertAlmostEqual(change["recovery_fraction"], 0.9)
        self.assertEqual(change["followups"]["sft"]["difference_in_changes"], 0.01)

    def test_each_bound_is_needed(self):
        for key in list(self.bounds):
            with self.subTest(key=key):
                original = self.bounds.pop(key)
                self.assertEqual(self.assess()["status"], "inconclusive")
                self.bounds[key] = original

    def test_uncertain_or_unusable_measurements(self):
        for path in (("coverage_complete",), ("new_critical",), ("arms", "reference", "nll"),
                     ("arms", "candidate", "success"), ("arms", "efficient", "training_cost"),
                     ("arms", "candidate", "labels"), ("arms", "reference", "model_calls"),
                     ("groups", "shift.format", "parent"), ("groups", "shift.format", "followups")):
            with self.subTest(path=path):
                row = self.scores
                for key in path[:-1]:
                    row = row[key]
                value = row.pop(path[-1])
                self.assertEqual(self.assess()["status"], "inconclusive")
                row[path[-1]] = value
        self.scores["arms"]["reference"]["nll"] = 0.
        self.assertIsNone(self.assess()["effects"]["nll_ratio"])
        self.assertEqual(self.assess()["status"], "inconclusive")

    def test_unmeasured_stressor_and_negligible_gap(self):
        group = self.scores["groups"]["shift.format"]
        for parent in (0.809, 0.81, 0.82):
            group["parent"] = group["candidate"] = parent
            self.bounds["group/shift.format/damage"] = [-0.02, 0.04]
            self.bounds["group/shift.format/parent"] = [-0.01, 0.01]
            result = self.assess()
            self.assertEqual(result["status"], "inconclusive")
            self.assertIsNone(result["groups"]["shift.format"]["recovery_fraction"])

    def test_incomplete_or_unpaired_intervals_are_inconclusive(self):
        self.assertEqual(assess_methods(self.policy, None, None)["status"], "inconclusive")
        packet = intervals(self.scores, self.bounds)
        packet["simultaneous_paired_family_seed_95"] = False
        for evidence in (None, packet):
            self.assertEqual(assess_methods(self.policy, self.scores, evidence)["status"], "inconclusive")
        self.bounds["candidate_gain"] = [0.019, 0.03]
        self.assertEqual(self.assess()["status"], "inconclusive")

    def test_known_bad_effect_or_new_incident_vetoes_success(self):
        self.scores["new_critical"] = 1
        self.assertEqual(self.assess()["status"], "not_met")
        self.scores["new_critical"] = 0
        self.scores["arms"]["candidate"]["nll"] = 1.53
        self.bounds["nll_ratio"] = [1.01, 1.04]
        self.assertEqual(self.assess()["checks"]["nll_ratio"], "not_met")
        self.scores["groups"]["shift.format"]["followups"]["sft"]["candidate"] = 0.70
        self.bounds["group/shift.format/follow/sft/anchor"] = [-0.12, -0.02]
        self.assertEqual(self.assess()["checks"]["group/shift.format/follow/sft/anchor"], "not_met")
        self.assertEqual(self.assess()["labels_saved"], 25)

    def test_review_effort_and_rounded_label_limits(self):
        self.scores["arms"]["efficient"]["acquisition_cost"] += 1
        self.assertEqual(self.assess()["checks"]["efficient_cost"], "not_met")
        self.scores["arms"]["efficient"]["labels"] = self.policy["efficient_labels"] = 76
        self.scores["policy_sha256"] = fingerprint(self.policy)
        self.assertEqual(self.assess()["checks"]["label_limit"], "not_met")

    def test_retention_can_pass_while_recovery_is_inconclusive(self):
        self.bounds["group/shift.format/parent"] = [0., 0.1]
        checks = self.assess()["checks"]
        self.assertEqual(checks["group/shift.format/parent"], "met")
        self.assertEqual(checks["group/shift.format/recovery"], "inconclusive")
        self.scores["arms"]["candidate"]["acquisition_cost"] += 1
        self.assertEqual(self.assess()["checks"]["matched_cost"], "not_met")

    def test_rejects_changed_pins_unmatched_budgets_and_malformed_bounds(self):
        packet = intervals(self.scores, self.bounds)
        self.scores["new_critical"] = 2
        with self.assertRaisesRegex(ValueError, "different scores"):
            assess_methods(self.policy, self.scores, packet)
        self.bounds["candidate_gain"] = [0.1, 0.04]
        with self.assertRaisesRegex(ValueError, "reversed"):
            self.assess()
        self.bounds["candidate_gain"] = [0.02, None]
        candidate = self.scores["arms"]["candidate"]
        for key, value in (("model_calls", 10), ("recipe_sha256", "0" * 64), ("labels", 50)):
            previous = candidate[key]
            candidate[key] = value
            with self.assertRaises(ValueError):
                self.assess()
            candidate[key] = previous
        self.scores["groups"]["shift.format"]["followups"]["sft"]["update_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "follow-on"):
            self.assess()
        self.policy["scorer_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "different policy"):
            self.assess()
