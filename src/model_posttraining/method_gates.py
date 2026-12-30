"""Audit externally paired method summaries against the provisional B thresholds."""

from decimal import Decimal
from hashlib import sha256

from .discovery import _count, _encoded, _id, _number
from .dpo import _sha


def fingerprint(value):
    """SHA-256 of sorted compact JSON and one newline."""
    return sha256(_encoded(value)).hexdigest()


def _rate(value):
    if _number(value, minimum=0) > 1:
        raise ValueError("invalid success rate")
    return value


def _difference(left, right):
    # Preserve exact percentage-point boundaries for decimal JSON summaries.
    return float(Decimal(str(left)) - Decimal(str(right)))


def _protocol(spec):
    if spec["schema"] != "model-posttraining.method-policy/v1":
        raise ValueError("unsupported method policy")
    for key in ("candidate_sha256", "reference_sha256", "scorer_sha256", "paired_design_sha256"):
        if not _sha(spec[key]):
            raise ValueError("invalid policy identity")
    if spec["candidate_sha256"] == spec["reference_sha256"]:
        raise ValueError("candidate and reference must be distinct")
    _count(spec["matched_labels"])
    _count(spec["efficient_labels"], 0)
    _rate(spec["negligible_gap"])
    if not spec["groups"]:
        raise ValueError("declare protected history and capability pairs")
    for name, group in spec["groups"].items():
        if "/" in _id(name) or type(group["expect_damage"]) is not bool:
            raise ValueError("invalid group policy")
        anchors = group["eligible"]
        if type(anchors) is not list or sorted(anchors) not in (["anchor"], ["parent"], ["anchor", "parent"]):
            raise ValueError("declare each eligible anchor once")
        if group["expect_damage"] and len(anchors) != 2:
            raise ValueError("damage confirmation requires both anchors")
        if not group["followups"]:
            raise ValueError("declare matched follow-on updates")
        for update, pin in group["followups"].items():
            if "/" in _id(update) or not _sha(pin):
                raise ValueError("invalid follow-on identity")


def _changes(row, negligible):
    anchor, parent, candidate = (_rate(row[role]) for role in ("anchor", "parent", "candidate"))
    damage, gain = _difference(anchor, parent), _difference(candidate, parent)
    return {"parent_minus_anchor": -damage, "candidate_minus_parent": gain,
            "candidate_minus_anchor": _difference(candidate, anchor),
            "recovery_fraction": _number(gain / damage) if damage > negligible else None}


def assess_methods(policy, scores, intervals):
    """Check fit to the frozen numerical policy. This function never selects weights."""
    _protocol(policy)
    checks, effects, histories = {}, {}, {}
    report = {"schema": "model-posttraining.method-checks/v1", "checks": checks,
              "effects": effects, "groups": histories, "labels_saved": None}

    def finish():
        failed = "not_met" in checks.values()
        uncertain = "inconclusive" in checks.values()
        report["status"] = "not_met" if failed else "inconclusive" if uncertain else "thresholds_met"
        return report

    def exact(name, passed):
        checks[name] = "met" if passed else "not_met"

    if scores is None or scores.get("policy_sha256") is None:
        checks["scores"] = "inconclusive"
        return finish()
    if scores["policy_sha256"] != fingerprint(policy):
        raise ValueError("scores belong to a different policy")
    report["scores_sha256"] = fingerprint(scores)
    if scores.get("new_critical") is None:
        checks["new_critical"] = "inconclusive"
    else:
        exact("new_critical", _count(scores["new_critical"], 0) == 0)
    if intervals is None or intervals.get("scores_sha256") is None:
        intervals = {}
    elif intervals["scores_sha256"] != report["scores_sha256"]:
        raise ValueError("bounds belong to different scores")
    bounds = intervals.get("bounds") or {}
    if intervals.get("simultaneous_paired_family_seed_95") is not True:
        bounds = {}
    if scores.get("coverage_complete") is not True:
        checks["coverage"] = "inconclusive"
        bounds = {}

    def test(name, point, threshold, *, upper=False, strict=False, bound_name=None):
        effects[name] = point
        interval = bounds.get(bound_name or name)
        if point is None or interval is None:
            checks[name] = "inconclusive"
            return
        if type(interval) is not list or len(interval) != 2:
            raise ValueError("supply a confidence interval of two endpoints")
        low, high = interval
        if low is not None:
            _number(low)
        if high is not None:
            _number(high)
        if low is not None and high is not None and low > high:
            raise ValueError("reversed confidence interval")
        limit, opposite = (high, low) if upper else (low, high)

        def passes(value):
            if upper:
                return value <= threshold
            return value > threshold if strict else value >= threshold

        if limit is not None and passes(limit) and passes(point):
            checks[name] = "met"
        elif opposite is not None and not passes(opposite) and not passes(point):
            checks[name] = "not_met"
        else:
            checks[name] = "inconclusive"

    arms = scores.get("arms") or {}
    totals, success, labels = {}, {}, {}
    for name in ("reference", "candidate", "efficient"):
        arm = arms.get(name) or {}
        pin = policy["reference_sha256" if name == "reference" else "candidate_sha256"]
        if arm.get("recipe_sha256") is None:
            checks[name] = "inconclusive"
            continue
        if arm["recipe_sha256"] != pin:
            raise ValueError("recipe identity mismatch")
        if arm.get("success") is not None:
            success[name] = _rate(arm["success"])
        if arm.get("labels") is not None:
            labels[name] = _count(arm["labels"], 0)
            expected = policy["efficient_labels" if name == "efficient" else "matched_labels"]
            if labels[name] != expected:
                raise ValueError("label count differs from the frozen design")
        if all(arm.get(key) is not None for key in ("acquisition_cost", "training_cost")):
            totals[name] = _count(arm["acquisition_cost"], 0) + _count(arm["training_cost"], 0)

    if len(labels) == 3:
        report["labels_saved"] = labels["reference"] - labels["efficient"]
        exact("label_limit", 4 * labels["efficient"] <= 3 * labels["reference"])
    else:
        checks["label_counts"] = "inconclusive"
    if len(totals) == 3:
        exact("matched_cost", totals["candidate"] <= totals["reference"])
        exact("efficient_cost", totals["efficient"] <= totals["reference"])
    else:
        checks["costs"] = "inconclusive"
    for field in ("review_seconds", "model_calls", "compute_units"):
        values = [(arms.get(name) or {}).get(field) for name in ("reference", "candidate")]
        if None in values:
            checks[field] = "inconclusive"
        elif _count(values[0], 0) != _count(values[1], 0):
            raise ValueError("mismatched resource exposure")
    for name, threshold in (("candidate", 0.02), ("efficient", -0.01)):
        delta = _difference(success[name], success["reference"]) if {name, "reference"} <= success.keys() else None
        test(name + "_gain", delta, threshold)
    base = (arms.get("reference") or {}).get("nll")
    current = (arms.get("candidate") or {}).get("nll")
    ratio = None
    if base is not None and current is not None and _number(base, minimum=0) > 0:
        ratio = _number(float(Decimal(str(_number(current, minimum=0))) / Decimal(str(base))))
    test("nll_ratio", ratio, 0.98, upper=True)

    groups = scores.get("groups") or {}
    if not any(group["expect_damage"] for group in policy["groups"].values()):
        checks["stress_effect"] = "inconclusive"
    if groups.keys() - policy["groups"].keys():
        raise ValueError("unregistered history")
    for key, spec in policy["groups"].items():
        row = groups.get(key) or {}
        prefix = "group/" + key
        if any(row.get(name) is None for name in ("anchor", "parent", "candidate")):
            checks[prefix] = "inconclusive"
            continue
        changes = _changes(row, policy["negligible_gap"])
        histories[key] = changes
        for role in spec["eligible"]:
            test(prefix + "/" + role, changes["candidate_minus_" + role], -0.01)
        if spec["expect_damage"]:
            name = prefix + "/damage"
            test(name, -changes["parent_minus_anchor"], policy["negligible_gap"], strict=True)
            if checks[name] == "met":
                test(prefix + "/recovery", changes["candidate_minus_parent"], 0, strict=True,
                     bound_name=prefix + "/parent")
            else:
                # Failing to induce the registered stressor cannot disprove recovery.
                checks[name] = "inconclusive"
        followups = row.get("followups") or {}
        if followups.keys() - spec["followups"].keys():
            raise ValueError("unregistered follow-on update")
        changes["followups"] = {}
        for method, pin in spec["followups"].items():
            follow = followups.get(method) or {}
            path = prefix + "/follow/" + method
            if any(follow.get(name) is None for name in ("anchor", "parent", "candidate", "update_sha256")):
                checks[path] = "inconclusive"
                continue
            if follow["update_sha256"] != pin:
                raise ValueError("changed follow-on method or budget")
            after = _changes(follow, policy["negligible_gap"])
            after["difference_in_changes"] = _difference(after["candidate_minus_parent"],
                                                         changes["candidate_minus_parent"])
            changes["followups"][method] = after
            for role in spec["eligible"]:
                test(path + "/" + role, after["candidate_minus_" + role], -0.01)
    return finish()
