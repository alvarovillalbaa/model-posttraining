# Training-probe operators

The [December method proposal](https://github.com/alvarovillalbaa/model-posttraining/blob/c28497b3446e6f0d98186a0837c91d31402abda0/docs/specs/method-discovery.md)
defines B1 and B2 as separate hypotheses. The
[Python operators](../../src/model_posttraining/discovery.py) implement
their numerical parts with the standard library. The caller supplies
training-only measurements and owns eligibility, exact target identities,
the optimization backend and all resource limits. Keep confirmation data
and evaluation credentials outside this process.

## B1 · Combine a preference derivative with group constraints

For each group, freeze the permitted anchor and immediate-parent mean NLL
on the same token targets. Use `None` for an ineligible reference. The
ceiling is the lesser eligible mean plus tolerance. The minimum size counts
distinct training families. An unsupported group returns `retain_parent`
without a gradient.

For each step, accumulate signed excess over a fixed interval. At the end
of each interval add the mean excess times `eta` to the group's multiplier,
clip it to `[0, cap]` and reset the accumulator. This implements the
proposal's moving mean using successive nonoverlapping blocks. Use current
NLL to compute the penalty. The multiplier is detached and the derivative
of the positive part is zero at equality.

```python
from model_posttraining.discovery import Probe, Measurement, ConstraintPolicy, constrain

group = Probe("format", "train", ("family-a",), "1" * 64, 0.125, 0.5, 0.125, 2.)
policy = ConstraintPolicy("a" * 64, "b" * 64, (group,), min_families=1,
                          eta=2., cap=3., interval=1, patience=3)
inputs = dict(dpo_loss=0.7, dpo_gradient=(-0.5,),
              observed={"format": Measurement(group.target_sha256, 0.5, (1.,))})
first = constrain(policy, **inputs)
assert first.report["ceilings"]["format"] == 0.25
assert first.report["dual"]["format"] == 0.5
assert first.gradient == (0.5,)
second = constrain(policy, **inputs, checkpoint=first.checkpoint,
                   checkpoint_sha256=first.report["checkpoint_sha256"])
assert second.report["step"] == 2
```

In this arithmetic example the group excess is 0.25. Its contribution to
the loss is `2 × 0.5 × 0.25 = 0.25`. The corresponding gradient contribution
is `2 × 0.5 × 1 = 1`. The backend must compute DPO against the pinned parent
and recompute the current probe means and gradients for each step. The
example reuses constant values solely to demonstrate checkpoint readback.

Persist the dual bytes and their independent digest with the corresponding
optimizer, sampler, RNG and parameter states. Resume binds policy, target
hashes, anchor identities and gradient width. Saturated groups and consecutive
violations appear in the report. At the patience limit, `retain_parent`
suppresses the gradient and names the parent to restore. The caller performs
that restoration. A stopped checkpoint is evidence only.

## B2 · Select labels from two hypothetical updates

`acquire` accepts a tuple of training pairs, training pilot annotations and
rotating disjoint panels of probes. Every panel must support the same group
names. Annotations, candidates and probe families must be separate. Pilot
ties and discarded labels count towards review effort. Estimate the left
probability from decisive pilot labels in the same stratum. A stratum with
no decisive labels cannot be ranked.

```python
from model_posttraining.discovery import Annotation, Measurement, Pair, Probe, acquire

probe = Probe("format", "train", ("a",), "1" * 64, 0.9, None, 0.1, 1.)
pilot = (Annotation(Pair("p1", "b", "s", "train", 1.), "left"),
         Annotation(Pair("p2", "c", "s", "train", 1.), "right"))
pool = (Pair("q", "d", "s", "train", 2.),)
state = {"adapter": {"rank": 1, "nll": 1.0}, "optimizer": {"step": 0},
         "rng": {"index": 0}, "sampler": {"cursor": 0}}

def hypothetical_step(trial, pair, side):
    trial["adapter"]["nll"] = 0.4 if side == "left" else 1.1

def measure(trial, panel):
    return {p.name: Measurement(p.target_sha256, trial["adapter"]["nll"]) for p in panel}

result = acquire(pool, pilot, ((probe,),), frozenset({"format"}), snapshot=state,
                 evaluate=measure, virtual_step=hypothetical_step, round_index=0,
                 size=1, seed=7, max_simulations=2, min_families=1)
assert result["simulations"] == 2
assert abs(result["pool"][0]["score"] - 0.075) < 1e-12
assert state["adapter"]["nll"] == 1.
```

Here the two signed gains are +0.6 and −0.1. The expected gain is 0.25.
Subtract the largest positive ceiling excess across both choices and all
protected groups, 0.1. Divide by two minutes to get 0.075 per minute.
For multiple lagging groups the gain uses their normalized positive weights.

Each callback receives a disposable copy of the complete JSON state.
`virtual_step` mutates the copy in place and must preserve adapter rank.
Use state-local generators and isolated optimizer storage. A callback that
touches shared files, global RNG state or a remote service lies outside
the isolation contract. The caller must bound callback work, reserve two
simulations per pool entry and retain charge records even on exceptions.
The numerical checks use hand-authored scalar values only.

The panel rotates by round index. Supply the cumulative number of earlier
requests as `prior_requests`. Every tenth request reserves a uniform slot
sampled without replacement from the full pool before exploiting the
highest remaining scores. Ties use lexical pair ID. The returned list is a
proposal for review. The operator neither obtains labels nor updates the
original state.

## Check externally scored method comparisons

Use `assess_methods(policy, scores, intervals)` in
[method_gates.py](../../src/model_posttraining/method_gates.py). It consumes
aggregate paired estimates from an independent scorer. The
[worked test fixture](../../tests/test_method_gates.py) gives the complete
input shape and checks every required bound separately.

1. Freeze the `model-posttraining.method-policy/v1` object before opening
   confirmation. Pin the two recipe identities, scorer and paired design.
   The design identifies the common targets, mask, tokenizer, families,
   seed list, accounting units, resampling policy and sequential error
   allocation. Freeze both label counts, the negligible anchor gap and
   each protected history and capability pair. Name its eligible anchors,
   expected damage and hash of each matched follow-on method and budget.
2. Supply `scores.policy_sha256 = fingerprint(policy)`, coverage status,
   the count of new critical incidents across all comparisons and the
   externally paired means. Use the same candidate recipe in both budget
   arms. Record integer costs for acquisition and training, including
   simulation, calibration and retries. The reference total caps both arms.
   Match review seconds, model calls, compute units and newly adjudicated
   labels between the candidate and reference at full budget.
3. Bind `intervals.scores_sha256 = fingerprint(scores)`. Supply simultaneous
   95% paired family and seed bounds per metric as `[lower, upper]`. Use
   `null` on an unavailable side. The evaluator attests to the design
   through `simultaneous_paired_family_seed_95`. The operator cannot verify
   the source observations, pairing, authorship, power or interval coverage.

| Numerical check | Required evidence |
| --- | --- |
| Full budget | Success gain lower bound at least 0.02 and NLL ratio upper bound at most 0.98 for a positive reference NLL |
| Label efficiency | At most 75% of reference labels, gain lower bound at least −0.01 and no higher total cost |
| Protection | Zero new critical incidents and gain lower bound at least −0.01 against each eligible anchor before and after each follow-on |
| Recovery | Anchor minus parent lower bound above the negligible gap and candidate minus parent lower bound strictly positive |

For anchor success 0.81, parent 0.71 and candidate 0.80, the recovery
fraction is `(0.80 − 0.71) / (0.81 − 0.71) = 0.9`. If parent and candidate
then reach 0.72 and 0.82 under the same subsequent update, the change in
their gap is `0.10 − 0.09 = 0.01`. A negligible or negative initial gap
leaves the fraction undefined. Missing stress evidence is inconclusive.
The retention and recovery checks reuse the same candidate–parent interval.

Missing evidence or a bound spanning the threshold produces `inconclusive`.
An observed hard failure or an interval entirely on the failing side with
a failing estimate gives `not_met`. Changed pins and unequal full-budget
exposures invalidate the comparison. `thresholds_met` covers only the
declared numerical checks. It confers no novelty, replication, promotion
or deployment status.

## Verification and limits

```sh
PYTHONPATH=src python3 -B -m unittest discover -s tests -p test_discovery.py -v
PYTHONPATH=src python3 -B -m unittest discover -s tests -p test_method_gates.py -v
```

The tests cover numerical derivatives, checkpoint binding, failed
constraints, opposite update directions, probe separation and acquisition
accounting. Backend integration, empirical thresholds, comparison against
prior work, scale transfer and independent replication remain unverified.
