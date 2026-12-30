"""Training-only numerical operators for the two post-training proposals."""

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
import random
from sys import float_info

from .dpo import _sha


def _encoded(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def _number(value, *, minimum=-math.inf):
    if (type(value) not in (int, float) or not -float_info.max <= value <= float_info.max
            or value < minimum):
        raise ValueError("invalid finite scalar")
    return value


def _count(value, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError("invalid integer count")
    return value


def _id(value):
    if type(value) is not str or not value.strip():
        raise ValueError("missing identifier")
    return value


@dataclass(frozen=True)
class Probe:
    """Eligible anchor means on identical target tokens. None excludes an anchor."""

    name: str
    split: str
    families: tuple[str, ...]
    target_sha256: str
    anchor_nll: float | None
    parent_nll: float | None
    tolerance: float
    weight: float


@dataclass(frozen=True)
class Measurement:
    target_sha256: str
    nll: float
    gradient: tuple[float, ...] = ()


def _ceilings(probes, minimum, families, targets):
    _count(minimum)
    if type(probes) is not tuple or not probes:
        raise ValueError("provide a nonempty tuple of probes")
    ceilings = {}
    for group in probes:
        if type(group) is not Probe or group.split != "train":
            raise ValueError("only training probes are eligible")
        if _id(group.name) in ceilings or not _sha(group.target_sha256) or group.target_sha256 in targets:
            raise ValueError("duplicate or invalid probe identity")
        targets.add(group.target_sha256)
        if type(group.families) is not tuple:
            raise ValueError("provide a tuple of probe families")
        for family in group.families:
            if _id(family) in families:
                raise ValueError("overlapping probe families")
            families.add(family)
        if _number(group.weight) <= 0:
            raise ValueError("probe weights must be positive")
        losses = [_number(v, minimum=0) for v in (group.anchor_nll, group.parent_nll) if v is not None]
        tolerance = _number(group.tolerance, minimum=0)
        supported = losses and len(group.families) >= minimum
        ceilings[group.name] = _number(min(losses) + tolerance) if supported else None
    return ceilings


def _measurements(probes, observed, width):
    if type(observed) is not dict or set(observed) != {p.name for p in probes}:
        raise ValueError("probe coverage differs from the declared panel")
    for group in probes:
        row = observed[group.name]
        if type(row) is not Measurement or row.target_sha256 != group.target_sha256:
            raise ValueError("probe targets differ")
        _number(row.nll, minimum=0)
        if type(row.gradient) is not tuple or len(row.gradient) != width:
            raise ValueError("probe gradient shape differs")
        for item in row.gradient:
            _number(item)
    return {key: row.nll for key, row in observed.items()}


@dataclass(frozen=True)
class ConstraintPolicy:
    anchor_sha256: str
    parent_sha256: str
    probes: tuple[Probe, ...]
    min_families: int
    eta: float
    cap: float
    interval: int
    patience: int


@dataclass(frozen=True)
class ConstraintStep:
    action: str
    loss: float | None
    gradient: tuple[float, ...] | None
    report: dict
    checkpoint: bytes | None


def _duals(policy, ceilings, width, checkpoint, checkpoint_sha256):
    identity = sha256(_encoded([asdict(policy), width])).hexdigest()
    initial = {"schema": "model-posttraining.duals/v1", "identity": identity, "step": 0,
               "groups": {name: {"dual": 0.0, "total": 0.0, "streak": 0} for name in ceilings}}
    if checkpoint is None and checkpoint_sha256 is None:
        return initial
    if type(checkpoint) is not bytes or sha256(checkpoint).hexdigest() != checkpoint_sha256:
        raise ValueError("dual checkpoint digest mismatch")
    state = json.loads(checkpoint)
    if (type(state) is not dict or state.keys() != initial.keys() or _encoded(state) != checkpoint
            or state["schema"] != initial["schema"] or state["identity"] != identity
            or type(state["groups"]) is not dict or state["groups"].keys() != ceilings.keys()):
        raise ValueError("dual checkpoint identity mismatch")
    step = _count(state["step"])
    for row in state["groups"].values():
        if (type(row) is not dict or row.keys() != {"dual", "total", "streak"}
                or _number(row["dual"], minimum=0) > policy.cap
                or _count(row["streak"], 0) > step or row["streak"] >= policy.patience
                or (_number(row["total"]) != 0 and step % policy.interval == 0)):
            raise ValueError("invalid or stopped dual checkpoint")
    return state


def constrain(policy, *, dpo_loss, dpo_gradient, observed,
              checkpoint=None, checkpoint_sha256=None):
    """Combine the current DPO derivative with detached, capped group multipliers."""
    if type(policy) is not ConstraintPolicy or not _sha(policy.anchor_sha256) or not _sha(policy.parent_sha256):
        raise ValueError("bind both checkpoints")
    if _number(policy.eta) <= 0 or _number(policy.cap) <= 0:
        raise ValueError("eta and cap must be positive")
    _count(policy.interval)
    _count(policy.patience)
    ceilings = _ceilings(policy.probes, policy.min_families, set(), set())
    report = {"ceilings": ceilings, "parent_sha256": policy.parent_sha256,
              "unsupported": [name for name, value in ceilings.items() if value is None]}
    if report["unsupported"]:
        return ConstraintStep("retain_parent", None, None, report, None)

    if type(dpo_gradient) is not tuple or not dpo_gradient:
        raise ValueError("provide a nonempty DPO gradient")
    gradient = [_number(v) for v in dpo_gradient]
    loss = _number(dpo_loss, minimum=0)
    nll = _measurements(policy.probes, observed, len(gradient))
    state = _duals(policy, ceilings, len(gradient), checkpoint, checkpoint_sha256)
    state["step"] += 1
    report.update(step=state["step"], excess={}, dual={}, saturated=[], persistent=[])
    for group in policy.probes:
        name = group.name
        row = state["groups"][name]
        excess = nll[name] - ceilings[name]
        row["streak"] = row["streak"] + 1 if excess > 0 else 0
        row["total"] = _number(row["total"] + excess)
        if state["step"] % policy.interval == 0:
            updated = _number(row["dual"] + policy.eta * (row["total"] / policy.interval))
            row.update(dual=min(policy.cap, max(0.0, updated)), total=0.0)
        report["excess"][name] = excess
        report["dual"][name] = row["dual"]
        if row["dual"] == policy.cap:
            report["saturated"].append(name)
        if row["streak"] >= policy.patience:
            report["persistent"].append(name)
        if excess > 0:
            scale = _number(group.weight * row["dual"])
            loss = _number(loss + scale * excess)
            for i, derivative in enumerate(observed[name].gradient):
                gradient[i] = _number(gradient[i] + scale * derivative)
    raw = _encoded(state)
    report["checkpoint_sha256"] = sha256(raw).hexdigest()
    if report["persistent"]:
        return ConstraintStep("retain_parent", None, None, report, raw)
    return ConstraintStep("apply_gradient", loss, tuple(gradient), report, raw)


@dataclass(frozen=True)
class Pair:
    pair_id: str
    family: str
    stratum: str
    split: str
    review_minutes: float


@dataclass(frozen=True)
class Annotation:
    pair: Pair
    verdict: str


def _pool(pool, pilot, protected):
    if type(pool) is not tuple or not pool or type(pilot) is not tuple:
        raise ValueError("supply a pool and pilot tuple")
    ids, counts, pilot_families = set(), {}, set()

    def admit(pair):
        if type(pair) is not Pair or pair.split != "train":
            raise ValueError("only training pairs are eligible")
        if _id(pair.pair_id) in ids or _id(pair.family) in protected:
            raise ValueError("duplicate pair or probe overlap")
        if _number(pair.review_minutes) <= 0:
            raise ValueError("review minutes must be positive")
        ids.add(pair.pair_id)
        _id(pair.stratum)

    for row in pilot:
        if type(row) is not Annotation or row.verdict not in ("left", "right", "tie", "discard"):
            raise ValueError("invalid training annotation")
        admit(row.pair)
        pilot_families.add(row.pair.family)
        cells = counts.setdefault(row.pair.stratum, dict.fromkeys(("left", "right", "tie", "discard"), 0))
        cells[row.verdict] += 1
    probabilities = {}
    for pair in pool:
        admit(pair)
        if pair.family in pilot_families:
            raise ValueError("pool overlaps probability calibration families")
        cells = counts.get(pair.stratum)
        if not cells or not (cells["left"] + cells["right"]):
            raise ValueError("missing decisive training annotations")
        probabilities[pair.stratum] = cells["left"] / (cells["left"] + cells["right"])
    return probabilities, counts


def acquire(pool, pilot, panels, lagging, *, snapshot, evaluate, virtual_step,
            round_index, size, seed, max_simulations, min_families, prior_requests=0):
    """Rank both preference directions on disposable copies of a JSON state."""
    _count(round_index, 0)
    _count(seed, 0)
    _count(prior_requests, 0)
    _count(size)
    if type(panels) is not tuple or not panels:
        raise ValueError("provide rotating panels")
    families, targets = set(), set()
    ceilings = [_ceilings(panel, min_families, families, targets) for panel in panels]
    if any(None in values.values() or values.keys() != ceilings[0].keys() for values in ceilings):
        raise ValueError("every panel needs the same supported groups")
    if type(lagging) is not frozenset or not lagging or not lagging <= set(ceilings[0]):
        raise ValueError("specify supported lagging groups")
    if not callable(evaluate) or not callable(virtual_step):
        raise ValueError("supply both numerical callbacks")
    probabilities, counts = _pool(pool, pilot, families)
    if size > len(pool) or 2 * len(pool) > _count(max_simulations, 0):
        raise ValueError("insufficient pool or simulation budget")
    if (type(snapshot) is not dict or snapshot.keys() != {"adapter", "optimizer", "rng", "sampler"}
            or any(type(value) is not dict or not value for value in snapshot.values())):
        raise ValueError("snapshot needs adapter, optimizer, RNG and sampler state")
    rank = _count(snapshot["adapter"].get("rank"))
    raw = _encoded(snapshot)
    if json.loads(raw) != snapshot:
        raise ValueError("require lossless JSON state")
    index = round_index % len(panels)
    panel = panels[index]
    weights = {p.name: p.weight for p in panel if p.name in lagging}
    total_weight = math.fsum(weights.values())
    current = _measurements(panel, evaluate(json.loads(raw), panel), 0)
    ranking = []
    for pair in sorted(pool, key=lambda x: x.pair_id):
        gains, risks = {}, {}
        for choice in ("left", "right"):
            trial = json.loads(raw)
            if virtual_step(trial, pair, choice) is not None:
                raise ValueError("virtual step must mutate its private copy in place")
            if type(trial.get("adapter")) is not dict or _count(trial["adapter"].get("rank")) != rank:
                raise ValueError("adapter rank changed")
            after = _measurements(panel, evaluate(trial, panel), 0)
            gains[choice] = math.fsum((current[g] - after[g]) * (w / total_weight)
                                      for g, w in weights.items())
            risks[choice] = max(0.0, max(after[g] - limit for g, limit in ceilings[index].items()))
        p = probabilities[pair.stratum]
        expected = p * gains["left"] + (1 - p) * gains["right"]
        score = _number((expected - max(risks.values())) / pair.review_minutes)
        ranking.append({"pair_id": pair.pair_id, "family": pair.family,
                        "stratum": pair.stratum, "p_left": p, "gain": gains,
                        "risk": risks, "review_minutes": pair.review_minutes, "score": score})
    ranking.sort(key=lambda row: (-row["score"], row["pair_id"]))
    quota = (prior_requests + size) // 10 - prior_requests // 10
    rng = random.Random(f"{seed}:{round_index}")
    exploration = rng.sample(sorted(pair.pair_id for pair in pool), quota)
    exploit = [row["pair_id"] for row in ranking if row["pair_id"] not in exploration]
    requested = exploration + exploit[:size - quota]
    return {
        "schema": "model-posttraining.acquisition/v1", "snapshot_sha256": sha256(raw).hexdigest(),
        "seed": seed, "round_index": round_index, "prior_requests": prior_requests,
        "targets": {group.name: group.target_sha256 for group in panel},
        "ceilings": ceilings[index], "lagging_weights": weights,
        "panel": index, "pool": ranking, "requested": requested, "exploration": exploration,
        "pilot_labels": len(pilot), "pilot_counts": counts, "simulations": 2 * len(pool),
        "pilot_minutes": math.fsum(row.pair.review_minutes for row in pilot),
        "requested_minutes": math.fsum(pair.review_minutes for pair in pool if pair.pair_id in requested),
    }
