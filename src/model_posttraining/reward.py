"""Offline reward-weighted regression on explicitly supplied, scored rollouts."""

from dataclasses import asdict, dataclass, replace
from importlib.resources import files
import math

from .dpo import _sha
from .sft import SFTBackend, _digest, _evaluate, _metrics, _prepare, _validate_contract


@dataclass(frozen=True)
class Rollout:
    episode_id: str
    prompt: tuple[int, ...]
    completion: tuple[int, ...]
    reward: float
    trace_sha256: str


@dataclass(frozen=True)
class RewardResult:
    checkpoint: bytes
    model: bytes
    report: dict


def _records(rows, packing, policy, vocabulary, ids, traces):
    if type(rows) not in (tuple, list) or not 1 <= len(rows) <= 32:
        raise ValueError("supply 1 to 32 scored rollouts per split")
    records = []
    for row in rows:
        if (type(row) is not Rollout or type(row.episode_id) is not str or not row.episode_id.strip()
                or row.episode_id in ids or not _sha(row.trace_sha256) or row.trace_sha256 in traces
                or type(row.reward) not in (float, int) or not -1 <= row.reward <= 1):
            raise ValueError("invalid or duplicate rollout, trace or reward")
        if any(type(tokens) is not tuple or not tokens for tokens in (row.prompt, row.completion)):
            raise ValueError("supply a tokenized prompt and completion")
        ids.add(row.episode_id)
        traces.add(row.trace_sha256)
        example = packing.ChatExample(row.episode_id, (packing.ChatMessage("user", row.prompt),
                                                        packing.ChatMessage("assistant", row.completion)))
        _, (record,), _ = _prepare([example], policy, vocabulary, packing)
        if tuple(t for t in record["payload"]["targets"] if t != packing.IGNORE_TARGET) != row.completion:
            raise ValueError("rollout labels differ after packing")
        records.append({**record, "id": row.episode_id})
    return records


def run_reward(base_model: bytes, *, base_sha256, tokenizer, vocabulary_artifact, training, heldout,
               environment_sha256, evaluator_sha256, temperature, policy, config, backend: SFTBackend,
               until_update=None, checkpoint=None, checkpoint_sha256=None):
    """Fit an offline weighted likelihood. No sampling, environment calls or reward estimation."""
    if type(base_model) is not bytes or _digest(base_model) != base_sha256:
        raise ValueError("base digest mismatch")
    if not all(_sha(pin) for pin in (environment_sha256, evaluator_sha256, backend.source_sha256)):
        raise ValueError("pin environment, evaluator and backend")
    if type(temperature) not in (float, int) or not 0.05 <= temperature <= 100:
        raise ValueError("temperature must be between 0.05 and 100")
    if (checkpoint is None) != (checkpoint_sha256 is None):
        raise ValueError("supply checkpoint and pin together")
    _validate_contract(policy, config)
    target = config.total_updates if until_update is None else until_update
    if type(target) is not int or not 1 <= target <= config.total_updates:
        raise ValueError("invalid target update")
    arch, packing, opt = backend.architecture, backend.packing, backend.optimizer
    params = arch.load_model(base_model, expected_sha256=base_sha256, expected_tokenizer=tokenizer).parameters
    if (vocabulary_artifact.revision != tokenizer["revision"]
            or vocabulary_artifact.vocabulary.vocab_size != params.vocab_size
            or policy.block_size > params.max_positions or params.dimension > 8):
        raise ValueError("incompatible vocabulary or model")
    ids, traces = set(), set()
    records = _records(training, packing, policy, vocabulary_artifact, ids, traces)
    validation = _records(heldout, packing, policy, vocabulary_artifact, ids, traces)
    if {r.prompt for r in training} & {r.prompt for r in heldout}:
        raise ValueError("held-out prompts overlap training")
    raw = [math.exp(row.reward / temperature) for row in training]
    mean = math.fsum(raw) / len(raw)
    weights = {row.episode_id: value / mean for row, value in zip(training, raw)}
    context = {
        "method": "offline-reward-weighted-regression/v1", "temperature": temperature,
        "method_sha256": opt.digest([_digest(files(__package__).joinpath(name).read_bytes())
                                      for name in ("reward.py", "sft.py")]),
        "base_sha256": base_sha256, "backend_package_sha256": backend.source_sha256,
        "backend": "causal-cpu-reward/v1",
        "model_config": {"vocab_size": params.vocab_size, "max_positions": params.max_positions,
                         "dimension": params.dimension},
        "tokenizer": tokenizer, "vocabulary_sha256": vocabulary_artifact.sha256,
        "environment_sha256": environment_sha256, "evaluator_sha256": evaluator_sha256,
        "policy_sha256": opt.digest(asdict(policy)),
        "training_sha256": opt.digest([asdict(row) for row in training]),
        "heldout_sha256": opt.digest([asdict(row) for row in heldout]),
    }

    def objective(values, batch, _rng):
        observations = _evaluate(arch, replace(params, values=values), batch, gradient=True)
        scales = [weights[row["id"]] / obs.count for row, obs in zip(batch, observations)]
        loss = math.fsum(scale * row.loss_sum for scale, row in zip(scales, observations))
        gradient = tuple(math.fsum(s * g for s, g in zip(scales, column))
                         for column in zip(*(obs.gradient for obs in observations)))
        return opt.ObjectiveResult(loss, len(batch), gradient)

    if checkpoint is None:
        trainer = opt.Trainer(params.values, records, objective, config=config, context=context)
    else:
        trainer = opt.Trainer.restore(checkpoint, expected_sha256=checkpoint_sha256,
            initial_parameters=params.values, records=records, objective=objective, config=config, context=context)
    distance = target * config.accumulation_steps - trainer.state["micro_step"]
    if distance < 0 or trainer.state["pending_microbatches"]:
        raise ValueError("resume from a complete, preceding update")
    trainer.advance(distance)
    before = _metrics(_evaluate(arch, params, validation, gradient=False))
    after = _metrics(_evaluate(arch, replace(params, values=trainer.parameters), validation, gradient=False))
    resume = trainer.checkpoint_bytes()
    model = trainer.export(lambda values, identity, checkpoint_id: arch.serialize_model(
        replace(params, values=values), tokenizer, run_identity_sha256=identity, checkpoint_sha256=checkpoint_id))
    return RewardResult(resume, model, {"schema": "model-posttraining.reward-result/v1", "identity": context,
        "run_identity_sha256": trainer.identity_sha256, "model_sha256": _digest(model),
        "checkpoint_sha256": _digest(resume), "completed_updates": trainer.state["adam_step"],
        "training_rollouts_seen": trainer.state["objective_weight_seen"],
        "heldout_before": before, "heldout_after": after})
