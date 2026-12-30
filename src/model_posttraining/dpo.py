"""Bounded direct preference optimization against a frozen policy."""

from dataclasses import asdict, dataclass, replace
from decimal import Context, Decimal, localcontext
from fractions import Fraction
from functools import cache
from hashlib import sha256
from importlib.resources import files
import math
import re
import sys

from .sft import SFTBackend


@dataclass(frozen=True)
class TokenizedPreference:
    """Two eligible completions for the same user prompt and a pinned source record."""

    pair_id: str
    prompt: tuple[int, ...]
    chosen: tuple[int, ...]
    rejected: tuple[int, ...]
    source_sha256: str


@dataclass(frozen=True)
class DPOResult:
    checkpoint: bytes
    model: bytes
    report: dict


def _sha(value):
    return type(value) is str and re.fullmatch("[0-9a-f]{64}", value) is not None


@dataclass(frozen=True)
class _Completion:
    loss_sum: float
    count: int
    gradient: tuple[float, ...] | None


def _prepare(pairs, policy, artifact, packing):
    if type(pairs) not in (list, tuple) or not 1 <= len(pairs) <= 32:
        raise ValueError("DPO requires 1–32 pairs per split")
    records, ids, prompts = [], set(), set()
    for pair in pairs:
        if (type(pair) is not TokenizedPreference or type(pair.pair_id) is not str
                or not pair.pair_id.strip() or len(pair.pair_id.encode("utf-8")) > 128):
            raise ValueError("provide a tokenized preference with a 1–128 byte ID")
        if pair.pair_id in ids:
            raise ValueError("DPO pair IDs must be unique")
        if not _sha(pair.source_sha256):
            raise ValueError("DPO requires a source record SHA-256 for every pair")
        if any(type(tokens) is not tuple or not 1 <= len(tokens) <= 32
               or any(type(token) is not int for token in tokens)
               for tokens in (pair.prompt, pair.chosen, pair.rejected)):
            raise ValueError("DPO expects nonempty tuples of 1–32 integer token IDs")
        if pair.chosen == pair.rejected:
            raise ValueError("DPO requires distinct chosen and rejected token sequences")
        ids.add(pair.pair_id)
        prompts.add(pair.prompt)
        user = packing.ChatMessage("user", pair.prompt)
        payload = {"source_sha256": pair.source_sha256}
        for branch in ("chosen", "rejected"):
            answer = getattr(pair, branch)
            chats = (packing.ChatExample(pair.pair_id, (user, packing.ChatMessage("assistant", answer))),)
            layout = packing.pack_examples(chats, vocabulary=artifact.vocabulary, policy=policy, artifact=artifact)
            if layout.examples[0].truncated:
                raise ValueError("DPO requires both completions to fit without truncation")
            audit = packing.audit_layout(layout, chats, vocabulary=artifact.vocabulary, policy=policy, artifact=artifact)
            block, = layout.blocks
            targets = tuple(token for token in block.targets if token != packing.IGNORE_TARGET)
            if not audit.passed or targets != (*answer, artifact.vocabulary.end_id):
                raise ValueError("DPO layout must supervise exactly the assistant completion and its end")
            payload[branch] = (block.token_ids, block.position_ids, block.attention_mask, block.targets)
        records.append({"id": pair.pair_id, "payload": payload})
    return records, ids, prompts


def _evaluate(backend, params, record, *, gradient):
    def completion(branch):
        tokens, positions, visibility, targets = record["payload"][branch]
        audited_count = sum(target != backend.packing.IGNORE_TARGET for target in targets)
        result = backend.architecture.evaluate(tokens, positions, visibility, targets, params, gradient=gradient)
        if type(result.count) is not int or result.count != audited_count:
            raise ValueError(f"DPO {branch} target count differs from the audited layout for pair {record['id']!r}")
        return _Completion(result.loss_sum, result.count, result.gradient)

    return completion("chosen"), completion("rejected")


def _margin(current, reference):
    chosen, rejected = current
    ref_chosen, ref_rejected = reference
    terms = (-chosen.loss_sum, ref_chosen.loss_sum, rejected.loss_sum, -ref_rejected.loss_sum)
    try:
        return math.fsum(terms)
    except OverflowError:
        # A partial sum can overflow before an opposite-signed term cancels it.
        try:
            return float(sum(map(Fraction, terms)))
        except OverflowError as error:
            raise ValueError("DPO relative margin is outside the finite floating-point range") from error


def _loss_scale(logit, beta):
    if not math.isfinite(logit):
        raise ValueError("DPO preference logit must be finite")
    tail = math.exp(-abs(logit))
    loss = max(0.0, -logit) + math.log1p(tail)
    scale = beta * (tail if logit >= 0 else 1.0) / (1.0 + tail)
    return loss, scale


def _scale_difference(chosen, rejected, scale):
    difference = chosen - rejected
    if math.isfinite(difference):
        return scale * difference
    try:
        return float(Fraction(scale) * (Fraction(chosen) - Fraction(rejected)))
    except OverflowError as error:
        raise ValueError("DPO preference gradient is outside the finite floating-point range") from error


def _preference_gradient(chosen, rejected, logit, beta, scale):
    branches = zip(chosen, rejected, strict=True)
    smallest_normal = sys.float_info.min
    if scale >= smallest_normal and logit <= -math.log(smallest_normal):
        return tuple(_scale_difference(a, b, scale) for a, b in branches)
    # Above 1,500 the exponential times beta and two finite gradients is
    # below half the smallest binary64 subnormal. Bound Decimal's input.
    with localcontext(Context(prec=64)):
        tail = (-Decimal(min(abs(logit), 1500.0))).exp()
        coefficient = Decimal(beta) * (tail if logit >= 0 else 1) / (1 + tail)
        return tuple(float(coefficient * (Decimal(a) - Decimal(b))) for a, b in branches)


def _statistics(records, evaluations, references, beta):
    rows = []
    for record, current, reference in zip(records, evaluations, references, strict=True):
        chosen, rejected = current
        margin = _margin(current, reference)
        loss, _ = _loss_scale(beta * margin, beta)
        rows.append({"pair_id": record["id"], "source_sha256": record["payload"]["source_sha256"],
                     "chosen_targets": chosen.count, "rejected_targets": rejected.count,
                     "chosen_logp": -chosen.loss_sum, "rejected_logp": -rejected.loss_sum,
                     "reference_chosen_logp": -reference[0].loss_sum, "reference_rejected_logp": -reference[1].loss_sum,
                     "relative_margin": margin, "loss_nats": loss})
    return {"pairs": len(rows), "positive_relative_margins": sum(row["relative_margin"] > 0 for row in rows),
            "loss_nats_per_pair": math.fsum(row["loss_nats"] for row in rows) / len(rows), "records": rows}


def run_dpo(base_model: bytes, *, base_sha256: str, tokenizer: dict, vocabulary_artifact,
            training, heldout, policy, config, backend: SFTBackend, beta: float,
            until_update: int | None = None, checkpoint: bytes | None = None,
            checkpoint_sha256: str | None = None, reference_model: bytes | None = None,
            reference_sha256: str | None = None) -> DPOResult:
    """Train or resume from the same initial checkpoint and fixed reference."""
    if type(base_model) is not bytes or not _sha(base_sha256) or sha256(base_model).hexdigest() != base_sha256:
        raise ValueError("DPO base model SHA-256 mismatch")
    if not _sha(backend.source_sha256):
        raise ValueError("DPO requires an explicit backend source SHA-256")
    if (checkpoint is None) != (checkpoint_sha256 is None):
        raise ValueError("DPO checkpoint bytes and SHA-256 must be supplied together")
    if (reference_model is None) != (reference_sha256 is None):
        raise ValueError("DPO reference model bytes and SHA-256 must be supplied together")
    if type(beta) not in (int, float) or not 0 < beta <= 100:
        raise ValueError("DPO beta must be a finite number in (0, 100]")
    beta = float(beta)
    if policy.supervision != "assistant_content" or policy.supervise_message_end is not True:
        raise ValueError("DPO requires assistant-content and assistant end supervision")
    if type(policy.block_size) is not int or not 1 <= policy.block_size <= 32:
        raise ValueError("DPO block_size must be between 1 and 32")
    counts = (config.batch_size, config.total_updates, config.accumulation_steps)
    if (any(type(count) is not int or count < 1 for count in counts)
            or config.batch_size > 4 or config.total_updates * config.accumulation_steps > 64):
        raise ValueError("DPO requires batch_size of 1–4 and a budget of 1–64 micro-steps")
    target = config.total_updates if until_update is None else until_update
    if type(target) is not int or not 1 <= target <= config.total_updates:
        raise ValueError("invalid DPO target update")
    architecture, packing, optimizer = backend.architecture, backend.packing, backend.optimizer
    initial = architecture.load_model(base_model, expected_sha256=base_sha256, expected_tokenizer=tokenizer).parameters
    if (vocabulary_artifact.revision != tokenizer["revision"]
            or vocabulary_artifact.vocabulary.vocab_size != initial.vocab_size):
        raise ValueError("DPO vocabulary projection disagrees with the base tokenizer or model size")
    if policy.block_size > initial.max_positions or initial.dimension > 8:
        raise ValueError("DPO blocks must fit the base context and dimension must be at most eight")
    reference = initial
    if reference_model is not None:
        try:
            reference = architecture.load_model(reference_model, expected_sha256=reference_sha256,
                                                expected_tokenizer=tokenizer).parameters
        except ValueError as error:
            raise ValueError(f"DPO reference model: {error}") from error
        if reference.vocab_size != initial.vocab_size:
            raise ValueError("DPO reference vocabulary size differs from the base model")
        if policy.block_size > reference.max_positions or reference.dimension > 8:
            raise ValueError("DPO blocks must fit the reference context and dimension must be at most eight")
    records, train_ids, train_prompts = _prepare(training, policy, vocabulary_artifact, packing)
    validation, heldout_ids, heldout_prompts = _prepare(heldout, policy, vocabulary_artifact, packing)
    if train_ids & heldout_ids or train_prompts & heldout_prompts:
        raise ValueError("DPO train and heldout splits must have disjoint IDs and tokenized prompts")

    context = {
        "backend": "causal-cpu-dpo/v1", "backend_package_sha256": backend.source_sha256,
        "model_config": {"vocab_size": initial.vocab_size, "max_positions": initial.max_positions,
                         "dimension": initial.dimension},
        "tokenizer": tokenizer,
        "method": "direct-preference-optimization/v1",
        "method_sha256": sha256(files(__package__).joinpath("dpo.py").read_bytes()).hexdigest(),
        "base_sha256": base_sha256, "reference_sha256": reference_sha256 or base_sha256, "beta": beta,
        "vocabulary_sha256": vocabulary_artifact.sha256, "packing_policy_sha256": optimizer.digest(asdict(policy)),
        "training_pairs_sha256": optimizer.digest(records), "heldout_pairs_sha256": optimizer.digest(validation),
    }
    @cache
    def reference_scores():
        return ({record["id"]: _evaluate(backend, reference, record, gradient=False) for record in records},
                [_evaluate(backend, reference, record, gradient=False) for record in validation])

    def objective(values, batch, _rng):
        frozen, _ = reference_scores()
        params = replace(initial, values=values)
        losses, gradients = [], []
        for record in batch:
            chosen, rejected = _evaluate(backend, params, record, gradient=True)
            logit = beta * _margin((chosen, rejected), frozen[record["id"]])
            loss, scale = _loss_scale(logit, beta)
            losses.append(loss)
            gradients.append(_preference_gradient(chosen.gradient, rejected.gradient, logit, beta, scale))
        return optimizer.ObjectiveResult(math.fsum(losses), len(batch),
                                         tuple(math.fsum(items) for items in zip(*gradients)))

    if checkpoint is None:
        reference_scores()
        trainer = optimizer.Trainer(initial.values, records, objective, config=config, context=context)
    else:
        trainer = optimizer.Trainer.restore(checkpoint, expected_sha256=checkpoint_sha256,
            initial_parameters=initial.values, records=records, objective=objective, config=config, context=context)
    progress = trainer.state
    if progress["pending_microbatches"]:
        raise ValueError("DPO resume requires a completed optimizer-update boundary")
    distance = target * config.accumulation_steps - progress["micro_step"]
    if distance < 0:
        raise ValueError("DPO target precedes the restored update")
    _, heldout_reference = reference_scores()
    trainer.advance(distance)
    state = trainer.state
    resume = trainer.checkpoint_bytes()
    model = trainer.export(lambda values, identity, checkpoint_id:
        architecture.serialize_model(replace(initial, values=values), tokenizer,
                                     run_identity_sha256=identity, checkpoint_sha256=checkpoint_id))
    adapted = replace(initial, values=trainer.parameters)
    before = heldout_reference if reference is initial else [
        _evaluate(backend, initial, record, gradient=False) for record in validation
    ]
    after = [_evaluate(backend, adapted, record, gradient=False) for record in validation]
    report = {
        "schema": "model-posttraining.dpo-result/v1", "identity": context,
        "run_identity_sha256": trainer.identity_sha256, "checkpoint_sha256": sha256(resume).hexdigest(),
        "model_sha256": sha256(model).hexdigest(), "completed_updates": state["adam_step"],
        "training_pairs_seen": state["objective_weight_seen"],
        "heldout_before": _statistics(validation, before, heldout_reference, beta),
        "heldout_after": _statistics(validation, after, heldout_reference, beta),
    }
    return DPOResult(resume, model, report)
