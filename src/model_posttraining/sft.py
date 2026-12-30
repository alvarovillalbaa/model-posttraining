"""Compose audited assistant-only labels with a caller-selected CPU backend."""

from dataclasses import dataclass, replace
from hashlib import sha256
from importlib.resources import files
import math
import re

_METHOD = "assistant-content-sft/v1"
_IGNORE_TARGET = -100


@dataclass(frozen=True)
class SFTBackend:
    """Explicit architecture, packing and optimizer modules plus their source identity."""

    architecture: object
    packing: object
    optimizer: object
    source_sha256: str


@dataclass(frozen=True)
class SFTResult:
    checkpoint: bytes
    model: bytes
    report: dict


def _digest(raw):
    return sha256(raw).hexdigest()


def _validate_contract(policy, config):
    if policy.supervision != "assistant_content" or policy.supervise_message_end is not False:
        raise ValueError("SFT requires assistant-content supervision without message ends")
    if type(policy.block_size) is not int or not 1 <= policy.block_size <= 32:
        raise ValueError("SFT block_size must be between 1 and 32")
    counts = (config.batch_size, config.total_updates, config.accumulation_steps)
    if (any(type(count) is not int or count < 1 for count in counts)
            or config.batch_size > 4 or config.total_updates * config.accumulation_steps > 64):
        raise ValueError("SFT requires batch_size of 1–4 and a budget of 1–64 micro-steps")


def _supervised_work(layout):
    """Identify each audited example by its scored causal contexts and labels."""
    work = {}
    for block in layout.blocks:
        final_queries = {origin.example_id: index for index, (origin, target)
                         in enumerate(zip(block.origins, block.targets)) if target != _IGNORE_TARGET}
        for example_id, final in final_queries.items():
            # Positions reset at each example and the audit proves segment-local causal visibility.
            start = final - block.position_ids[final]
            end = final + 1
            work[example_id] = (block.token_ids[start:end], block.targets[start:end])
    return work


def _prepare(examples, policy, artifact, packing):
    if type(examples) not in (list, tuple) or not 1 <= len(examples) <= 32:
        raise ValueError("SFT requires 1–32 chat examples per split")
    layout = packing.pack_examples(examples, vocabulary=artifact.vocabulary, policy=policy, artifact=artifact)
    audit = packing.audit_layout(layout, examples, vocabulary=artifact.vocabulary, policy=policy, artifact=artifact)
    if not audit.passed:
        raise ValueError("SFT layout failed the packing audit")
    if any(example.truncated for example in layout.examples):
        raise ValueError("SFT examples must fit without truncation")
    work = _supervised_work(layout)
    if work.keys() != {example.example_id for example in examples}:
        raise ValueError("every SFT example requires an assistant-content target")
    records = [{"id": f"block/{index}", "payload": {
        "token_ids": block.token_ids, "position_ids": block.position_ids,
        "attention_mask": block.attention_mask, "targets": block.targets,
    }} for index, block in enumerate(layout.blocks)]
    return layout, records, work


def _evaluate(architecture, params, records, *, gradient):
    results = []
    for row in records:
        block = row["payload"]
        targets = block["targets"]
        audited_count = sum(target != _IGNORE_TARGET for target in targets)
        result = architecture.evaluate(block["token_ids"], block["position_ids"], block["attention_mask"],
                                       targets, params, gradient=gradient)
        if type(result.count) is not int or result.count != audited_count:
            raise ValueError(f"SFT target count differs from the audited block {row['id']}")
        results.append(result)
    return results


def _metrics(results):
    total = math.fsum(result.loss_sum for result in results)
    count = sum(result.count for result in results)
    return {"targets": count, "loss_sum_nats": total, "loss_nats_per_target": total / count}


def run_sft(base_model: bytes, *, base_sha256: str, tokenizer: dict, vocabulary_artifact,
            training, heldout, policy, config, backend: SFTBackend, until_update: int | None = None,
            checkpoint: bytes | None = None, checkpoint_sha256: str | None = None) -> SFTResult:
    """Train or resume to an absolute optimizer-update boundary."""
    if type(base_model) is not bytes or _digest(base_model) != base_sha256:
        raise ValueError("SFT base model SHA-256 mismatch")
    if type(backend.source_sha256) is not str or re.fullmatch("[0-9a-f]{64}", backend.source_sha256) is None:
        raise ValueError("SFT requires an explicit backend source SHA-256")
    if (checkpoint is None) != (checkpoint_sha256 is None):
        raise ValueError("SFT checkpoint bytes and SHA-256 must be supplied together")
    _validate_contract(policy, config)
    target = config.total_updates if until_update is None else until_update
    if type(target) is not int or not 1 <= target <= config.total_updates:
        raise ValueError("invalid SFT target update")
    architecture, packing, optimizer = backend.architecture, backend.packing, backend.optimizer
    loaded = architecture.load_model(base_model, expected_sha256=base_sha256, expected_tokenizer=tokenizer)
    initial = loaded.parameters
    if (vocabulary_artifact.revision != tokenizer["revision"]
            or vocabulary_artifact.vocabulary.vocab_size != initial.vocab_size):
        raise ValueError("SFT vocabulary projection disagrees with the base tokenizer or model size")
    if policy.block_size > initial.max_positions or initial.dimension > 8:
        raise ValueError("SFT blocks must fit the base context and dimension must be at most eight")

    train_layout, records, train_work = _prepare(training, policy, vocabulary_artifact, packing)
    heldout_layout, validation, heldout_work = _prepare(heldout, policy, vocabulary_artifact, packing)
    if train_work.keys() & heldout_work.keys():
        raise ValueError("SFT heldout split must have distinct IDs")
    training_by_work = {work: example_id for example_id, work in train_work.items()}
    for example_id, work in heldout_work.items():
        if work in training_by_work:
            raise ValueError(f"SFT heldout split example {example_id!r} has the same supervised work as "
                             f"training example {training_by_work[work]!r} after packing")
    context = {
        "backend": "causal-cpu-sft/v1", "backend_package_sha256": backend.source_sha256,
        "model_config": {"vocab_size": initial.vocab_size, "max_positions": initial.max_positions,
                         "dimension": initial.dimension},
        "tokenizer": tokenizer, "vocabulary_sha256": vocabulary_artifact.sha256,
        "method": _METHOD, "method_sha256": _digest(files(__package__).joinpath("sft.py").read_bytes()),
        "base_sha256": base_sha256,
        "training_layout_sha256": optimizer.digest(train_layout.to_dict()),
        "heldout_layout_sha256": optimizer.digest(heldout_layout.to_dict()),
    }

    def objective(values, batch, _rng):
        results = _evaluate(architecture, replace(initial, values=values), batch, gradient=True)
        gradient = tuple(math.fsum(coordinate) for coordinate in zip(*(row.gradient for row in results)))
        return optimizer.ObjectiveResult(math.fsum(row.loss_sum for row in results),
                                         sum(row.count for row in results), gradient)

    if checkpoint is None:
        trainer = optimizer.Trainer(initial.values, records, objective, config=config, context=context)
    else:
        trainer = optimizer.Trainer.restore(checkpoint, expected_sha256=checkpoint_sha256,
            initial_parameters=initial.values, records=records, objective=objective, config=config, context=context)
    progress = trainer.state
    if progress["pending_microbatches"]:
        raise ValueError("SFT resume requires a completed optimizer-update boundary")
    distance = target * config.accumulation_steps - progress["micro_step"]
    if distance < 0:
        raise ValueError("SFT target precedes the restored update")
    trainer.advance(distance)
    state = trainer.state
    heldout_before = _metrics(_evaluate(architecture, initial, validation, gradient=False))
    heldout_after = _metrics(_evaluate(architecture, replace(initial, values=trainer.parameters),
                                       validation, gradient=False))
    resume = trainer.checkpoint_bytes()
    model = trainer.export(lambda values, identity, checkpoint_id:
        architecture.serialize_model(replace(initial, values=values), tokenizer,
                                     run_identity_sha256=identity, checkpoint_sha256=checkpoint_id))
    report = {
        "schema": "model-posttraining.sft-result/v1", "identity": context,
        "run_identity_sha256": trainer.identity_sha256, "model_sha256": _digest(model),
        "checkpoint_sha256": _digest(resume), "completed_updates": state["adam_step"],
        "training_targets_seen": state["objective_weight_seen"],
        "heldout_before": heldout_before, "heldout_after": heldout_after,
    }
    return SFTResult(resume, model, report)
