# Assistant-content supervised fine-tuning v1

Last updated: 2026-11-25

## Select a backend

The reference uses the Python 3.11+ standard library for orchestration. The
caller supplies three compatible modules explicitly. Model Architectures
loads, evaluates and serializes the portable model. Model Data renders
and independently audits the pretokenized chat layout. The local optimizer
in Model Pretraining advances AdamW and restores the complete training state.
Supplying the optimizer does not require running base pretraining.

```python
import model_architectures as architecture
import model_data as packing
import model_pretraining as optimizer
from model_posttraining import SFTBackend, run_sft

backend = SFTBackend(architecture, packing, optimizer, backend_source_sha256)
result = run_sft(
    base_bytes, base_sha256=expected_base_sha256, tokenizer=tokenizer_reference,
    vocabulary_artifact=vocabulary_projection, training=training_chats,
    heldout=heldout_chats, policy=packing_policy, config=optimizer_config,
    backend=backend,
)
```

The caller supplies a pinned `tiny-causal-weights/v1` parent, the separately
verified tokenizer's `revision` and `sha256`, and a vocabulary projection
loaded by Model Data. The projection carries its own SHA-256 and must name
the selected tokenizer revision. Its vocabulary size must equal the
parent model's vocabulary. Supply `ChatExample` objects, `PackingPolicy`
and `RunConfig` from the selected modules. The backend fingerprint identifies
these exact source modules and is a caller-supplied identity.

## Targets and bounds

Both splits require 1–32 examples with disjoint IDs and disjoint complete
supervised examples. Blocks have at most 32 entries and must fit the parent context.
The parent hidden dimension is at most eight. The optimizer has at most
four blocks per batch and 64 total micro-steps. The method requires
`assistant_content` supervision and excludes end markers. Every example
must retain at least one supervised target. Truncated examples are rejected.
Both layouts pass the independent packing audit.

The split check runs on those audited layouts before optimizer creation
or checkpoint restore. For each example, it takes the causal token
prefix through the last loss-bearing query and its aligned target
vector. A training and held-out example with the same prefix and
targets are equivalent for the SFT objective. The check ignores
padding and block offsets and reports both example IDs. Changes to a
label or to context visible at a scored position contribute to the
comparison. Two examples can still share some individual predictions.
[Worked split example](../references/theory.md#compare-the-models-scored-inputs-across-splits)

The objective sums token negative log likelihoods and analytic gradients
over the supervised targets. The optimizer divides the accumulated gradient
by the accumulated target count. Held-out observations record target count,
summed nats and nats per target before and after adaptation.
The backend must return an integer count equal to the number of supervised
targets in each audited block. This applies to training and both held-out
evaluations. A mismatch fails the run before its checkpoint and portable
model are serialized.
[Worked target-count example](../references/theory.md#bind-the-denominator-to-the-audited-targets)

## Resume, export and lineage

Use `until_update=N` to stop after a completed optimizer update. To continue,
supply `checkpoint` and its independent `checkpoint_sha256` and use the intended
absolute `until_update` with the original configuration. Resume validates
optimizer, sampler, RNG and gradient state through the selected optimizer
and checks the exact parent, tokenizer, vocabulary projection, both layouts,
backend and method identities. Checkpoints caught during gradient accumulation
and targets earlier than the restored update are rejected.

The result exposes `checkpoint`, `model` and `report`. The portable model
contains complete adapted weights and the full tokenizer identity. Its
checkpoint and run digests link it to the adaptation report, which carries
the base weight identity. The checkpoint is the resume artifact.

### Read back the training inputs

The training layout digest covers the packer's complete description of the
layout. The optimizer dataset digest covers the ordered records actually
given to the optimizer. SFT creates one record per training block, named
`block/0`, `block/1`, and so on. Each payload carries `token_ids`,
`position_ids`, `attention_mask`, and `targets`. An independent reader can
rebuild both hashes from the selected chats, vocabulary and packing policy.
To identify the intended trainer, take the expected method and backend
digests from the frozen run plan.
[Lab readback example](../../../lab/experiments/controller_model_comparison/README.md#rebuild-the-training-evidence)

The [worked loss calculation](../references/theory.md) explains the
role boundary. The [test guide](../../tests/README.md) exercises actual
portable model bytes, masking, export and deterministic resume.
