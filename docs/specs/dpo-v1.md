# Direct preference optimization v1

Last updated: 2026-11-20

Use `run_dpo` with the explicit CPU backend and portable base-model inputs
described in [SFT v1](sft-v1.md). The base weights initialize the trainable
policy and also provide the default frozen reference. To choose a separate
portable checkpoint, supply its bytes and expected SHA-256 together as
`reference_model` and `reference_sha256`. This checkpoint is loaded with the
same tokenizer revision and content digest. It must share the base vocabulary
size and support the requested packing block. Its width may differ within
the CPU dimension bound. The reference scores are computed once per branch
of each split and reused throughout the invocation.

```python
from model_posttraining import TokenizedPreference, run_dpo

pair = TokenizedPreference("example", prompt_ids, chosen_ids, rejected_ids, source_sha256)
result = run_dpo(
    base_bytes, base_sha256=base_sha256, tokenizer=tokenizer_reference,
    vocabulary_artifact=vocabulary_projection, training=(pair,),
    heldout=heldout_pairs, policy=packing_policy, config=optimizer_config,
    backend=backend, beta=0.7,
    reference_model=reference_bytes, reference_sha256=reference_sha256,
)
```

## Pair and layout contract

Supply the token IDs as nonempty tuples for one user prompt and two distinct
assistant completions. `source_sha256` identifies the exact caller-selected
preference record. The caller owns comparison labels, tokenization and source
validation. A tokenizer can map different source strings to identical IDs.
The trainer rejects equal token sequences even if the source bytes differ.
For a bound JSONL export, hash the full accepted line so the source
digest covers both completions as well as its verification provenance.
For a [teacher-lineage export](https://github.com/alvarovillalbaa/model-distillation/blob/main/docs/specs/teacher-lineage-v1.md),
the same full-line digest also binds both emission records. Identical tokens
under a different declared teacher revision can yield identical learned
parameters and a different checkpoint identity.

Use `supervision="assistant_content"` and `supervise_message_end=True` on
the packing policy. Each branch is individually rendered and audited. The only
scored targets are the assistant completion tokens and its final end marker.
User tokens condition both branches. Both branches must fit without
truncation. Each split requires 1–32 pairs. Pair IDs must be unique across the
two splits, and exact tokenized prompts must be disjoint between splits.
The architecture must report an integer target count equal to the number of
audited supervised positions for each branch. The trainer checks this during
reference scoring, gradient evaluation and held-out scoring.
[Worked end-target example](../references/theory.md#both-policies-must-score-the-same-targets)

The CPU reference supports at most 32 positions per block, hidden dimension
at most eight, batches of at most four pairs, at most 64 micro-steps, and
finite beta in `(0, 100]`. The architecture, data packer and optimizer are
explicit caller-selected modules, supplied through the same `SFTBackend`
descriptor used by the SFT path.

## Optimization and readback

The loss uses the sum of log probabilities within each branch. The optimizer
then averages the loss and gradient over pairs, including during gradient
accumulation. The returned held-out report carries per-branch target counts,
current and frozen reference log probabilities, relative margins and loss.
A positive relative margin means the policy's chosen-vs-rejected gap is
larger than the reference's gap. With a distinct reference this can already
hold before the first update. Compare `heldout_after` with `heldout_before`
to measure the change during training. A short completion may already have
the larger raw probability at initialization.
[Derivation and numeric example](../references/theory.md#preference-optimization-compares-two-conditional-responses)

The relative margin combines all four represented branch scores. A
floating-point overflow during their sum triggers exact accumulation.
A final margin outside the finite floating-point range raises
`ValueError`. The scaled margin must also be finite.
[Worked cancellation example](../references/theory.md#cancel-large-terms-before-rounding-the-margin)

The gradient scales the difference of the two finite branch derivatives.
The trainer keeps representable results when that subtraction overflows
or when the logistic coefficient enters the subnormal range. The reported
loss can round to zero while the scaled gradient is still nonzero.
[Worked gradient examples](../references/theory.md#scale-the-gradient-before-rounding)

Use `until_update=N` to stop at a completed update. To resume, pass its
checkpoint and independent `checkpoint_sha256`, plus the original base,
reference, tokenizer, packing policy, backend identity, datasets, beta and
optimizer configuration. The run binds the base and reference in separate
roles and records both packed splits including every source record digest.
On resume, the trainer validates the checkpoint pin, current run identity and
requested update boundary before scoring any reference or policy branch. It
still loads the model artifacts and audits the packed pairs to establish that
identity.
[Worked resume example](../references/theory.md#verify-resume-before-scoring-the-reference)

For a fixed runtime, method source and inputs, uninterrupted and resumed runs
to the same update produce identical checkpoint and full-model bytes. The
portable export carries the tokenizer, checkpoint and run identities.

The method source digest is part of resume identity. Use the source snapshot
recorded by the checkpoint when resuming a run from an earlier method.

The contract covers the local CPU objective. Reward-based methods and other
backends require their own acceptance.
