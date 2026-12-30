# CPU post-training reference tests

Last updated: 2026-11-21

Supply the three backend packages explicitly. From the component checkout
with the Lab source components available, run:

```sh
PYTHONPATH=src:../model-pretraining/packages/model-architectures/src:../model-data/packages/model-tokenizers/src:../model-data/src:../model-pretraining/src python3 -B -m unittest discover -s tests -v
```

The T2 suite exercises the real architecture, packer, auditor and optimizer.
It covers the uniform-head masked loss, causal influence from masked
context, exact resumed bytes, base and tokenizer pins, held-out disjointness,
zero targets, truncation and rejection of a checkpoint between updates.
The SFT objective test checks the first AdamW moment across blocks with one
and three targets. The count regressions exercise training and both
held-out scoring phases and check that the serializer is never called
when a backend reports a count that disagrees with the audited block.
Lab checks that a scorer that includes the assistant end marker cannot
produce a candidate for evaluation.
Lab candidate handoff (local Lab record `docs/results/2026/11-21/sft-audited-target-count.md`)

The DPO suite checks a uniform-head unequal-length pair, explicit end
targets and per-pair weighting. It also compares the analytic gradient to
a centered finite difference from unpadded causal prefixes with an independent
reference of a different width. It reverses pair order to check the update
direction, tests numeric saturation, and checks missing, stale, malformed and
incompatible reference artifacts. Resume must reproduce the exported bytes
and reject changed input lineage or swapped base and reference roles.
The target-count regression removes an audited end marker during reference,
training, and adapted held-out scoring with the real CPU evaluator. It also
checks a floating-point count that equals the expected integer numerically.
Lab's verified preference handoff (local Lab record `docs/results/2026/11-20/dpo-audited-target-count.md`)

The resume preflight tests count evaluator calls for an incorrect checkpoint
pin, changed held-out lineage and a target before the restored update. Each
case stops before scoring. A valid independently referenced resume scores
each frozen branch once and produces the uninterrupted output bytes.
Lab resume preflight result (local Lab record `docs/results/2026/11-20/dpo-resume-scoring-preflight.md`)
