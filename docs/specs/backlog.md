# Post-training backlog

Last updated: 2026-12-26

The [local SFT reference](sft-v1.md) covers the first five tasks on the CPU
backend using explicit artifact and packing identities.

- [x] Select one local adapter, permitted external base model, and portable export format.
- [x] Load and bind exact base/tokenizer/config identities from an external artifact.
- [x] Apply explicit chat formatting and assistant-content targets through the native packer.
- [x] Train/resume a bounded SFT fixture with a separate held-out split.
- [x] Export and reload full adapted weights with parent lineage in the matching checkpoint and report.
- [x] Add a [local preference objective](dpo-v1.md) with chosen/rejected data references.
- [x] Add [offline reward/rollout integration](reward-v1.md) with explicit environment/evaluator versions.
- [ ] Add optional managed adapters only after access, export, licensing and budget choices.
- [ ] Record external evaluation and safety regressions for each frozen candidate.

Original planning inputs: Lab's Post-Training backlog and section 12 of its
master blueprint. Source hashes and current destinations are in
[the relocation map](../provenance/repository-expansion-map.json).
