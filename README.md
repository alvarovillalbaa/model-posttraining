# model-posttraining

<!-- project-family:start -->
> **Project family:** [AI Research Lab](https://github.com/alvarovillalbaa#ai-research-lab) · **Area:** Model post-training
<!-- project-family:end -->

Last updated: 2026-12-30

Adapt an existing language-model checkpoint with supervised, preference, or reward-based post-training.

**Status:** Local supervised fine-tuning and direct preference optimization
compose a caller-selected CPU backend. Both export full portable weights and
a separate resume checkpoint. [Reward-weighted regression](docs/specs/reward-v1.md)
adds offline adaptation from scored rollouts using the same CPU backend.

[Post-training method discovery](docs/specs/method-discovery.md) · [AI Lab research program](https://github.com/alvarovillalbaa/ai-lab/blob/main/docs/research/training-factory/README.md)

[2027 implementation plan · Local SFT, preferences, rewards and discovery](docs/roadmap/2027.md)

## Independent consumer

Supply compatible base weights, their digest, a full tokenizer identity,
a vocabulary projection, pretokenized prompts and responses, and explicit
packing and optimizer policies. The [SFT v1 contract](docs/specs/sft-v1.md)
shows how to select the architecture, packer and optimizer modules.
[DPO v1](docs/specs/dpo-v1.md) accepts tokenized chosen/rejected pairs with
source-record digests and an optional separately pinned reference policy.
Both checkpoints may come from any producer that provides the expected
portable format.

For admitted text rows, the [fixed chat template](docs/specs/chat-v1.md)
builds audited assistant-only batches and matching generation prompts.
Its integration checks also use a caller-selected Model Tokenizers package.

## Start here

Read [masked SFT and preference objectives](docs/references/theory.md) for the
shifted-target calculation and the distinction between context and loss.
The [test guide](tests/README.md) exercises the actual backend and resume
contract. The [component specification](docs/specs/README.md) and
[scoped backlog](docs/specs/backlog.md) retain the remaining product scope.

[Training-probe operators](docs/specs/discovery-operators-v1.md) provide
constraint gradients and label acquisition arithmetic for the two proposed
post-training methods. These functions require explicit numerical inputs.
No scientific run or model improvement is claimed.

## Local wheel

Import `run_sft`, `run_dpo` and `SFTBackend` from the installed
`model_posttraining` library. The caller supplies the backend modules.
The CPU reference tests explicitly install Model Architectures, Model Data
and Model Pretraining to exercise that interface.
Build and verify a local wheel (local Lab record `docs/references/local-wheel-verification.md`)

## Ownership

This component owns SFT chat formatting/loss masking, preference objectives,
reward-based model adaptation, adaptation checkpoint/resume, and portable
adapted-model or adapter export.

The first independent consumer supplies an existing base model. Optional base
models from [model-pretraining](https://github.com/alvarovillalbaa/model-pretraining)
use the same artifact seam. Synthetic/preference data construction remains in
model-distillation; generic scoring remains in open-evals; reusable environment
dynamics remain in rl-environments.

## Composition and terms

Lab may assemble pinned releases of this component; this component never
requires Lab or a sibling checkout. Exchanges use explicit versioned artifact
or endpoint references. Optional adapters must declare their own dependencies.

[Source history and relocation map](SOURCES.md) explains the split.
MIT covers authored code and documentation. Third-party models, data, tools,
and services retain their own terms. No source recovery, paid job, provider
acceptance, or scientific result is established by these specifications.

[References](REFERENCES.md) · [Sources](SOURCES.md) · [Evidence limits](GAPS.md)
