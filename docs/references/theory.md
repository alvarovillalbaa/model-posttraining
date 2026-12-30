# Masked adaptation and preference objectives

Last updated: 2026-12-02

The [local SFT path](../specs/sft-v1.md) applies assistant-content targets to
a compatible external model. The [local DPO path](../specs/dpo-v1.md) compares
two responses to the same prompt under a trainable policy and a frozen reference.

## SFT changes which tokens are supervised

Supervised fine-tuning teaches an existing model using supplied prompt/response
examples. A chat template defines the serialized tokens and role boundaries.
A binary mask `m_t` selects the positions whose next-token errors contribute:

```text
L_SFT = -sum_t m_t * log p_theta(x_t | x_<t) / sum_t m_t
```

The template and mask are part of the experiment identity. An assistant-only
policy excludes declared user/system positions and padding from loss; other
policies need their own explicit definition. Masking a token's loss does not
remove that token from the context seen by later assistant predictions.

Suppose a toy sequence has one user target with probability 0.1 and one assistant
target with probability 0.8. With mask `[0,1]`, the mean supervised loss is
`-log(0.8) = 0.22314355`, not the unmasked mean `1.26286432`. Changing the
masked position's target probability must not change this scalar masked loss.
The local trainer rejects any example without a supervised position.

## Follow the shifted target

Consider `[BOS, USER, question, END, ASSISTANT, O, K, END]`. The logit at
`ASSISTANT` predicts `O`, and the logit at `O` predicts `K`. These are the
two supervised edges. The user's question remains in the causal context of
both predictions. Changing its token can change their probabilities and
gradients even though the question has no supervised label. At a uniform
16-way head, the two losses sum to `2 ln(16)` and average to `ln(16)`.
The tests check this identity and change the masked user context while
holding the assistant targets fixed.

When accumulating gradients from batches of different lengths, add the
unnormalized gradients and divide by the total number of supervised targets.
For example, a batch with one target and a batch with three targets should
contribute one quarter and three quarters of the combined mean. Averaging
the two batch means would assign each batch one half.

### Bind the denominator to the audited targets

The packer defines the supervision mask, and the architecture returns the
gradient sum and its target count. The optimizer divides by the total
number of targets over the accumulation window. If a block has one target
and the next has three, the denominator is four. A count of one for the
second block would halve that denominator and double the mean gradient
if both gradient sums were otherwise correct.

At a uniform 16-token head, a token that appears once in these four targets
has mean bias gradient `1/16 - 1/4 = -3/16`. From a zero first moment and
AdamW `beta1 = 0.9`, this gives a first moment of `-0.01875` when clipping
is inactive. The owner test checks that moment in the serialized checkpoint.

A scoring backend can also change the event being measured. For assistant
content `A`, including the subsequent end marker changes a one-target loss
into a two-target loss. The block audit and the returned integer count must
agree during both training and held-out evaluation. Equal counts can still
hide a substitution of one target for another. The packing audit verifies
the input layout, while independent causal tests exercise the scorer.
[Owner examples](../../tests/integration/test_sft.py) · Candidate handoff (local Lab record `docs/results/2026/11-21/sft-audited-target-count.md`)

### Compare the model's scored inputs across splits

Suppose training contains a user prompt `q` and assistant answer `ab`.
A held-out record has the same prompt and answer followed by a user note
`café`. The final user note occurs after the queries that predict `a`
and `b`. Causal attention and assistant-content supervision give both
rows the same loss-bearing contexts and labels. They contribute the same
loss and parameter gradient at the same model weights.

For each example, the split check keeps its token prefix through the
last query with a supervised target. It also keeps the shifted labels over
that prefix. The final label belongs to the comparison even though the
token it predicts lies one position after the query. Example-local
position resets and isolated attention make the comparison independent
of which neighboring examples share a block and where padding sits.

Changing a user message before a later supervised assistant reply changes
the context for that reply. Changing a label changes the next-token
objective even when the context is identical. These are distinct complete
examples under the comparison.
[Packing visibility](https://github.com/alvarovillalbaa/model-data/blob/main/docs/specs/chat-packing-v1.md#targets-and-visibility) · Lab regression and verification (local Lab record `docs/results/2026/11-25/sft-supervised-split.md`)

## Preference optimization compares two conditional responses

A chosen/rejected pair supplies a ranking for one prompt. For DPO, let `pi_theta`
be the trainable policy, `pi_ref` a fixed reference policy, and beta a declared
positive coefficient. For one pair, define:

```text
delta = log(pi_theta(chosen|prompt) / pi_ref(chosen|prompt))
      - log(pi_theta(rejected|prompt) / pi_ref(rejected|prompt))
L_DPO = -log(sigmoid(beta * delta))
```

The paper substitutes a policy/reference log ratio into the Bradley–Terry
preference model. Both completions share one prompt, so the prompt-only
normalizing term cancels when their rewards are subtracted.
[Direct Preference Optimization, section 4](https://arxiv.org/html/2305.18290v3)

The sequence log probability is the sum of teacher-forced next-token log
probabilities for the response and its end marker. With a uniform
16-token model and the prompt held fixed, `A` with its end marker has
log probability `-2 log(16)`. `AA` with its end marker has
`-3 log(16)`. When the current policy and reference agree, both log ratios
are zero and the DPO loss is `log(2)`, even though the shorter completion
already has higher raw probability. If the chosen ratio later reaches 2
and the rejected ratio remains 1, beta 1 gives `log(1.5) = 0.40546511`.

The base checkpoint decides where optimization starts. The reference
checkpoint sets the baseline for every comparison. For equal-length responses
`A` and `B`, suppose the base has uniform logits and the reference has
constant logits of `+1` for `A` and `-0.5` for `B` at each position. The
shared end-token score and the softmax normalizer cancel in each gap. The
base gap is `0` and the reference gap is `1.5`, so `delta = -1.5` and beta 1
gives an initial loss of about `1.7014` nats. Reversing the pair gives
`delta = 1.5` and about `0.2014` nats before any update. When comparing
reference choices, start from each run's initial margin or compare raw
policy gaps on the same pairs.

For the analytic gradient, write the two current scores as negative log
likelihoods `N_chosen` and `N_rejected`. The fixed reference contributes no
gradient. The chain rule gives
`beta * sigmoid(-beta * delta) * (grad N_chosen - grad N_rejected)`.
For one pair, a small gradient descent step increases its relative margin
to first order when the gradient is nonzero. Over many pairs, updates can
trade one margin against another. The microbatch weight is the number of
pairs, regardless of response lengths. The [v1 API](../specs/dpo-v1.md)
specifies the packing and resume contracts.

### Cancel large terms before rounding the margin

Write each completion's negative log likelihood as a positive loss. The
relative margin is `-N_chosen + N_ref_chosen + N_rejected - N_ref_rejected`.
Suppose the policy assigns a loss of about 5.42 to the chosen branch and
`1e308` to the rejected branch. The reference assigns `1e308` to both.
The two reference terms cancel, leaving a margin that rounds to `1e308`
in binary64. A running sum can encounter two positive `1e308` terms
before reaching the last negative term. Their sum exceeds the largest
finite binary64 value, about `1.798e308`. The trainer falls back to an
exact sum of the four represented branch losses when this happens.

Rounding the two policy gaps separately can also erase a difference.
Take current branch losses 5 and `1e308` and reference losses 6 and
`1e308`. The two huge terms cancel and the margin is 1. If each gap
rounds first, both round to the same value and their difference is zero.
The Lab scorer combines the four represented log probabilities exactly
before rounding the resulting margin.

For `z = beta * delta`, compute the loss as
`max(0, -z) + log1p(exp(-abs(z)))`. Its exponential argument is always
nonpositive. Reversing the first pair with `beta = 1/16` gives loss
`6.25e306` to binary64 precision, even though `exp(6.25e306)` cannot
be represented. These steps preserve information across the four scores.
Precision already lost within a branch score is outside this calculation.
Lab preference replay (local Lab record `docs/results/2026/11-21/dpo-finite-relative-margin.md`)

### Scale the gradient before rounding

For one parameter, suppose the chosen branch gradient is `-1e308`
and the rejected branch gradient is `+1e308`. At a zero logit and
beta `0.5`, the coefficient is `0.25`. Subtracting the branch gradients
first overflows. The scaled difference is `-5e307` and fits in binary64.
The trainer evaluates the scaled difference with exact rational arithmetic
when the ordinary subtraction overflows.

At a logit of `800` and beta `1`, the coefficient is about `3.67e-348`.
The reported loss rounds to zero. Multiplying the coefficient by the
same branch difference gives about `-7.34e-40`, which the optimizer can
still use. Evaluating the coefficient and product at higher precision
before rounding preserves that update. The fixture uses a real CPU policy
with opposing output-head weights and checks the saved Adam first moment.
Portable readback and worked optimizer values (local Lab record `docs/results/2026/11-21/dpo-scaled-gradient.md`)

### Identical token sequences provide no preference gradient

For one prompt, identical chosen and rejected token sequences get the
same log probability from each policy. Each policy's chosen-minus-rejected
gap is zero for every parameter vector. The DPO loss stays at `log(2)`
and the pair's gradient is zero. A pair with distinct sequences can
have zero margin at initialization and still supply a nonzero gradient.
If the identical pair were included in a two-pair batch, it would still
count toward the average and halve the other pair's gradient contribution.
[DPO objective, equation 7](https://arxiv.org/html/2305.18290v3#S4)

For example, `"4"` and `" 4 "` are distinct source strings. A tokenizer
that strips surrounding whitespace would give them identical IDs.
The trainer checks the sequences after tokenization and rejects the pair.
Preference construction and batch replay (local Lab record `docs/results/2026/11-20/preference-pair-distinctness.md`)

### Both policies must score the same targets

For completion `A`, the audited target list is `A, end`. Suppose the frozen
reference assigns log probability `-4.5772` to `A` and `-5.5772` to the end
marker. The chosen completion's log probability is about `-10.1544` with both
targets. If a backend drops the marker on that branch alone, the reported
chosen score rises by about `5.58` and the relative margin falls by the same
amount. The policy and reference are then evaluating different events.
[DPO log-ratio objective](https://arxiv.org/html/2305.18290v3#S4)

In the Lab fixture, the correct initial margin for the pair is `-1.5`.
Scoring the frozen reference's chosen branch without its end marker changes
that initial margin to about `-7.08`, with the trainable weights fixed. A
count of 1 for a branch with two audited targets exposes the mismatch. The
trainer checks each returned count independently for both branches and all
scoring phases. The check detects missing or extra targets that change the
count. A backend can return the expected count while scoring other positions,
so the fixture also reconstructs scores from causal prefixes.
End-target replay and independent scoring (local Lab record `docs/results/2026/11-20/dpo-audited-target-count.md`)

### Verify resume before scoring the reference

A frozen reference scores both branches of each pair. With two training
pairs and three held-out pairs, setup performs `2 × (2 + 3) = 10`
branch evaluations. Those scores are reused during that invocation.
The optimizer can verify checkpoint compatibility using the packed data
identities and model pins before any of these forward passes run.

In the Lab fixture, appending whitespace to a portable reference artifact
leaves its decoded weights unchanged. The caller can pin the new bytes and
start a run with that artifact. A checkpoint from the earlier run still
binds the original reference digest. The revised resume rejects the new
reference with zero scoring calls. When the supplied inputs match, scoring
once per branch gives the same losses and updates as an uninterrupted run.
[Checkpoint identity and restore](https://github.com/alvarovillalbaa/model-pretraining/blob/main/docs/references/replay.md) · Reference replacement replay (local Lab record `docs/results/2026/11-20/dpo-resume-scoring-preflight.md`)

### Rebuild the selected pairs before readback

The objective uses the tokens and mask. The checkpoint also binds the
accepted source record for each pair. If another teacher supplies the same
answer, the loss and update can be identical while the source row's digest
changes. An independent reader can reconstruct the ordered pair records
from the selected export and compare their digests with both the DPO
context and the optimizer's dataset identity. Scoring then checks what
the stored parameters predict on the held-out pairs.
Worked provenance check (local Lab record `docs/results/2026/11-21/dpo-selected-training-pairs.md`)

Before training, the caller can also replay the accepted export against
its selected verification and teacher records. A fresh verification of
the same tokens produces a new source record. The trainer carries the
record's digest into the checkpoint, while the export replay checks that
the digest came from the selected evidence.
Teacher lineage replay (local Lab record `docs/results/2026/11-21/teacher-lineage-export-replay.md`)

## Start a new run from portable weights

The base model supplies the configuration, tokenizer identity and initial
parameter vector `θ₀`. The SFT run starts its own Adam moments at zero.
The first update uses the newly supervised gradient to form
`m₁ = (1 − β₁) g₁` and `v₁ = (1 − β₂) g₁²` coordinate by coordinate.
That update depends on the chat layout's target mask and `θ₀`. Subsequent
SFT resume reads the SFT moments, progress and other optimizer state from
the adaptation checkpoint.

Two compatible parent artifacts can encode the same `θ₀` and carry
different producer run identities. With identical supervised inputs and
optimizer settings, their numerical trajectories can agree. Their raw
artifact hashes differ, so their adaptation identities also differ. The
base hash in the adaptation checkpoint binds the exact ancestor when the
run resumes. The indexed Lab handoff (local Lab record `experiments/indexed_sft_handoff/README.md`)
exercises both a fresh run with the altered parent and a rejected resume.

The SFT backend digest also binds the selected optimizer source when the
caller includes it in the digest. For example, changing only Model
Pretraining's AdamW underflow rule changes the indexed Lab fixture's backend
digest. The same parent and supervised inputs can start a fresh adaptation
with the new backend. Resuming the earlier adaptation requires its original
backend digest and exact source for reproducibility.
[Optimizer arithmetic and worked example](https://github.com/alvarovillalbaa/model-pretraining/blob/main/docs/references/theory.md#keep-a-representable-adamw-update-through-underflow)

## Keep data policy, model updates, and evaluation separate

Model-distillation owns eligibility and preference-record construction.
The caller prepares tokenized pairs and supplies their source digests.
DPO holds the reference policy fixed while AdamW updates the trainable
parameter vector initialized from the parent. Reward-based methods additionally require
versioned reward/environment provenance and observed rollout records.

An exported adapter can depend on a particular base model. Record that base,
tokenizer, template, method, and data rather than presenting an adapter as a
standalone complete model. Preserve full adaptation state separately for resume.

## What the checks cover

The local tests exercise a verified external parent, masked context,
empty-target and truncation rejections, exact resume and independent portable
readback. Learning an authored response can improve its held-out loss while
raising the parent task's loss. Track both when assessing retention.
[Test guide](../../tests/README.md)

The DPO checks reconstruct log probabilities from causal prefixes and compare
a numerical derivative to the analytic update. A reversed pair changes the
sign of the observed margin change. The same frozen reference and source
records are required on resume. Changing the artifact's declared lineage
changes its digest even if the weights and all scores are identical.
