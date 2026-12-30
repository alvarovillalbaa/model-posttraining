# Offline reward-weighted regression

Last updated: 2026-12-26

```python
from model_posttraining.reward import Rollout, run_reward

episode = Rollout("episode-1", (7,), (12,), 1.0, trace_digest)
result = run_reward(base, base_sha256=pin, tokenizer=tokenizer,
                    vocabulary_artifact=vocab, training=training, heldout=heldout,
                    environment_sha256=env_pin, evaluator_sha256=score_pin,
                    temperature=1.0, policy=policy, config=config, backend=backend)
```

Use the [SFT backend and assistant-content packing rules](sft-v1.md)
with an independently selected portable parent. Supply 1–32 scored episodes
per split. The caller binds the exact environment and evaluator revisions,
trace identities, prompt tokens, completions and rewards. Episode IDs and
trace digests must be unique. Training prompts may repeat for different
actions. Keep held-out prompts disjoint. The caller verifies trace contents,
reward provenance and the relationship between token IDs and actions.

For temperature T in [0.05, 100], exponentiate each training reward in
[−1, 1] divided by T, then divide by the training mean of those weights.
Multiply each completion's mean negative log likelihood by its fixed weight.
The optimizer averages over episodes across accumulated microbatches.
For rewards 1 and −1 at T = 1, the first completion receives about 88% of
the combined weight regardless of response lengths. Held-out scoring uses
ordinary unweighted assistant-token loss.

Use `until_update` for a partial run. Resume with `checkpoint` and
`checkpoint_sha256` together. Changing the evaluator, environment, traces,
rewards, temperature or splits invalidates the checkpoint. The result holds
a portable model, independent optimizer checkpoint and before/after report.

The method fits supplied actions. It estimates neither the on-policy return
nor the safety of a deployed policy. No environment sampling or remote
evaluation takes place in the trainer.
