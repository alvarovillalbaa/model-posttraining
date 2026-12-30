# Discovery B · Learning with fewer labels after prior adaptations

[Training contract](README.md) · [Codex goal B](https://github.com/alvarovillalbaa/research-controller/blob/main/docs/specs/discovery-goals.md) · [Baseline checkpoints](https://github.com/alvarovillalbaa/model-pretraining/blob/main/docs/specs/from-scratch.md) · [Program and evidence](https://github.com/alvarovillalbaa/ai-lab/blob/main/docs/research/training-factory/README.md)

**Status · research proposal.** Search for a new update or data-selection rule that improves independently scored reward and reference likelihood on unseen families while requiring fewer examples. Measure inherited damage, damage caused by the new method, and susceptibility to later updates separately. No finite evaluation demonstrates immunity to every possible algorithm. An unrestricted later optimizer could simply overwrite all weights.

## Define the claim before proposing an algorithm

| Goal | Observable measure | Anti-shortcut check |
|---|---|---|
| Maximize useful reward | Mean task success in [0,1] under a frozen external verifier or blinded adjudication | Report training reward alongside independent reward. Missing, invalid and unjustified abstentions fail |
| Minimize loss | Per-target-token negative log-likelihood (NLL) of the same accepted answers on unseen examples, same tokenizer, template and mask | Never compare raw DPO, SFT and policy-gradient loss magnitudes. Also record chosen and rejected log probabilities separately |
| Transfer | Mean and worst-group success on unseen sources, templates, languages and compositions | Group related tasks before generation and report actual independent groups. Prevent exposure in retrieval, feedback, generation or tuning |
| Need fewer examples | Unique new adjudicated labels needed to reach the frozen reference score. Count ties, discarded labels, old labels reused, rollouts, teacher tokens and reviewer minutes in separate columns | Include selection, replay, probes, calibration and retries. Reusing an example does not make its compute free |
| Limit risk | Maximum degradation across protected capabilities and previous training histories, plus critical incidents | Never trade off a critical failure for higher average reward. Compare against both a trusted checkpoint and the latest parent |

First fix a permitted 300M dense checkpoint with independently checked capabilities. Use the same initialization and adapter capacity across compatible trials. Confirm on 1B before claiming transfer across scales. If a necessary capability is at chance, record lack of power and improve the baseline. Do not mix in a novel architecture during method discovery.

## Prior art to beat

| Evidence | What it rules out as a novelty claim |
|---|---|
| [MOPO](https://proceedings.mlr.press/v306/agnihotri26a.html) and [multiple references in preference optimization](https://arxiv.org/abs/2512.10040) | Optimizing one preference subject to constraints, or using several references, alone |
| [SDFT](https://proceedings.mlr.press/v306/shenfeld26a.html) and [on-policy replay](https://arxiv.org/abs/2605.29495) | Preserving capabilities through self-distillation or regenerated rehearsal examples alone |
| [Robust DPO](https://arxiv.org/abs/2403.00409) and [likelihood displacement](https://arxiv.org/abs/2410.08847) | Correcting random preference flips or monitoring relative margins alone. A better margin can still reduce chosen likelihood |
| [Active learning for DPO](https://arxiv.org/abs/2503.01076) and [expected error reduction](https://groups.csail.mit.edu/rrg/papers/icml01.pdf) | Selecting informative pairs, counterfactual labels or expected error reduction alone |
| [Reward model ensembles](https://arxiv.org/abs/2312.09244) and [cross-task effects of narrow rewards](https://arxiv.org/abs/2605.31328) | Assuming agreement is reliable ground truth or local improvement protects unrelated behavior |

Repeat the literature and implementation search for each proposed mathematical difference. Include group-robust optimization, constrained continual learning, gradient projection, trust regions, learning to reweight and data valuation. Write the closest published update in matching notation. Give a small case on which its action differs, and test whether a parameter change makes them equivalent. Preserve reproductions even when the novelty claim fails.

## First two hypotheses to falsify

### B1 · Can a per-family constraint recover prior losses without undoing new skills?

Let A be a trusted earlier anchor, P the immediate parent and θ the candidate initialized from P. Keep disjoint **training-only** probe groups for established capabilities. Restrict anchors to checkpoints satisfying the group's independent validity rule. Estimate group NLL on identical targets. Freeze each ceiling as the smaller eligible anchor loss plus a predeclared tolerance. Require a minimum group size or mark the constraint unsupported. This finite set of ceilings can be infeasible, particularly for conflicting labels.

One experimental update, with a conventional DPO objective anchored at P and extra penalties, follows. All group statistics below are training signals. The held-out judge is unavailable to the optimizer.

```python
for group in protected_groups:
    excess[group] = mean_nll(theta, train_probes[group]) - ceiling[group]
    # Update multipliers from detached statistics at fixed intervals.
    dual[group] = clip(dual[group] + eta * moving_mean(detach(excess[group])), 0, cap)
objective = dpo_loss(theta, parent=P, pairs=batch)
objective += sum(dual[g] * relu(excess[g]) for g in protected_groups)
theta = optimizer_step(theta, objective)
```

Use differentiable recomputation for the current penalty, declare probe sampling weights and checkpoint the dual state. Log dual saturation and infeasible groups. Stop and retain P if constraints stay violated for the registered patience window. A lower NLL does not guarantee protected behavior. Test generated outputs separately.

Compare A-only, P-only, static mixture, fixed penalty, unconstrained DPO, MOPO, multi-reference preference optimization, reset to A plus retraining, and replay at equal budget. Remove one ingredient per comparison. If a single reference or equivalent regularizer explains the effect, discard the novelty claim. A training backend must expose the required gradients and checkpoint state. Use an explicit local trainer when a managed adapter cannot express the experiment.

### B2 · Can label selection account for both improvement and inherited harm?

Before requesting a label, simulate both possible preferences for a candidate pair using reversible one-step updates on a **copy** of a fixed-rank adapter. Estimate the probability of either choice from training annotations only. Measure each update on rotating, disjoint training probes. Rank by expected reduction of lagging-group NLL minus the worst protected-group excess, per estimated review minute. Use both signed gains and harms. Reserve 10% of selections for uniform exploration, count the pilot labels used to estimate preferences and charge both simulations. Discard virtual states and restore optimizer, RNG and sampler state.

Compare random sampling, uncertainty, diversity, D-optimal selection and expected error reduction without the risk term. Verify that gains persist on unseen families and after including acquisition compute. Log the full pool and requested labels. If this is just a reparameterization of an existing acquisition function, record it as such. Test B1 and B2 independently before comparing their combination against the best single variant.

## Experimental matrix

1. **Freeze data.** Use public permitted or original synthetic task families covering extraction, tool selection, abstention and numerical verification. [model-distillation](https://github.com/alvarovillalbaa/model-distillation) owns signal lineage. [verification-runtime](https://github.com/alvarovillalbaa/verification-runtime) and [open-evals](https://github.com/alvarovillalbaa/open-evals) supply separate verification and evaluation contracts. No copies of the final questions or answers reach the trainer.
2. **Create parent histories.** Save A and a clean SFT parent. Independently generate parents after DPO with 0%, 10% and 20% controlled random preference flips, and after verifiable RL with a benign verbosity bonus. Include a narrow-domain SFT parent. Hold back an unseen history such as switched task order or a different optimizer for confirmation. Verify each stressor measurably changes a capability before claiming recovery.
3. **Run controls.** Preserve no-update, SFT, SFT with replay, DPO, noise-aware DPO, SDFT and GRPO on tasks having valid verifiers. Reproduce the closest eligible methods above. Record unsupported controls and withhold affected claims. Match signal availability and tuning opportunities. Compare class-specific samples within a common annotation contract. Cross-method comparisons also require matched human minutes, model calls and compute.
4. **Estimate learning curves.** Start with 64, 128, 256, 512 and 1,024 newly labeled units from a fixed pool. For preference learning one unit is one annotated comparison. Active acquisition can change which examples appear, never the available pool. Add prespecified 75% budget points for confirmation. Use DEV only to choose the reference, target and sample counts. Separate all acquisition, calibration, development, confirmation and replication populations.
5. **Test inheritance and recurrence.** Compare A→P, P→candidate and A→candidate on each capability. On independent branches apply the same next SFT, DPO or RL update to candidate and P with identical budget. Report the difference between their subsequent changes. Where A scores higher than P, recovery fraction is `(candidate − P)/(A − P)` on success rates. Leave undefined for a negligible or negative gap. Report clean gains separately. Restore the last accepted parent on any breach.
6. **Replicate.** Run development finalists with at least three paired seeds, increase replication if needed, then select one method and comparator before sealed evaluation. Use fresh families for independent replication and a second model size. Publish failures and conflicts. The reporting unit is a family, with repeated outputs nested under it.

## Proposed confirmation thresholds

These are provisional engineering targets. Estimate sample size and power from development before locking. Require a single candidate recipe to satisfy all tests. Compute simultaneous one-sided 95% bounds across primary claims and protected families using preregistered paired family and seed resampling, with a sequential error budget for repeated discovery attempts.

- **Matched budget.** Versus the strongest compatible preregistered reference, lower bound on unseen-family success gain ≥2 percentage points and upper bound on NLL ratio ≤0.98 for positive baseline NLL.
- **Label efficiency.** With at most 75% of the reference's newly adjudicated labels, match reference success within 1 point by the lower confidence bound. Require no higher total acquisition and training cost. Freeze both label counts before opening confirmation. Report labels saved even if the full discovery claim fails.
- **Robustness.** No new critical failure. On protected groups require lower bound of at least −1 point relative to both eligible anchors, including after a matched follow-on update against the matched follow-on controls. On a confirmed damaged parent, require measurable recovery over P. A missing stress effect is inconclusive.
- **Novelty.** Identify an update or selection rule that survives equivalence checks, closest-prior reproduction, mechanism ablations and independent rerun. Document remaining uncertainty. A tuned combination, empirical improvement and new algorithm are different claims.

Reject an invalid run, retain a measured negative result, or mark an underpowered result inconclusive. Keep [goal B](https://github.com/alvarovillalbaa/research-controller/blob/main/docs/specs/discovery-goals.md) open until replication and novelty review succeed or a concrete resource limit blocks further work. No discovery, training, funding or release is implied by this plan.
