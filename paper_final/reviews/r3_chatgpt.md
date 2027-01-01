## 1. Cross-evaluation of prior R2 reviews and revision adequacy

**Overall judgment: v4 is a materially stronger submission, particularly because it now tests whether symbolic improvements translate into simulated manipulation success.** Both R2 reviewers identified legitimate weaknesses. Most have been addressed, although several new inconsistencies prevent me from considering the revision fully resolved.

### Criticisms adequately resolved

| R2 criticism | Assessment of v4 |
|---|---|
| Missing rule decomposition (A, B) | **Resolved.** Table 1 now directly establishes that Spatial-only reproduces Full accuracy across all five backbones. Trigger counts establish that holder and clamp contribute essentially nothing on this suite. |
| Overgeneralized convention claims (A, B) | **Substantially resolved.** Section 3.2 defines the coordinate frame, tie rule, generator dependence, and audited denominators. The paper appropriately interprets the result as convention recovery. |
| Misleading backbone grouping and undefined subset (B) | **Resolved.** “Convention-sensitive” is defensible, and Section 4.2 identifies the non-handoff subset and its denominators. |
| ArUco and modeling-table inconsistencies (A) | **Resolved.** Table 20 distinguishes calibration, object proposals, basket detection, and loadability. The run counts sum to 34. |
| Harness search and quantization discrepancies (B) | **Largely resolved.** Tables 7 and 9 and the Section 4.2 footnote reconcile the evaluation stacks, identify the accepted configuration, and distinguish selected ablations from exhaustive evaluation. |
| Replication protocol and task uncertainty (B) | **Resolved in scope.** Appendix C supplies run seeds, held-out seeds, bootstrap procedure, and selection protocol. Section 4.4 acknowledges shared task seeds, the small effect in episode units, and offset confounding. |
| Latency information access and multiplicity (A, B) | **Substantially resolved.** Section 3.6 defines chunk-return delay and explicitly grants both chunking methods current-state access. Table 13 reports paired intervals and Holm corrections. |
| Unsupported plan-to-tick assumption (A) | **Improved.** Section 4.6 replaces the arbitrary four-tick assumption with an observed episode duration. The resulting calculation remains an illustrative cross-component estimate. |
| Scope and presentation (A, B) | **Substantially resolved.** Figure 1 distinguishes the executed symbolic-to-physics experiment from the other component studies and hardware boundary. |

### Criticisms only partially resolved

- **Peer A’s taxonomy and BC-control concerns remain relevant.** The error categories now sum correctly, but the relationship between the categories and spatial repairs still requires explanation. The BC protocol is much better documented, yet Table 18 contradicts the stated network architecture.
- **Peer B’s counterfactual-metric concern remains substantive.** The revision distinguishes direction and position sensitivity conceptually, but the newly supplied direction-flip definition is mathematically incompatible with several Table 10 entries.
- **Peer B’s matched-friction Twin/Oracle concern is explained but incompletely controlled.** Retained solver warm-start state is a plausible explanation. A synchronized-state control would establish how much of the observed difference arises from that implementation detail.
- **The low-level and execution protocols remain unevenly specified.** Table 12 substantially improves the former. The new IK experiment and reachability audit now need comparable methodological detail.

### Demands that would exceed the stated scope

I would not require physical robot trials, an integrated media-to-hardware deployment, leaderboard results across LIBERO/RoboTwin, or comprehensive comparisons against RTC/VLASH as conditions for accepting this diagnostic paper. Those experiments would become necessary for stronger deployment, generalization, or comparative-superiority claims.

The appropriate standard here is whether the controlled experiments support the claimed mechanisms, expose meaningful failure modes, and provide sufficiently reproducible evidence.

## 2. Independent technical assessment of v4

### Soundness

#### 2.1 Symbolic-to-physics execution is the strongest addition

Table 2 substantially improves the scientific case. Executing matched frozen predictions under a common simulator, controller, and offline scoring procedure directly tests the practical relevance of symbolic post-processing.

I independently reconstructed the physical outcomes from the reported percentages and discordant-pair counts.

| Backbone | Semantic fixes | Physical successes Off → Full | Physical wins/losses | Exact physical gain |
|---|---:|---:|---:|---:|
| Llama-3.1-8B | 141 | 81 → 167 | 88/2 | +28.67 pp |
| Qwen3.5-4B | 127 | 105 → 166 | 69/8 | +20.33 pp |
| Qwen3.5-9B | 144 | 79 → 166 | 89/2 | +29.00 pp |
| Gemma-4-E4B | 0 | 165 → 165 | 0/0 | 0.00 pp |
| Gemma-4-12B | 2 | 160 → 161 | 1/0 | +0.33 pp |

The three principal exact McNemar probabilities reproduce correctly at approximately \(6.62\times10^{-24}\), \(3.14\times10^{-13}\), and \(3.38\times10^{-24}\). The corresponding risk-difference intervals are also consistent with the reported paired-variance calculation. These improvements remain compelling under correction across the five backbone comparisons.

An especially informative finding deserves greater emphasis. **Spatial repair breaks zero semantically correct answers, yet the full intervention loses 2, 8, and 2 previously successful physical episodes on the three responsive backbones.** This demonstrates that semantic improvement and physical improvement can diverge even within a favorable aggregate result.

The perfect-state assumption, simplified containers, and table-mediated handoffs appropriately delimit the experiment. The closed feedback loop operates at the IK-controller level. The experiment establishes the downstream consequences of frozen symbolic plans without establishing adaptive language-model replanning.

#### 2.2 The reachability finding is valuable, but its interpretation is too strong

The reported reachability partition is internally consistent.

| GT prompt subset | Successes | Failures | Physical SR |
|---|---:|---:|---:|
| IK-feasible | 153/214 | 61 | 71.50% |
| Flagged unreachable | 14/86 | 72 | 16.28% |
| Overall | 167/300 | 133 | 55.67% |

This is a meaningful benchmark-design finding. Generator-consistent arm labels can reward decisions poorly suited to the execution environment.

However, three qualifications are necessary.

1. **The reachability audit does not fully explain the semantic–physical gap.** Sixty-one of the 133 GT execution failures occur on nominally feasible prompts. Conversely, 14 flagged prompts succeed. The abstract's causal wording substantially compresses this distinction.
2. **The paper does not establish geometric impossibility sufficiently.** Section 4.2 gives an example and aggregate grid results but omits grid resolution, required end-effector poses, solver thresholds, joint-limit treatment, and the relationship between point reachability and the admissible placement region. The physical scorer accepts a 5 cm neighborhood or container footprint, which can permit success despite an unreachable nominal target.
3. **“GT-plan executor ceiling” is misleading.** The reported 55.67% is the observed performance of the specified GT plans under one executor. Alternative arm assignments or additional relays could potentially outperform those plans. A genuine upper bound has not been established.

These qualifications leave the central empirical finding intact. They affect the strength and precision of its interpretation.

#### 2.3 Symbolic decomposition and harness search

Tables 1, 5, and 6 agree on the principal Exam A accuracy changes. The five error totals of 141, 145, 150, 4, and 133 are correct.

The revised taxonomy nevertheless leaves an attribution gap. Llama has 127 Arm errors and 14 Other errors, yet Spatial-only fixes all 141. Qwen9B similarly has 132 Arm errors and 144 fixes. Gemma-4-12B has one Arm error and two fixes. Because Other includes place-arm, handoff, and grasp-flag mismatches, the reader needs to know which of these discrepancies can disappear through implicit arm inheritance alone.

The 70-point harness ledger is arithmetically correct. The reported NF4 improvements and associated McNemar probabilities also reproduce. Table 7 now convincingly shows what the search actually selected.

Its scientific implication is narrower than the broader harness framing suggests. The entire demonstrated gain is available through the rule-only configuration. The experiment establishes that the bounded search identifies this configuration, while providing little evidence of additional value from search over a fixed rule toggle.

There is also a remaining inconsistency between **Table 7 and Appendix E**. Table 7 identifies `rel_fb` and `handoff_rl` as the additional categories beyond the six core categories. Appendix E instead identifies the last two listed categories, `handoff_lr` and `handoff_rl`, as new skills. Exam A demonstrably contains handoffs. The category definitions should be reconciled.

#### 2.4 Counterfactual diagnosis contains a concrete mathematical inconsistency

**Table 10 is the most serious remaining numerical problem.**

Its caption defines direction-flip sensitivity as the proportion of paired prompts for which predictions differ and both predictions are non-NH. Every qualifying pair must therefore consume one HR prediction and one HL prediction.

Consequently,

\[
N_{\mathrm{flip}}\leq\min(N_{\mathrm{HR}},N_{\mathrm{HL}}).
\]

Using the reported priors over 200 prompts gives the following check.

| Regime | Reported flip pairs | Maximum permitted by reported priors |
|---|---:|---:|
| SFT0 | 24 | 0 |
| CorrSFT | 19 | 14 |
| MP_MinPair | 100 | 100 |
| AnchorCPD | 28 | 14 |
| R3Mix_SFT | 85 | 56 |

Ordinary rounding cannot explain these differences. Four of five rows violate the stated metric definition. One possible explanation is that the implementation counted transitions involving NH, but the supplied evidence does not establish this.

The MP_MinPair result itself is internally plausible. Its 100%/100% directional accuracy, balanced prior, and direction sensitivity of 1.00 agree. The separate 9% position-flip sensitivity is also compatible with the reported 57%/52% marginal arm accuracies. This supports the central shortcut observation, subject to repairing the broader table.

Table 8 significantly improves training transparency. Section 3.4 should still distinguish the evaluation pairs explicitly from training-pair construction and confirm their disjointness.

The teacher-distillation comparison is appropriately modest. The Exam C rates correspond to 23 versus 22 successes out of 200. They provide descriptive evidence of similar performance, without establishing statistical equivalence.

#### 2.5 Policy evolution and initialization controls

The revised interpretation of the hierarchy experiment is substantially more credible. The replication provides little support for a hierarchy benefit, while the hard-task offset effect amounts to one additional success per 24 episodes on average. The manuscript now acknowledges the offset/map confound and conditional inference over fixed tasks.

Two concrete problems remain.

**BC architecture contradiction.** Section 4.4 and Appendix C.2 describe a 27→16→5 network with 533 parameters. Table 18 identifies the BC-warm-started network as having 1,061 parameters, corresponding to the 27→32→5 architecture. This discrepancy affects the assertion that the same small network was rescued through initialization alone. The actual checkpoint dimensions must be verified.

**Table 15 permutation probability.** Under the stated 12-by-24 design, the medium flat and two-level means imply 192 and 191 successes respectively out of 288. Their paired integer success-count differences sum to −1. Every sign-flipped sum must therefore remain an odd integer with absolute value at least one. Under the conventional inclusive, two-sided exact sign-flip test of the mean difference, \(p=1.000\), whereas the manuscript reports \(p=0.977\).

This could arise from numerical tie handling or an unstated testing convention. It does not change the substantive null interpretation, but it requires correction or explanation.

Additionally, the fixed-offset control supports the conclusion that the original prior effect did not require an LLM. The BC control supports representational viability under expert initialization. These are useful falsification results. The stronger assertion that initialization completely explains cold-start failure should remain qualified because BC supplies substantial expert supervision.

#### 2.6 Latency and serving

The main latency evidence is considerably improved. I verified the exact McNemar calculations and Holm adjustments in Table 13.

- The main 0.80 s result gives \(p=0.03088\) and \(p_{\mathrm{Holm}}=0.15442\).
- The low-friction 0.24 s Oracle comparison gives \(p_{\mathrm{Holm}}=0.05859\).
- The low-friction 0.48 s comparison gives \(p_{\mathrm{Holm}}=0.046875\).

The interpretation that chunking carries most of the demonstrated robustness is well supported within this benchmark. The evidence for an incremental foresight benefit is substantially weaker.

One remaining numerical overstatement occurs in Section 4.5. At 0.24 s, stale chunking achieves 66/128 successes against zero for reactive freeze. The exact two-sided McNemar probability is \(2^{-65}\approx2.71\times10^{-20}\). Thus the blanket claim \(p<10^{-20}\) against reactive control cannot cover every reported comparison.

The paired normal-approximation intervals also require care with sparse discordance. Table 2's E4B interval of [0.0, 0.0] reflects zero estimated sample variance and should not communicate certainty about the population effect. Table 13's final low-friction row similarly illustrates disagreement between an approximate interval excluding zero and an exact test yielding \(p=0.0768\).

The serving arithmetic is correct. The 8.8× comparison follows from 273.6/31.1, and the 62.4-tick amortization gives approximately 3.2–5.1 ms/tick. The latter remains an estimate combining separate experiments because Table 2's IK executor, the Skill-FSM timing measurement, and the continuous latency actor are different systems.

### Presentation

The manuscript is considerably clearer than the R2 reviews describe. Figure 1, the decomposition table, the new execution table, and the appendices provide a more coherent evidence trail.

Several additional concrete corrections are warranted.

| Location | Remaining issue |
|---|---|
| Introduction, contribution 1 | Maximum physical gain is **+29.00 pp** on Qwen9B, exceeding the stated +28.67 pp. |
| Abstract and Section 4.2 | Qwen4B and Qwen9B each finish one success below the GT executor, so “nearly matching” is more accurate. |
| Table 2 | Gemma-4-12B physical gain is **+0.33 pp** from unrounded counts, rather than +0.34 pp. |
| Conclusion | 28.7% refers to prompts. The corresponding placement-unit proportion is 93/350, or **26.6%**. |
| Section 4.4 and Table 15 | The exact hard-task gain of one episode in 24 rounds to **+4.17 pp**. |
| Figure 7 caption | The figure includes server-149 and Nano configurations despite describing desktop Muse-30B results exclusively. |

The larger presentation weakness is breadth. Six research questions compete for space, leaving the most consequential new experiment with less methodological documentation than several auxiliary studies. The paper would benefit from centering the symbolic-to-physics investigation more decisively.

I have evaluated the supplied manuscript text. Typesetting quality, supplementary scripts, raw trajectories, and claims about compilation warnings cannot be independently verified from that material.

### Contribution

The principal contribution is now a credible and practically relevant diagnostic study of how symbolic benchmark conventions interact with simulated execution.

Three findings have particular community value.

- Large apparent reasoning gains can arise from deterministic recovery of a generator convention.
- Such recovery can produce substantial downstream execution benefits while preserving physically questionable ground-truth assignments.
- Counterfactual and initialization controls can expose explanations that aggregate accuracy or policy success alone would conceal.

The second finding materially raises the contribution above the earlier symbolic-only evaluation. It creates a useful connection between benchmark construction, semantic evaluation, and executable manipulation.

The contribution remains bounded by a single generator family, one execution environment, perfect-state servoing, and several loosely connected auxiliary studies. The paper establishes useful diagnostic mechanisms and cautionary findings, with limited evidence for generality across manipulation environments.

**My recommendation is Weak Accept.** The central paired execution result has real merit and survives independent arithmetic scrutiny. The unresolved reachability interpretation, impossible Table 10 entries, and BC architecture contradiction prevent a solid Accept recommendation in the present version.

## 3. Remaining actionable improvements (up to 5)

1. **Strengthen the GT reachability audit and qualify the causal claim.** Document grid construction, IK constraints, end-effector poses, tolerances, and scoring-region geometry. Analyze the 14 successful flagged prompts and 61 failed feasible prompts. Replace “GT-plan executor ceiling” with “GT-plan execution reference.” If feasible, test alternative arm assignments or relay routing on the flagged subset.

2. **Regenerate Table 10 from paired predictions.** Publish the paired HR/HL/NH contingency counts, enforce consistency between priors and flip rates, and report position-flip sensitivity for every regime. Explicitly distinguish training minimal pairs from evaluation pairs.

3. **Connect the symbolic taxonomy to physical outcomes at the prompt level.** Add a compact transition table showing original error category, semantic repair, physical gain, physical loss, and reachability status. Explain how Spatial-only repairs the Other category and investigate the physical regressions despite zero semantic breakage.

4. **Audit the BC checkpoint and statistical calculations.** Resolve the 533-versus-1,061 parameter contradiction using the saved model shapes. Recompute sign-flip probabilities from integer episode counts, correct the reactive-comparison significance claim, and use paired intervals suitable for sparse discordance.

5. **Consolidate the narrative around the execution study.** Correct the remaining numerical and category-definition inconsistencies, explicitly distinguish observed execution from cross-component latency estimates, and move secondary platform material to supplementary space. Use the recovered space for reproducible IK and reachability methodology.

## 4. Scores for v4

Soundness: 3/4
Presentation: 3/4
Contribution: 3/4
Overall: 4/6
Confidence: 4/5