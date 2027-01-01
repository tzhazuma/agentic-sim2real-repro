## 1. Cross-review of peer R1 reviews

### Reviewer D (DeepSeek)

1. **Headline claim versus Table 1.** The criticism was technically valid and is only partly resolved. The abstract now discloses the Gemma-4-12B result, and the three large-gain ranges correctly match Table 1: 53.0→100.0, 51.7→94.0, and 50.0→98.0. However, calling these the “three non-saturated models” remains misleading because Gemma-4-12B is plainly not saturated at 55.7%. The abstract should say “three convention-sensitive backbones” or simply name them. This is no longer a hidden negative result, but it remains a semantic inconsistency.

2. **“Physical invariant” framing and provenance of \(o_x\).** This was valid. Section 3.2 now explicitly calls the arm rule a dataset/embodiment convention, audits its prevalence, and states that \(o_x\) is read from the prompt scene-coordinate list rather than a plan label. That is a substantial improvement. Two issues remain:
   - “Input context” does not establish that the coordinate is non-privileged. The paper should say whether these coordinates are generator-provided symbolic scene coordinates, simulator state, or perception estimates.
   - The audit uses 250/250 Exam A and 240/240 Exam B labels. As written, the rule is therefore audited on the same evaluation labels used to report its gains. Runtime rule application does not read GT, but rule design is not shown to be independent of the test labels. This does not invalidate the convention-recovery result, but it weakens any interpretation of Exam A/B as held-out tests of a generally useful contract.

3. **Potential encoding of the exam label function and need for decomposition.** This was the strongest R1 criticism, and v2 appropriately confirms it rather than arguing around it. The convention audit and wrong-target analysis are valuable. The execution is incomplete, however. Table 1 shows “Off,” “Hold,” and “Full,” but not the promised holder+clamp condition or a clamp-only condition. Thus the statements in Section 4.2 that “\(R_{\mathrm{hold}}\) and \(R_{\mathrm{clamp}}\) add zero points” and that all gains come from \(R_{\mathrm{spat}}\) are not fully supported by the displayed ablation. The paper also needs trigger counts: zero gain from holder consistency means something different if there were no holder violations than if violations were present but uncorrected.

4. **Small harness search and “evolution” framing.** The criticism was valid. Section 3.3 now bounds the search to 24 points, calls it verifier-gated harness search on frozen weights, and avoids open-ended RSI claims. This is much more accurate. Nevertheless, Table 8 is labeled a “Full Harness component ablation” while showing only 9 of the 24 factorial points, and the paper gives neither the search trajectory nor Search/Check macro scores. Since the reported endpoint is essentially the rule-only configuration C02, the evidence supports a bounded configuration audit more than a meaningful harness-search contribution.

5. **Novelty and missing empirical comparisons.** This criticism was partly valid but too broad. A direct comparison to RTC/TTRTC/VLASH is reasonably relevant because the paper makes claims about latency-aware chunking. By contrast, implementing ACDC, Agentic Real2Sim, RoboExpand, RoboEvo2-style co-evolution, and full LIBERO/RoboTwin evaluations would turn a focused mechanism-diagnostic paper into a benchmark/system paper. Appendix Table 6 is adequate for positioning those scene-generation and benchmark directions, provided the paper does not claim superiority. The remaining weakness is that the latency contribution is not empirically distinguished from established asynchronous chunk scheduling; the stale-versus-foresight comparison isolates chunk content, not the scheduling contribution of RTC/VLASH.

6. **Lack of end-to-end and physical validation.** This was valid for v1, whose title and claims implied Real2Sim2Real. V2 has largely resolved it: the title is narrower, the abstract and limitations state that no physical motion occurred, and Figure 1 explicitly ends at a gated dry-run. Requiring physical robot trials now would be out of scope and would contradict the paper’s stated purpose. A simulation-only bridge from repaired symbolic plans to executed primitives could still strengthen the paper, but it is not necessary if the three experimental tracks are explicitly presented as separate diagnostics. The paper should state this separation more directly because Figure 1 and Table 6 still visually suggest an integrated loop.

7. **Policy sample size and MLP fairness.** The criticism was valid. The 12-repeat replication in Table 3 is a major improvement over the six-repeat pilot, and the BC warm-start control appropriately retracts the claim that MLP capacity is inherently inadequate. Remaining caveats are:
   - All 12 repeats use the same 24 held-out task seeds, so the inference primarily reflects optimization-run variability conditional on that test set, not broad task-distribution variability.
   - The hard effect is exactly one additional success out of 24 on average: 29.17% to 33.33%.
   - The BC dataset, teacher/source of demonstrations, training objective, and separation from the 16 evaluation seeds are not specified. A 100% initial score also creates a ceiling that makes post-ES comparison uninformative.

8. **Attribution of LLM-prior gains.** This criticism was fully valid and is one of v2’s strongest responses. The fixed \(0.048\to0.046\) m control shows that the old LLM-prior effect is reproduced without an LLM, and the audit that all 24 patches set this value is compelling. The remaining issue is causal specificity in the new Table 3: “three_level + fixed offset” is compared against flat ES, so the +4.16-point hard result combines hierarchy and offset. It does not isolate the offset from the three-level parameterization. The paper should not imply that Table 3 alone attributes that entire effect to the 2 mm shift. The old 37.5% result is also based on the same 16 held-out seeds across six runs and should be labeled as a pilot control rather than independent replication.

9. **Statistical and baseline reconciliation.** V2 substantially improves this area. The 68.75%, 66.7%, and 64.1% policy numbers are now distinguished, and Table 3 uses repeat-level inference with an explicit four-comparison Bonferroni adjustment. However:
   - The quantization footnote reconciles only Llama Exam A, not the corresponding Exam B and post-rule differences between Tables 1/7 and Table 8.
   - The latency analyses still use unadjusted \(p\)-values across multiple delay cells and do not define a primary endpoint or multiplicity family.
   - Risk-difference confidence intervals are absent for Tables 4–5.
   - The method for the paired bootstrap CIs reported in Section 4.4 is not stated in the manuscript.
   
10. **Missing method definitions and dense presentation.** This remains partly unresolved. The paper still does not define the eight semantic categories, exam label distributions, exact objectives and dataset sizes for CorrSFT/MP_MinPair/AnchorCPD/R3Mix_SFT, the 27-D observation and 5-D action semantics, medium/hard task differences, or the provenance/training of `formal_s0_r1.pt`. Figure 2 also retains the stale panel title “Invariant rule contract fixes holder/arm errors,” directly contradicting the new convention framing.

### Reviewer G (Gemini)

1. **Generality of the arm rule and Gemma-4-12B.** The concern was valid. V2 now gives the requested convention caveat, audits the generator labels, and explains that 99 of the 12B model’s 133 errors are wrong-target errors. This adequately explains the flat result. It does not make the rule general to opposite-side placement, obstacles, or different kinematics; the paper now appropriately disclaims that. The remaining concern is the continued “three non-saturated models” wording, not the rule scope itself.

2. **Twin dynamics mismatch.** This was highly relevant. StressBench is a useful addition, but the implementation remains ambiguous. At 1.0× friction, the nominal twin and oracle should be identical if friction is the only mismatch, yet Table 5 reports different success rates. The paper also does not clearly state whether foresight starts from the true current simulator state or the last delayed observation. These are substantive reproducibility and fairness questions, not merely missing prose.

3. **End-to-end integration.** Asking for physical execution is now out of scope. Asking for a fully reconstructed-scene closed loop is also broader than needed for the paper’s stated mechanism-diagnostic goal. A small symbolic-plan-to-primitive simulation experiment would be useful, but the more important immediate clarification is that the symbolic, ES-policy, and latency experiments are separate and that no repaired symbolic plan is executed by the latency benchmark.

4. **Numerical discrepancies and missing appendix references.** V2 resolves the standalone-versus-quantized Exam A discrepancy and disambiguates the policy baselines. It does not fully reconcile Llama Exam B: Table 1/Table 7 report 54.0→82.7, while Table 8 reports 51.67→84.67. The full-rule Exam A values also differ, 100.0 versus 99.67. Appendix references are now much improved, but Figure 7 introduces a new mismatch with Table 13: it includes a “Basalt KVint8 high” configuration at 289 tok/s that is absent from Table 13, while Table 13 includes server-specific rows omitted from the figure.

5. **MLP fairness.** The BC control addresses the central unfairness and appropriately retracts the architectural claim. It is still not reproducible because the BC data, objective, and train/evaluation separation are absent. The result establishes that initialization matters; it does not establish a fair Skill-FSM-versus-MLP comparison.

6. **Counterfactual training details.** This criticism remains unresolved. The manuscript gives no exact training-set sizes, balancing ratios, loss functions, or definitions for CorrSFT, MP_MinPair, AnchorCPD, and R3Mix_SFT. Moreover, Table 2 reports MP_MinPair “Flip sens.” as 1.00, whereas Section 4.3 says its “spatial flip sensitivity” is 0.09. These appear to be different metrics, but neither is defined. This is a concrete remaining inconsistency.

## 2. Independent assessment of revised v2

### What v2 genuinely improves

V2 is a substantial and unusually honest revision. Its strongest improvements are:

- The paper now distinguishes convention recovery from physical or semantic reasoning.
- The convention audit directly tests the suspected label-function encoding rather than obscuring it.
- The wrong-target decomposition explains the Gemma-4-12B negative result.
- The fixed-offset experiment falsifies the interpretation that the LLM prior itself produced the hard-task gain.
- The BC warm-start experiment falsifies the claim that small MLPs are inherently incapable.
- Table 3 replaces the underpowered six-repeat policy result with a 12-repeat paired replication and reports uncertainty.
- StressBench shows that foresight is not robust to an uncalibrated dynamics model.
- The title, abstract, limitations, and conclusion now consistently stop at simulation and gated dry-run.
- The appendix artifacts are now referenced, and the main text is more transparent about negative results.

These changes materially improve scientific integrity. The paper is strongest when it treats itself as a collection of falsification audits rather than as a general self-improving manipulation system.

### Remaining technical and numerical issues

#### A. Rule evaluation and decomposition

1. **The “non-saturated” label remains incorrect.** In the abstract and Section 4.2, Gemma-4-12B is excluded from the “three non-saturated models” despite being at 55.7%. The numerical ranges themselves match Table 1, but the grouping is not defensible.

2. **The promised clamp decomposition is absent.** Table 1 contains Off, Hold, and Full, while its caption says “Holder-only.” It does not show Hold+Clamp or Clamp-only. Therefore, Section 4.2’s claim that both holder and clamp add zero points is not established by the table. At minimum, add:
   \[
   \text{Off},\quad R_{\mathrm{hold}},\quad
   R_{\mathrm{clamp}}\circ R_{\mathrm{hold}},\quad
   R_{\mathrm{spat}},\quad R_{\mathrm{full}},
   \]
   together with the number of triggered edits for each component.

3. **Rule design is not clearly separated from evaluation labels.** Section 3.2 audits 250/250 Exam A and 240/240 Exam B non-handoff labels, which are the evaluation sets. Runtime application uses only predictions and input coordinates, but that does not establish that the convention was frozen before inspecting the evaluation labels. The paper should specify the chronology or derive the rule from a separate training/generator split. If that is impossible, Exam A/B should be described as confirmation of a known generator convention, not as held-out evidence of contract generality.

4. **The error taxonomy is not fully legible.** For Llama, Section 4.2 gives 127 pure-arm, 0 wrong-target, and 14 “other structural” errors, while Table 1 reports 141 arm errors fixed. For Gemma-4-12B, the text reports one pure-arm error but Table 1 reports two arm fixes. These can be reconciled if “fixed arm” includes mixed arm-dependent errors, but the paper does not say so. Define mutually exclusive error categories and separately define which rule component repaired each error.

5. **The convention-consistent subset is undefined.** Section 4.2 reports 43.6% and 44.4% SFT0 accuracy on a “convention-consistent GT subset,” but gives no denominator or inclusion rule. Since all audited non-handoff labels follow the convention, the intended subset is unclear.

6. **Figure 2 retains stale overclaiming.** Panel (a) says “Invariant rule contract fixes holder/arm errors,” even though holder rules add zero measured points and the spatial rule is explicitly not invariant.

#### B. Harness and symbolic experiments

1. **Table 8 is not the full 24-point ablation.** It shows 9 configurations from a 24-point factorial. Rename it as a selected ablation or show all configurations.

2. **The verifier-gated search is not auditable from the results.** Section 3.3 describes Search and Check pools, but no Search/Check scores, acceptance trace, or number of repeated Check evaluations are reported. The final result is already achieved by rule-only C02. This makes the search machinery difficult to distinguish from simply enabling the rule.

3. **The quantization reconciliation is incomplete.** The footnote explains Llama Exam A 53.0 versus 52.33, but not:
   - Exam B: 54.0 versus 51.67,
   - post-rule Exam A: 100.0 versus 99.67,
   - post-rule Exam B: 82.7 versus 84.67.
   
   All standalone and harness-stack numbers should be reconciled in one compact note or table.

4. **Section 4.3 mixes evaluation stacks.** The statement that frozen rules gain “+47.3/+33.0” on Exam A/B uses the quantized harness values, whereas the surrounding distillation paragraph uses standalone SFT0 values 53.0/54.0. Using the standalone Table 1 values gives +47.0/+28.7. The stack should be stated explicitly.

5. **Counterfactual protocols remain under-specified.** CorrSFT, AnchorCPD, R3Mix_SFT, and MP_MinPair are not defined sufficiently to reproduce. The paper needs their exact training sizes, pair construction, class balancing, losses, and model initialization. The “Flip sens.” 1.00 versus “spatial flip sensitivity” 0.09 discrepancy must be resolved by defining both metrics and their denominators.

#### C. Policy evolution and initialization controls

The Table 3 arithmetic is internally consistent:

- two-level medium: \(66.32-66.67=-0.35\) pp;
- two-level hard: \(28.13-29.17=-1.04\) pp;
- three-level+offset medium: \(64.24-66.67=-2.43\) pp;
- three-level+offset hard: \(33.33-29.17=+4.16\) pp.

The exact sign-flip resolution and four-comparison Bonferroni calculation are also coherent. Nevertheless:

1. **The replication protocol is not updated in Appendix C.1.** It still lists six run seeds \(400000+100r\) and 16 held-out seeds, whereas Table 3 uses 12 runs and 24 held-out seeds. The new run-seed IDs, held-out IDs, and CI procedure should be stated.

2. **The hard effect is small in task units.** The +4.16-point mean is one additional successful episode out of 24. The repeated-run result is useful, but it should not be presented as broad task generalization.

3. **Run and task uncertainty are not separated.** All runs share the same 24 held-out seeds. The sign-flip test can characterize paired optimization runs conditional on that benchmark, but it does not capture uncertainty over new task instances. This should be stated, or a hierarchical analysis over run and task seeds should be supplied.

4. **The fixed-offset result is still confounded with hierarchy in Table 3.** The high-power comparison is three-level+offset versus flat, not three-level+offset versus three-level without offset or flat+offset versus flat. The paper can validly conclude that the LLM is unnecessary for the old prior effect, but not that the entire Table 3 hard gain is caused by the offset.

5. **The BC control needs a protocol.** Table 12 does not state where the BC targets came from, how many trajectories were used, whether the evaluation seeds were excluded, or whether the cloned behavior came from the Skill-FSM. “Held-out” is not sufficient without this information.

#### D. Latency and twin-foresight experiments

The main latency numbers are consistent between the abstract, Section 4.5, and Table 4:

- reactive success at 0.24 s is at most 1.6%;
- stale and foresight chunking are 51.6% and 55.5%;
- the 0.80 s difference is \(20.3-12.5=7.8\) points;
- the StressBench values and reported \(p\)-values match Table 5.

Several substantive issues remain:

1. **Twin and oracle should coincide at 1.0× friction if friction is the only mismatch.** Table 5 nevertheless reports different values for Twin and Oracle in all matched-friction rows. Either the oracle differs in additional unreported ways, the twin has other nominal mismatches, or the table/definition is incorrect. This is the most important unresolved latency issue.

2. **The information available to foresight is unclear.** Section 3.6 says foresight rolls forward from the “current state,” while stale chunking uses the last received observation. If “current state” means privileged simulator state, the comparison is not deployable and should be labeled as oracle-state foresight. If it means the last delayed observation, the wording and state-propagation procedure need correction.

3. **Multiplicity is not handled.** The main 0.80 s result has nominal \(p=0.031\), but would not survive a simple five-delay Bonferroni correction. For the six Oracle-versus-Twin cells, \(0.012\times6=0.072\) and \(0.0078\times6=0.0468\), so only the 0.48 s slippery result survives that particular correction. The paper should define a primary endpoint or label these as exploratory nominal tests.

4. **No confidence intervals are reported for latency risk differences.** Exact McNemar \(p\)-values alone do not show effect-size uncertainty. Paired risk-difference CIs would be especially useful for the 7.8-point main result and the StressBench oracle comparisons.

5. **Oracle-versus-stale is not tested.** Table 5 tests Twin versus Stale and Oracle versus Twin, but the practical question is whether a calibrated model beats the deployable stale baseline. The oracle is also not deployable. The current result establishes sensitivity to calibration, but not a practical calibrated-foresight advantage.

6. **The actor and rollout protocol need more detail.** The paper names `formal_s0_r1.pt`, but does not specify its architecture, training data, or whether it is the same 1061-parameter MLP used elsewhere. The 27-D observation, 5-D action, medium/hard differences, success criterion, reactive continuation rule, force-gate behavior, and chunk synthesis procedure should be defined.

#### E. Serving and modeling artifacts

1. **Table 13 and Figure 7 do not represent the same configurations.** Figure 7 includes “Basalt KVint8 high” at 289 tok/s, which is absent from Table 13. Table 13 includes two server-149 rows that are absent from the figure. The figure caption says it visualizes Table 13, so this should be corrected.

2. **Several Section 4.6 claims are unsupported by the displayed table.** The 450 tok/s four-way concurrency result, 31.1 tok/s contended llama.cpp result, and Nano-low \(>240\) s warmup are not in Table 13. The claimed 8.8× speedup uses 273/31.1, while the llama.cpp rows shown in Table 13 are approximately 88–91 tok/s. Hardware/configuration provenance must be explicit.

3. **Table 14 does not explain “34 runs.”** It contains seven aggregate rows for ten inputs, while Section 4.7 says 34 runs. Report attempted, completed, failed, and aggregated run counts. The table header also appears misaligned, making the time, ArUco, object, basket, and pipeline columns difficult to parse.

#### F. Scope, coherence, and contribution

The paper now appropriately disclaims physical Real2Sim2Real, but its three main tracks remain only loosely connected:

- symbolic convention repair,
- low-level ES policy adaptation,
- continuous-actor latency injection,
- plus serving and scene-modeling studies.

No repaired symbolic plan is executed by the policy or latency benchmark. Figure 1 and Appendix Table 6 can still imply a single integrated loop, especially the Table 6 statement that this work reduces per-tick queries through “skill plans and physical action chunks.” The manuscript should explicitly state that these are separate controlled experiments. Moving RQ5/RQ6 details to the appendix would also free main-text space for the missing symbolic and rollout definitions.

The contribution is strongest as a set of mechanism falsifications and protocol lessons. It is weaker as a novel manipulation method: the largest symbolic gain comes from restoring a known generator convention, the harness search is effectively rule activation, and action chunking’s latency benefit is well established. The paper is most compelling when it embraces this diagnostic scope rather than presenting the components as a unified system.

### Assessment summary

- **Soundness:** Improved by the audits and controls, but still limited by rule-design/test-label entanglement, incomplete decomposition, undefined protocols, and the twin/oracle inconsistency.
- **Presentation:** Much more transparent, but overly dense and still affected by several table/figure inconsistencies and stale terminology.
- **Contribution:** Valuable negative and falsification results, but limited algorithmic novelty and weak integration across the three experimental tracks.

## 3. Concrete prioritized revisions

1. **Repair the rule ablation and its evaluation claim.** Add Off, Hold, Hold+Clamp, Spat-only, and Full columns to Table 1, with trigger counts and repaired-error counts. Define the error taxonomy, clarify mixed arm/structure errors, give the denominator for the convention-consistent subset, and state whether the convention was fixed before inspecting Exam A/B labels. Replace “three non-saturated models” with “three convention-sensitive backbones” and rename Figure 2(a).

2. **Make the twin/oracle experiment well-defined.** State exactly what state the foresight branch can access, whether the twin is the same MuJoCo model, and all parameters that differ between Twin and Oracle. Resolve why they differ at 1.0× friction. Add Oracle-versus-Stale tests and paired risk-difference CIs, and label all current latency \(p\)-values as nominal or apply a declared multiplicity correction.

3. **Add compact reproducibility tables.** For the symbolic study, define the eight semantic categories, Exam A/B/C construction and label counts, and each counterfactual regime’s data size, balancing, and objective; resolve the 1.00 versus 0.09 sensitivity ambiguity. For the policy study, define the 27-D observation, 5-D action, medium/hard variations, success criterion, actor architecture/checkpoint provenance, force gate, and BC warm-start data and evaluation split.

4. **Tighten the policy-evolution interpretation.** Update Appendix C.1 with the 12-run and 24-held-out-seed protocol, state the CI method, and clarify that the same 24 task seeds are shared across runs. Describe the +4.16-point hard effect as one additional success out of 24 on average. Do not attribute the full Table 3 effect to the 2 mm offset; either add an existing no-offset/flat+offset comparison or explicitly state that hierarchy and offset are confounded.

5. **Fix presentation and scope inconsistencies.** Reconcile all standalone versus quantized Llama results, including Exam B and post-rule values. Make Figure 7 and Table 13 use the same configurations and hardware labels, support or remove the 450 tok/s, 31.1 tok/s, and Nano-low claims, and explain the 34-run versus seven-row Table 14 discrepancy. Add one explicit sentence that the symbolic, ES, and latency experiments are separate, and consider moving serving/modeling details to the appendix to make room for the missing method definitions.

## 4. Scores for revised v2

Soundness: 2/4
Presentation: 2/4
Contribution: 2/4
Overall: 3/6
Confidence: 4/5