## 1. Cross-evaluation of prior R2 reviews and revision adequacy

The v4 revision addresses most of the substantive R2 criticisms, and the new Exam A symbolic-to-physics experiment is a material improvement. It changes the paper from a collection of symbolic diagnostics into a study that can directly test whether symbolic corrections affect simulated task completion.

### Criticisms that were fair and are now substantially resolved

- **Rule decomposition:** Peer A correctly identified the missing `Hold+Clamp` and `Spatial-only` evidence. Table 1 now reports Off, Hold, Hold+C, Spatial-only, and Full. The result is unusually clear: Spatial-only equals Full for all five backbones, while Hold and Hold+C do not improve accuracy.
- **Error taxonomy:** Appendix Table 6 now gives mutually exclusive counts that sum exactly to the total errors. The main mechanistic statement that no wrong-target errors are repaired is supported by the displayed counts.
- **Scope of the convention audit:** The earlier “100% of non-handoff labels” overgeneralization is gone. Section 3.2 now restricts the audit to Exam A and Exam B and explicitly describes the rule as generator-convention recovery rather than a universal physical law.
- **Harness-search reproducibility:** Section 3.3 gives the 70-point ledger, valid temperature/vote combinations, neighbor limit, admission thresholds, stopping conditions, and disjoint pools. Appendix Table 7 provides an acceptance trace. The macro-versus-overall distinction and the NF4-versus-standalone reconciliation are also much clearer.
- **Counterfactual regimes:** Appendix Table 8 now specifies initialization, row counts, replay ratios, objectives, learning rates, and steps. Table 10 and Section 4.3 define the direction-flip and object-position-flip analyses sufficiently to interpret the 1.00 versus 0.09 distinction.
- **BC leakage and cold-start concern:** Appendix C.2 now identifies the teacher, training seeds, held-out seeds, architecture, optimizer, batch size, clipping, and genome round-trip check. This largely resolves the leakage concern, subject to the architecture inconsistency noted below.
- **Policy baselines and hierarchy null:** The 68.75%, 66.7%, and 64.1% baselines are reconciled, and the separate service-verification 75.0→81.25% result is explained in Appendix C. The high-power replication appropriately reports that hierarchy alone does not beat flat ES and that the `three_level+offset` comparison is confounded.
- **Latency statistics:** Appendix Table 13 now reports paired counts, risk-difference CIs, exact p-values, and Holm adjustment for the declared latency families. The unsupported \(K\ge 4\) claim has been removed.
- **Symbolic-to-physics disconnect:** Peer B’s most important remaining criticism is addressed by Table 2. Exam A predictions are now executed through closed-loop MuJoCo primitives, with GT used only for offline scoring. Executing every symbolic exam is not necessary for the stated mechanism test.
- **Scope and presentation:** Figure 1 now clearly separates the executed symbolic-to-physics study, the distinct component studies, and the hardware boundary. The stale “invariant” wording and several old table-formatting problems have been removed.

### Criticisms that remain only partially resolved

- **Real2Sim run table:** The old “34 runs” problem is mostly fixed, but Appendix Table 20 still appears to have mismatched headers and values. As rendered, the columns are ordered `ArUco hit | Obj. props. | Basket det.`, while the row values are `3.00 or 3.75 | 100% | 67% or 25%`. The evident intended order is `Obj. props. | Basket det. | ArUco hit`, consistent with Section 4.7’s 4/6 photo and 1/4 video ArUco rates.
- **Serving-to-rollout bridge:** Replacing \(K\ge4\) with 62.4 measured ticks is an improvement, but Section 4.6 still combines a Muse symbolic-planning latency with a separate Skill-FSM episode duration. The manuscript calls 62.4 ticks “per primitive” in one place and “per episode” in another, conditions on successful episodes, and does not establish that Skill-FSM ticks use the same 80 ms period as the continuous actor. This remains an illustrative cross-component budget, not a measured end-to-end serving-to-control result.
- **Low-level policy protocol:** Initial-state ranges and success criteria are now given in Appendix Table 12, but the exact 27-D observation vector, normalization, and action semantics for the ES/BC MLP are still not specified in the manuscript. This is less central than the new physical executor, but remains a reproducibility gap.
- **Harness trace auditability:** Table 7 is much better, but its visited-neighbor accounting is not yet internally convincing; see Section 2 below.
- **BC architecture reporting:** The protocol is detailed, but Table 18 labels the BC-warm-started model as having 1,061 parameters, while Section 4.4 and Appendix C.2 specify a 27→16→5 MLP with 533 weights.

### Demands that would be out of scope

Requiring physical robot trials would not be reasonable for the explicitly bounded simulation/falsification scope. The perfect-state assumption, simplified geometry, and hardware dry-run boundary are clearly disclosed. Likewise, requiring LIBERO/RoboTwin leaderboard results, high-fidelity 3D reconstruction benchmarks, or reimplementations of RTC, TTRTC, VLASH, ACDC, Agentic Real2Sim, and related systems would exceed the paper’s claims. The authors no longer claim SOTA, end-to-end Real2Sim2Real, or superiority over RTC/VLASH.

However, some additional simulation-only work is squarely in scope because it directly tests the paper’s central claim: validating what “unreachable” means, reporting a physics-aware feasible-arm control, and auditing whether semantic target errors are physically consequential. Those are not external-benchmark or hardware demands.

## 2. Independent technical assessment of v4

### Soundness

#### Strong aspects

The revision has several notable strengths.

1. **The rule mechanism is now cleanly decomposed.** Table 1 supports the narrow claim that the spatial convention accounts for the full semantic gain. The fix/break counts are particularly useful: Spatial-only repairs 141, 127, 144, 0, and 2 items while breaking none. Appendix Table 6’s error totals also check exactly: 141, 145, 150, 4, and 133 errors for the five models.

2. **The paired physical analysis is statistically coherent.** Table 2’s McNemar counts produce the reported p-values, and the matched-pair RD CIs are consistent with the displayed counts. For example, Llama’s 88/2 discordant pairs give \(p\approx6.6\times10^{-24}\), while Qwen3.5-9B’s 89/2 give \(p\approx3.4\times10^{-24}\).

3. **The GT reachability arithmetic is internally consistent at the aggregate level.** The 214 feasible and 86 nominal-unreachable prompts sum to 300. The reported successes correspond to approximately \(153/214=71.50\%\) and \(14/86=16.28\%\), summing to \(167/300=55.67\%\).

4. **Several falsification controls are commendably deflationary.** The paper does not hide that two-level hierarchy fails to beat flat ES, that the hard-task gain is one additional success out of 24 and is confounded with a 2 mm offset, or that BC warm-start establishes viability rather than superiority. The counterfactual regimes also show that balancing direction words does not eliminate the position-to-arm shortcut.

5. **Selection leakage is treated seriously.** The Search, Check, training, selection, and held-out pools are distinct, and the policy analysis explains why pooled per-seed McNemar is secondary when task seeds are shared across repeats.

#### Central concern 1: “unreachable” is not yet established as physical task infeasibility

The strongest new claim is that 86/300 Exam A GT prompts contain an unreachable placement target. However, the same manuscript reports 16.28% physical success on those 86 prompts. Thus, at least 14 prompts containing a nominally unreachable target nevertheless satisfy the physical success criterion.

This can happen if:

- the reachability grid tests only the nominal target rather than the full 5 cm success region;
- a container’s inner footprint includes reachable release positions even when its nominal center is not reachable;
- the executor releases or drops the object from a reachable pose and the object settles into the success region; or
- the grid tests an end-effector pose that differs from the actual primitive’s feasible release pose.

Consequently, the grid establishes at most “nominal target outside the audited arm’s kinematic grid,” not necessarily “the task is physically impossible for that arm.” The distinction is crucial because the abstract says that 28.7% of prompts “assign arms that cannot physically reach the target,” while the conclusion treats this as capping semantic-versus-physical equivalence.

The 93/350 “units” also need a precise definition. Presumably these are placement operations, with some prompts containing two placements, but the manuscript does not say so. The reachability protocol should specify grid resolution, arm base poses, end-effector orientation, workspace margin, target resolution, container geometry, and whether the success-valid region or only its nominal center is tested.

Moreover, reachability does not by itself explain the full 55.67% result. Of the 133 GT execution failures:

- \(86-14=72\) occur in the nominal-unreachable group;
- \(214-153=61\) occur in the nominal-feasible group.

Thus, 61 failures occur even on prompts classified as IK-feasible. The abstract’s causal wording—“still yields only 55.67% physical success because 28.7% ... are unreachable”—compresses a more complicated decomposition. A failure taxonomy should distinguish nominal reachability failures from grasp, relay, collision, release, timeout, and other execution failures.

#### Central concern 2: 55.67% is not a demonstrated physical ceiling

Table 2, Figure 1, Section 4.2, and the Conclusion call 55.67% the “GT-plan executor ceiling” or “GT oracle ceiling.” Since the GT itself contains nominally infeasible arm assignments, it is not an upper bound over valid symbolic plans. A different arm assignment may be physically feasible while disagreeing with the generator’s semantic label.

The correct current interpretation is:

> 55.67% is the simulated execution performance of the benchmark’s GT DSL under this executor.

It is a semantic-GT reference, not a physical ceiling. A true ceiling would require an oracle over physically feasible arm assignments, or at least a deterministic reachability-aware arm correction. This is especially important because the paper already has the reachability grid needed to construct such a control without retraining any model.

#### Central concern 3: semantic “wrong-target” errors are not shown to be physically consequential

Section 3.2 scores semantic coordinates at 0.5 cm tolerance, while Section 4.2 scores `PLACE_AT` physical success at 5 cm tolerance and `PLACE_IN` over a container footprint. These are very different notions of target correctness.

This matters for the interpretation of Table 2. Gemma-4-12B has 99 semantic wrong-target errors, yet its physical success is 53.33%, close to the 55.67% GT-plan reference. Qwen3.5-4B retains 17 wrong-target errors after rules but reaches 55.33%, one prompt below that reference. These aggregate results suggest that many semantic target mismatches may be physically tolerated—for example, coordinate errors between 0.5 and 5 cm—or that the category mixes coordinate, area, and container-identity errors with very different physical consequences.

The supported claim is that the rules do not repair semantic target mismatches. The stronger wording that “physical gains scale with arm-choice errors, not target errors” needs direct evidence. A cross-tabulation of wrong-target errors by:

- `PLACE_AT` versus `PLACE_IN`;
- coordinate distance from GT;
- wrong container/area identity versus coordinate mismatch;
- semantic outcome; and
- physical outcome

would resolve this. A physical-tolerance sensitivity analysis at 0.5, 2, and 5 cm would also be inexpensive because it can be computed from saved final states.

#### Central concern 4: the new physical executor is under-specified

The symbolic-to-physics experiment is now the paper’s headline result, but its protocol appears only as a short paragraph in Section 4.2 rather than as a dedicated Method subsection. The manuscript does not specify enough to reproduce it, including:

- arm base poses and coordinate conversion from prompt coordinates;
- IK degrees of freedom, orientation target, solver, tolerance, and servo rate;
- primitive termination conditions and timeouts;
- gripper closure/release criteria;
- collision handling and whether collisions are disabled;
- exact relay handoff behavior and failure criteria;
- handling of wrong-object, missing-step, or malformed plans;
- target resolution for `ABS`, `OFFSET_FROM`, `AREA`, and containers;
- simulator reset policy, random seeds, and whether each prompt is run once;
- whether execution is deterministic and whether repeated rollouts were checked.

The perfect-state assumption is appropriately disclosed, but it does not substitute for these details. The executor’s design also determines the 55.67% reference and the 16.28% success rate in the nominal-unreachable group, so this is a central reproducibility issue rather than a minor appendix omission.

#### Other technical issues

- **Maximum physical gain:** Section 1 says “up to +28.67 points,” but Table 2 reports +29.00 points for Qwen3.5-9B. The maximum is therefore +29.00 pp.
- **“Matching” the GT reference:** Qwen3.5-4B and Qwen3.5-9B achieve 55.33%, one prompt below 55.67%. “At or within one prompt of the GT-plan execution reference” is more exact than “matching the ceiling.”
- **BC architecture:** Section 4.4 and Appendix C.2 specify a 533-weight 27→16→5 MLP, while Appendix Table 18 labels the BC-warm-started policy as an MLP with 1,061 parameters. The latter is the 27→32→5 architecture. One of these is wrong.
- **Harness neighbor trace:** At `[0,0,0,1]`, the valid one-component neighbors are four prompt variants, the rule toggle, and two positive temperatures; vote changes alone are invalid at \(\tau=0\), giving seven neighbors. If step 1 evaluates five including `[0,1,0,1]`, then after adopting the rule, at most two of the new state’s one-component neighbors should remain globally unvisited: the old rule-off point is already visited, and four other neighbors were evaluated in step 1. Table 7 nevertheless reports five neighbors at step 2 and another unvisited neighbor at step 3. The trace should list every candidate ID and explicitly mark evaluated, adopted, rejected, and previously visited points.
- **Latency amortization:** Section 4.6 says “successful medium Skill-FSM episodes average 62.4 control ticks,” then calls the result “per primitive.” It is success-conditioned, uses 21/32 seeds, and appears to divide one planning call by an entire successful episode. The 5.0 s conversion assumes an 80 ms tick, but the Skill-FSM tick period is not established in Section 3.5 or Appendix Table 12. This should be labeled an illustrative budget, not an integrated measurement.
- **Latency table completeness:** Appendix C says Table 13 lists “all” latency RD CIs and Holm p-values, but Twin-versus-Stale p-values remain only as nominal `p1` values in Table 14; the Holm-adjusted Twin-versus-Stale values are stated in Section 4.5 but not tabulated.
- **Training/inference precision:** Appendix Table 8 describes SFT0 as 4-bit QLoRA, while the footnote in Section 4.2 calls the standalone Llama results “full-precision.” This may mean NF4 training followed by merged fp16 inference, but the training and serving precisions should be stated separately.

### Presentation

The scope is now much clearer than in the prior version. Figure 1 is effective in distinguishing the executed Exam A chain from the separate media, counterfactual, policy, and latency studies. The Limitations section is candid about perfect-state servoing, simplified geometry, custom diagnostics, and the absence of robot motion.

The main weakness is narrative concentration. The paper’s strongest contribution is the semantic-to-physics audit, but the physical executor is introduced in the Experiments section while the paper devotes substantial main-text space to policy ES, serving engines, media modeling, and hardware interfaces. These components are individually documented, but their relation to the headline result is loose. A dedicated Method subsection for the executor and a shorter main-text treatment of the ancillary studies would make the contribution easier to evaluate.

Several concrete presentation errors remain:

- Appendix Table 20’s header/value ordering is inconsistent, as noted above.
- Appendix Table 18 contradicts the BC architecture stated twice in prose.
- Section 1’s maximum gain contradicts Table 2.
- Table 7’s trace is not auditable without the full candidate/visited set.
- “Ceiling,” “physically unreachable,” and “matching” are stronger terms than the evidence currently supports.
- “Physical success” should preferably be called “simulated physics success” in the abstract and Table 2 to avoid confusion with the explicitly unexecuted robot trials.

### Contribution

The strongest contribution is the demonstration that symbolic correctness and simulated physical completion can diverge for reasons hidden by aggregate semantic accuracy. In particular:

- deterministic convention recovery can produce large semantic and physical gains without adding skills;
- the rule factors isolate exactly which symbolic convention is responsible;
- GT labels themselves can contain nominal kinematic infeasibility; and
- counterfactual balancing, selection isolation, offset controls, and BC controls expose several apparent “self-improvement” effects as simpler mechanisms.

This is a useful diagnostic and benchmark-validity contribution. The paper is also unusually candid about null and confounded results, which strengthens its value as a falsification study.

The contribution is nevertheless limited by the generator-specific nature of the spatial rule and by the fact that the executor uses perfect simulator state and hand-designed IK primitives. That is acceptable for the stated scope, but it means the paper should emphasize benchmark and mechanism validity rather than deployable manipulation performance. The policy, media, and serving studies broaden the paper but also dilute it; they are useful controls, yet they do not form a single algorithmic contribution.

## 3. Remaining actionable improvements

1. **Add a dedicated symbolic-to-physics executor and reachability protocol.**  
   Add a Method subsection or compact appendix table specifying frames, arm bases, target resolution, IK pose/orientation and tolerances, servo period, primitive state machines, handoff, collision behavior, gripper/release rules, timeouts, malformed-plan handling, resets, seeds, and number of rollouts. Define the 93/350 placement units. For the reachability grid, state resolution and whether it tests the nominal target, reachable release poses, or the entire physical success region. Cross-tab the 86 nominal-unreachable prompts with the 14 successes.

2. **Add a physics-aware feasible-arm control and stop calling 55.67% a ceiling unless justified.**  
   Use the existing reachability grid to reassign GT or rule-corrected arms when the benchmark-assigned arm is infeasible, while respecting holder/handoff constraints. Execute the resulting plans and report physical success. If this is not done, replace “GT oracle ceiling” with “GT-plan execution reference” throughout the abstract, Figure 1, Table 2, Section 4.2, and Conclusion. Revise the causal claim to report that 72 of 133 GT failures occur in the nominal-unreachable group while 61 occur in the nominal-feasible group.

3. **Audit the physical consequence of semantic target errors.**  
   Add a table crossing wrong-target errors with `PLACE_AT`/`PLACE_IN`, target-error subtype, distance from GT, and physical success/failure. Report sensitivity to the 5 cm `PLACE_AT` tolerance and container-footprint criterion. Replace “physical gains scale with arm-choice errors, not target errors” with the more defensible “the tested rules improve physics when they repair arm assignments; they do not repair semantic target mismatches,” unless the stronger interpretation is directly demonstrated.

4. **Repair the concrete numerical and table inconsistencies.**  
   Change Section 1’s “up to +28.67” to +29.00 pp; change Table 18’s BC row to the 533-parameter MLP-16 if that is the actual architecture; reorder or relabel Table 20 so object count, basket detection, and ArUco rate align; and expand Table 7 to show every evaluated candidate and the global visited set. Also state that the Qwen results are one prompt below, rather than exactly matching, the 55.67% GT-plan reference.

5. **Make the latency bridge and remaining low-level protocol precise.**  
   State whether 62.4 ticks is per successful episode or per primitive, give the Skill-FSM control period, report duration over all episodes as well as successful episodes, and label the resulting calculation as an illustrative cross-component budget rather than measured end-to-end amortization. Add the exact 27-D observation features, normalization, and 5-D action semantics for the ES/BC MLP, and clarify NF4 training versus full-precision standalone inference.

## 4. Scores for v4

Soundness: 3/4
Presentation: 3/4
Contribution: 3/4
Overall: 4/6
Confidence: 4/5