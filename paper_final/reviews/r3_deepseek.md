## 1. Cross-evaluation of prior R2 reviews and revision adequacy

The two R2 reviews were, on the whole, fair for this paper’s stated diagnostic scope. Most of their concrete criticisms were about internal consistency, missing protocol detail, overclaims, and auditability rather than demands for broad leaderboard performance.

**Peer A (MiniMax) criticisms.** Most were valid and are now substantially resolved in v4:

- The “three non-saturated models” wording was incorrect; v4 now says “three convention-sensitive backbones” and treats Gemma-4-E4B as saturated and Gemma-4-12B as target-error-limited. This is resolved (Abstract, §4.2).
- The promised clamp decomposition was missing; v4 Table 1 now shows Off, Hold, H+C, Spat, and Full, and §4.2 reports trigger counts (Hold edits 0/300; clamp edits 2 strings on 12B with 0 fixes). This is resolved.
- The rule chronology concern is not fully eliminated—the rule was developed around this generator’s convention—but §3.2 now states this explicitly and reframes the result as convention recovery rather than blind discovery. For this scope, that is an honest and adequate resolution.
- The error taxonomy is now mutually exclusive in Appendix Table 6 and sums exactly to 141/145/150/4/133. Table 1 still requires the reader to understand that “Spat fix” includes mixed arm/place-arm structural errors, but Table 6 makes this legible.
- The convention-consistent subset now has explicit denominators (n=250 Exam A, n=240 Exam B). Resolved.
- The stale “Invariant/holder” figure panel was removed/regenerated. Resolved.
- The nine-configuration table is renamed as a selected ablation and is no longer presented as the full search. Resolved.
- The verifier-gated search is now auditable via Table 7’s Search/Check trace. It remains true that the final result is achieved by the rule toggle, but the trace no longer hides that fact.
- Quantization reconciliation is now complete across standalone and NF4 stacks in the footnote to §4.2. Resolved.
- Counterfactual protocols are now specified in Appendix Table 8, and the 1.00 vs. 0.09 flip metrics are distinguished in §4.3/Table 10. Resolved.
- The 12×24 replication protocol, run seeds, held-out seeds, and sign-flip/bootstrap procedure are now specified in Appendix C.1. Resolved.
- The fixed-offset confound is explicitly acknowledged in §4.4. Resolved as an acknowledged limitation.
- The BC warm-start protocol is specified in Appendix C.2. Resolved, except for the parameter-count inconsistency noted below.
- Latency confidence intervals and Holm-adjusted p-values are now in Appendix Table 13. The main 0.80 s result correctly no longer survives Holm correction. Resolved.
- The matched-friction Twin/Oracle discrepancy is now given an explanation in Appendix D (MuJoCo contact warm-start memory). That is a plausible but not independently auditable explanation; it is partially resolved rather than fully closed.
- Peer A’s request for RTC/VLASH scheduling baselines, physical robot trials, or broad external benchmarks is out of scope for a bounded simulation/falsification-audit paper. v4 explicitly states that limitation.

**Peer B (Gemini) criticisms.** These largely overlap and are similarly handled:

- The unreconciled 75.0→81.25% verification baseline is now reconciled in Appendix C.1 via the custom job starting-run note. Resolved.
- The Twin vs. Oracle matched-friction issue and the counterintuitive 0.55× friction result are now addressed in Appendix D/§4.5. The friction explanation is physically reasonable and explicit.
- The `K ≥ 4` serving-to-amortization overclaim was replaced by measured mean 62.4 ticks per successful medium episode. Resolved.
- The missing `Flip sens.` definition and stale dagger/star table artifacts are largely resolved; Table 10 defines the flip metrics, and the stale dagger is gone.
- The demand for LIBERO/RoboTwin leaderboards, head-to-head comparisons against six contemporaneous systems, and 3D pose/scale benchmarks on real lab media is out of scope once the paper explicitly bounds itself as a simulation/symbolic mechanism diagnostic. v4’s positioning table and StressBench mismatch study are the right level of response.

Overall, the R2 criticisms that were fair for this scope have been addressed to a high degree. The remaining issues are narrower and mostly concern one overstrong causal sentence about the physical gap, one table inconsistency, and a few auditability details.

## 2. Independent technical assessment of v4

### Soundness

The new closed-loop symbolic-to-physics study is the strongest addition in v4. It directly tests whether symbolic rule gains survive physical execution and turns the paper from a purely symbolic post-processing audit into a symbolic-to-physics mechanism study. The reported Table 2 arithmetic is internally consistent: for Llama, \(b/c=88/2\) gives RD \((88-2)/300=28.67\) pp, and for Qwen3.5-9B, \(89/2\) gives \(87/300=29.00\) pp. The reported CIs match matched-pair risk-difference calculations. The GT ceiling is also arithmetically consistent: \(214\times 0.715 + 86\times 0.1628 \approx 167/300 = 55.67\%\). The reachability finding is valuable and will be useful to other dual-arm simulation benchmark authors.

However, there is one substantive overstatement. The Abstract and Conclusion say that 100% semantic agreement with GT still yields only 55.67% physical success “because 28.7% of Exam A ground-truth prompts assign arms that cannot physically reach the target.” That is incomplete as a causal explanation. The paper itself reports GT physical SR of 71.50% on the 214 IK-feasible prompts and 16.28% on the 86 unreachable prompts. The unreachable prompts account for approximately \(0.2867\times(71.50-16.28)\approx 15.8\) pp of the 44.3 pp gap from 100%, not the full gap. The remaining roughly 28.5 pp is GT-executor failure even on IK-feasible prompts (presumably grasp/lift/container/floor-pad/executor effects). So the 28.7% reachability flaw is an important cap—it caps GT physical success at about 71.5%, not at 55.67%—but it is not the sole reason for the observed 55.67%. The Abstract and Conclusion should be qualified, or the feasible-prompt GT failures should be decomposed.

A second concrete inconsistency is Appendix Table 18 versus §4.4/Appendix C.2. The text says the BC warm-start experiment used a “same 533-weight MLP” (27→16→5, 533 weights), but Table 18 labels the BC-warm-start policy structure as “MLP (1061 params).” Those cannot both be correct. This should be fixed; as written it undermines confidence in the BC control’s exact protocol.

A third minor numerical inconsistency appears in Contribution 1: physical gains are said to be “up to +28.67 points,” but Table 2 reports +29.00 pp for Qwen3.5-9B (26.33→55.33). The maximum is +29.00, not +28.67.

There is also an unresolved experimental-design ambiguity around the minimal-pair counterfactual evaluation. §3.4 says counterfactual supervision uses “100 matched direction pairs and 100 position pairs,” while Appendix Table 8 says MP_MinPair trains on 260 pairs × 4 = 1,040 rows. Table 10 then evaluates on 100 matched direction pairs and 100 position pairs. The manuscript should state explicitly whether the Table 10 evaluation pairs are disjoint from the pairs used to train MP_MinPair. If they overlap, the 100%/100% direction balance and the 0.09 position-flip sensitivity are not held-out generalization results. This is important because the minimal-pair result is one of the paper’s main counterfactual findings.

The latency and policy-evolution sections are now statistically much more honest. The Holm correction correctly downgrades the main 0.80 s foresight result and most StressBench cells; the +4.16 pp policy effect is correctly described as one extra success per 24 episodes and as confounded with the offset. The shared-task-seed issue is acknowledged. The Twin/Oracle matched-1.0× explanation in Appendix D is plausible but should ideally be verified by resetting contact state; at minimum, the small non-significant gaps should be reported with that caveat.

### Presentation

Presentation is substantially improved. Figure 1 now clearly separates the executed symbolic-to-physics chain from the separate component studies and the hardware dry-run boundary. Table 1 is much more informative than earlier versions, Table 7 makes the harness search auditable, Table 13 makes multiplicity handling explicit, and Table 19/Figure 7 are aligned to the same nine rows.

Remaining presentation issues:

- The Abstract’s “because 28.7%…” sentence needs the qualification described above.
- Table 18’s 1061 vs. 533 parameter mismatch is a factual error.
- Contribution 1’s “up to +28.67” should be corrected to +29.00.
- The claim in §4.5 that Twin-vs-stale “Holm \(p\ge 0.422\)” is not directly shown in a table; Table 14 reports nominal \(p_1\), while Appendix Table 13 only displays Holm correction for Oracle-vs-Twin. Either add a Holm-adjusted Twin-vs-stale column or rephrase.
- Figure 7’s caption says the trades are “on the 32 GB desktop GPU,” but the figure/table include server-149 and Nano rows. The caption should match the actual rows.
- §4.2’s “reaching 100%/95.2% with rules” is slightly ambiguous as to which backbone and exam; clarify.
- Table 20’s column grouping is hard to read in the provided text (ArUco hit vs. object proposals vs. basket detection); ensure the final PDF columns are visually unambiguous.

### Contribution

Contribution is real and appropriate for CoRL’s diagnostic/mechanistic side. The paper is not a SOTA manipulation system and correctly does not claim to be. Its contributions are the decomposed symbolic interface, the closed-loop symbolic-to-physics execution study, the GT reachability audit, the falsification controls (fixed offset, BC warm start), the leakage-isolated policy selection protocol, and the latency chunking/serving bridge. The new physical execution study materially increases relevance beyond a purely symbolic audit. The 28.7% GT-unreachable-artifact finding is particularly useful and should be highlighted as a benchmark-design lesson.

The main contribution caveat is that the paper remains a collection of bounded diagnostic studies with separate suites, not an end-to-end R2S2R system. That is fine given the explicit limitations, but the Abstract and Conclusion should keep the causal claims as precise as the evidence.

## 3. Remaining actionable improvements

1. **Correct the physical-gap causal claim and quantify the two components.** In the Abstract and Conclusion, replace “because 28.7% of Exam A GT prompts are unreachable” with a precise statement such as: “GT physical success is 55.67% overall: 71.50% on the 214 IK-feasible prompts and 16.28% on the 86 prompts with at least one arm-target reachability failure.” If available, add one sentence on the dominant causes of the 28.5% GT-executor failure on feasible prompts. This is the most important soundness fix.

2. **Fix the BC warm-start parameter-count contradiction and the +28.67 contribution typo.** Make Table 18, §4.4, and Appendix C.2 agree on whether the BC-warmed MLP is 533 or 1061 parameters. Change Contribution 1’s “up to +28.67” to +29.00, matching Qwen3.5-9B in Table 2.

3. **Clarify minimal-pair train/eval disjointness.** State explicitly whether the 100 direction and 100 position pairs in Table 10 are held out from the 260 training pairs in Table 8. If they are not disjoint, either rerun on held-out pairs or relabel the result as a fitting/memorization diagnostic.

4. **Make the latency multiplicity table self-contained.** Add Holm-adjusted Twin-vs-stale values alongside the Oracle-vs-Twin values, and clarify which family each correction uses. Correct Figure 7’s caption to include the server-149/Nano rows. For the 1.0× Twin/Oracle discrepancy, report whether resetting contact warm-start removes the gaps; if not, keep the Appendix D caveat but show it is non-significant.

5. **Clarify the reachability audit protocol briefly in the main text or appendix.** Give the IK grid resolution, arm reach threshold, arm base assumptions, and whether 86/300 counts prompts with at least one unreachable placement target versus per-target units (it already says 93/350 units; make the prompt-level vs. unit-level distinction explicit). This will let readers reproduce the audit and understand the difference between 28.67% and 26.6%.

## 4. Scores for v4

Soundness: 3/4
Presentation: 3/4
Contribution: 3/4
Overall: 5/6
Confidence: 4/5