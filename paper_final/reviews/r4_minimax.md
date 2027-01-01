## 1. Cross-evaluation of peer R3 reviews and adequacy of fixes

### Overall revision assessment

The v5 revision addresses nearly all of the concrete mathematical, statistical, and protocol criticisms raised in the three v4 reviews. The most important repairs are visible in the manuscript rather than merely asserted: Table 10 now uses a mathematically valid symmetric reversal metric; Table 16 uses integer-count permutation inference; Table 2 and Table 6 reconcile semantic and physical outcomes; the reachability audit is substantially specified; and the new routing experiment demonstrates that the GT arm labels are not a physical upper bound. These are substantive improvements.

The remaining concerns are mostly propagation, definition, and auditability issues. There is no evident fatal flaw in the main conclusions, but several labels and claims still need correction before publication.

### DeepSeek V4.1 Flash

Most of this review’s recommendations were valid and are substantially resolved.

- **Physical-gap causal claim:** This was a valid criticism. Section 4.2 now reports the decomposition cleanly: GT-label execution is 167/300 overall, 153/214 = 71.50% on IK-feasible prompts, and 14/86 = 16.28% on flagged prompts. It also acknowledges that 14 flagged prompts still succeed under the scoring tolerance and that 61 feasible prompts fail. The new routing result, 167→202 successes, is stronger than merely qualifying the old ceiling language because it positively demonstrates suboptimal GT arm assignment. This criticism is therefore well resolved in substance.
- **BC parameter count and +28.67 typo:** The 533-versus-1,061 contradiction is fixed. The 27→16→5 network has exactly 533 parameters, while 27→32→5 has 1,061. The maximum physical gain is consistently +29.00 pp. However, the interpretation was not propagated everywhere: Contribution 2 still says the BC control traces failure “to initialization,” and Section 4.4 retains the heading “MLP failure = initialization,” despite the paragraph correctly concluding that BC demonstrates supervision dependence and MLP viability rather than initialization alone.
- **Minimal-pair disjointness:** Section 4.3 now states that the evaluation templates are disjoint from SFT core rows and MP training templates, and that MP construction filters exam instructions/users by assertion. This largely resolves the leakage concern. It would be clearer to name the Table 10 evaluation users/pairs explicitly rather than relying on the broader phrase “all exam instructions/users.”
- **Latency table and Figure 7:** The exact McNemar counts, Holm corrections, and nine-configuration Figure 7 caption are now consistent. The prior stale p-value confusion is fixed. The MuJoCo warm-start explanation remains a hypothesis rather than a controlled result, but the matched-friction differences are nonsignificant, so this is not a blocker for the latency conclusion.
- **Reachability protocol:** The grid resolution, bounds, pose, damping, iteration count, joint-limit enforcement, and residual threshold are now given. This is a substantial improvement. The text still does not specify arm-base transforms, tool offsets, collision treatment, or the routing/tie-breaking algorithm, so the new routing experiment is not fully reproducible from the paper alone.

DeepSeek’s hardware, external-benchmark, and full RTC/VLASH demands are correctly recognized as out of scope. They are not counted against this paper.

### Gemini 4 Neon

Gemini’s strongest remaining v4 concerns were also valid.

- **BC clone exceeding its teacher:** The parameter contradiction is fixed, and Appendix C.2 explains that BC data were collected from the Skill-FSM under reduced perception noise. This makes the 100% BC result non-comparable to the Skill-FSM’s 68.8% result under the standard held-out noise, which is an important distinction. Nevertheless, the paper should state that contrast more directly, and the stale initialization wording noted above should be removed.
- **Gemma-4-12B’s high physical SR despite 99 semantic target errors:** This remains unresolved. Section 4.2 notes the 99-error plateau but does not explain why a model with 99 semantically wrong targets still achieves 53.33% physical success. Given the paper’s central semantic-versus-physical theme, a compact breakdown by target-error magnitude or target type and physical outcome would be valuable. The likely relationship to the 0.5 cm semantic versus 5 cm/container-footprint physical tolerances should be measured rather than inferred.
- **Numerical/caption mismatches:** The +29.00 value and Figure 7’s nine configurations are fixed.
- **Position-flip reporting:** Table 10 now reports position-flip rates for all regimes. However, the accompanying “Pick L/R” column is not defined correctly. Section 4.3 calls 57%/52% “marginal arm rates,” but those values sum to 109%. They appear instead to be class-conditional pick-arm accuracies. This needs correction; see Section 2 below.

Gemini’s requests for real-robot execution, LIBERO/RoboTwin leaderboards, or an integrated media-to-hardware deployment remain outside the paper’s explicitly bounded scope.

### ChatGPT 6.3 Astra

The Astra review identified the most consequential v4 mathematical problems, and the v5 repairs are generally strong.

- **Table 10 reversal impossibility:** The criticism was fully valid. The new true HR↔HL reversal metric is bounded by the marginal HR/HL counts: for example, CorrSFT has 13 HR predictions and a 13% reversal rate, AnchorCPD has 14 and 14%, and R3Mix has min(114,56)=56 prompts and a 56% reversal rate. The old asymmetric metric has been removed. The remaining issue is the separate “Pick L/R” definition, not the reversal metric.
- **Exact rep12 inference:** This is fixed correctly. The reported mean differences correspond to integer episode-count differences: −1/288 = −0.347 pp, −3/288 = −1.042 pp, −7/288 = −2.431 pp, and +12/288 = +4.167 pp. The sign-flip p-values and Bonferroni adjustment are now coherent.
- **BC checkpoint audit:** The checkpoint count is fixed. The interpretation still needs propagation into Contribution 2 and the Section 4.4 heading.
- **Macro-category contradiction:** Appendix E now clearly distinguishes the six Exam A categories from the two additional Search/Check categories. This is resolved.
- **Reachability audit and routing:** This is substantially strengthened. The new 167→202 result directly addresses the concern that GT labels might be physically suboptimal. However, the routing rule and its paired uncertainty are not reported in enough detail, and Figure 1 still contains the stale phrase “GT oracle ceiling.”
- **Semantic-to-physical transition table:** Table 6 is useful and gives physical gains/losses and feasible/flagged splits. The prose also explains why “Other” semantic repairs correspond to place-arm corrections. It is not, however, a category-by-category transition table, and only one physical-loss example is supplied while the caption generalizes the explanation to all losses. The requested linkage is therefore substantially but not completely resolved.
- **Sparse paired inference and latency p-values:** These are fixed. Table 13’s exact counts and Holm values are internally coherent, including the 0.80 s result that does not survive correction.
- **Narrative consolidation:** The execution study is now clearly foregrounded, and RQ5–RQ6 are consolidated. Figure 1’s stale “oracle ceiling” wording is the main remaining propagation error.

No substantive Astra objection was empirically mistaken. The demands for physical robot trials, broad benchmark leaderboards, or full RTC/VLASH reimplementations would exceed the stated scope. The unmatched Twin/Oracle warm-start concern remains a reasonable secondary limitation, but the matched-friction differences are nonsignificant and do not undermine the main mismatch result.

## 2. Independent assessment of v5

### Soundness

#### Symbolic rule audit

The symbolic audit is unusually transparent about its central limitation: the spatial rule recovers a generator convention rather than discovering a universal arm-selection law. Section 3.2 gives the coordinate convention, tie behavior, prompt provenance, and 250/250 and 240/240 convention-consistency checks. This substantially strengthens the paper’s credibility.

The Table 1 and Table 5 counts are internally consistent:

- Llama: 53.0% of 300 gives 141 errors, matching Table 5.
- Qwen4B: 51.7% gives 145 errors.
- Qwen9B: 50.0% gives 150 errors.
- Gemma-E4B: 98.7% gives 4 errors.
- Gemma-12B: 55.67% gives 133 errors, displayed as 55.7 in Table 1.

The Spat fix counts exactly match the Full-rule gains, and the wrong-target fix count is zero for every backbone. The decomposition therefore supports the claim that the gain is spatial-convention recovery, not target repair.

One taxonomy definition remains ambiguous. Table 5 calls the first category “arm/step-count mismatch” while “Other” includes “place-arm” mismatch. As written, those categories overlap. The counts strongly suggest that “Arm” means pick-arm or step-count mismatch, so the label should be made explicit to support the claim of mutual exclusivity.

#### Physical execution and reachability

Table 2 is numerically coherent:

- Llama: 167 full successes, 88 wins and 2 losses imply 81 initial successes, or 27.00%.
- Qwen4B: 166−69+8 = 105, or 35.00%.
- Qwen9B: 166−89+2 = 79, or 26.33%.
- Gemma-12B: 161−1 = 160, or 53.33%.

The exact McNemar p-values are consistent with the discordant counts. The GT decomposition is also exact: 153/214 = 71.50%, 14/86 = 16.28%, and (153+14)/300 = 55.67%.

The new routing counts are coherent:

- Flagged subset: 14/86 = 16.28% → 39/86 = 45.35%.
- Overall: 167/300 = 55.67% → 202/300 = 67.33%.
- The implied feasible-subset result is 153/214 = 71.50% → 163/214 = 76.17%, although this useful result is not explicitly stated in the manuscript.

This is a strong positive result: it shows that the GT destinations are not inherently unusable and that the GT arm assignments are suboptimal. It also validates replacing “ceiling” with “reference.”

Several qualifications remain necessary:

1. **The routing experiment is an oracle-target diagnostic.** It uses known GT destinations and simulator-derived reachability. It is not a deployable planner result. Section 4.2 should explicitly scope the earlier sentence “GT DSL is used only by the offline scorer” to the Table 2 predicted-plan experiment, because the routing audit necessarily reads GT destinations before execution.
2. **The routing algorithm is underspecified.** The paper does not state how pick reachability is evaluated, how ties are resolved, whether collisions are considered, how relay sides are selected, or whether original handoff structure is preserved. The described reach grid appears primarily to audit placement targets, whereas routing claims to choose both pick and place arms.
3. **The routing result lacks paired inference.** Since 167 and 202 are measured on the same 300 prompts, the paper should report routing wins/losses, an exact McNemar p-value, and a paired CI, both overall and by reachability subset.
4. **The reach screen is appropriately caveated but incompletely reproducible.** Arm-base transforms, end-effector/tool offset, actual joint-limit values, and collision policy are absent. These matter because the routing result depends on the reach model.
5. **Terminology is not fully propagated.** The Abstract and Contribution 1 still say “unreachable,” and Table 6 says “GT-unreach.” Since the paper explicitly says the screen does not prove geometric impossibility, “IK-flagged” or “reach-screen-flagged” would be more accurate.

The 14 successful flagged prompts and 61 failed feasible prompts are transparently reported. The paper does not provide a detailed failure taxonomy for the 61 feasible failures, but “primitives also fail” is appropriately cautious.

#### Counterfactual analysis

The corrected direction-reversal metric is sound. The prior counts are integer-valued percentages, and the reversal rates obey the relevant bounds. The clean-file provenance is a major improvement.

However, Table 10’s “Pick L/R (%)” column has a remaining definition problem:

- The MP row is 57/52, which cannot be a marginal predicted-arm distribution because it sums to 109%.
- The values are coherent if they mean accuracy conditioned on the GT/object side: 57% correct when the convention requires L and 52% correct when it requires R.
- Under that interpretation, the 9 switched pairs imply 105 L and 95 R predictions across the 200 prompts, i.e. actual marginal rates of 52.5%/47.5%.
- The other rows also fit this interpretation: SFT0’s 0/100 means it always predicts R, while CorrSFT’s 100/1 is consistent with one switch.

Therefore, Table 10 should define “Pick L/R” as class-conditional correctness, and Section 4.3 should replace “57%/52% marginal arm rates” with “57%/52% side-conditional accuracies,” or report the actual marginal 52.5%/47.5%. This does not invalidate the directly computed 9% flip rate, but the current prose is mathematically impossible under its stated interpretation.

For maximum auditability, Table 10 could also include the paired HR/HL/NH transition counts rather than only marginals, reversal rate, and any-class-change rate. The current summaries are sufficient to check the reversal bound, but not to reconstruct every paired transition directly.

#### Policy evolution and initialization controls

The rep12 analysis is now appropriately conservative. The exact integer arithmetic, sign-flip tests, bootstrap over repeat-level integer differences, and explicit acknowledgment of shared task seeds and offset/map confounding are all good practice. The hard-task +4.17 pp result is correctly described as one additional success per 24 episodes and as confounded relative to flat.

The BC result is also much better documented. The 300 expert episodes use disjoint seeds and reduced noise, the 533-parameter count is correct, and the genome round-trip is checked. The conclusion that this demonstrates supervision dependence and MLP viability is reasonable. It does not isolate initialization as the cause of cold-start failure. The following stale claims should therefore be changed:

- Section 1, Contribution 2: “tracing cold-start MLP failure to initialization.”
- Section 4.4 heading: “MLP failure = initialization.”

A better heading is “MLP viability is supervision-dependent under this ES budget.”

#### Latency and mismatch

The latency analysis is substantially improved. The exact comparisons are internally consistent:

- At 0.24 s, foresight versus freeze has 71/0 discordances, giving two-sided p = 8.5×10⁻²².
- Foresight versus continue has 69/0, giving p = 3.4×10⁻²¹.
- Foresight versus stale at 0.80 s has 14/4, exact p = 0.0309, and five-cell Holm p = 0.154.
- The StressBench Holm values in Table 13 correctly leave only the 0.55×, 0.48 s Oracle-versus-Twin comparison below 0.05.

The main conclusion—that chunking carries most delay robustness while uncalibrated foresight is not reliably better than stale chunking—is supported. The warm-start-memory explanation for matched-friction Twin/Oracle differences remains unverified, but those differences are nonsignificant. It should remain explicitly labeled as a hypothesis rather than a demonstrated cause.

#### Statistical and protocol quality

The paper now reports exact paired counts where sparse discordance matters, avoids degenerate asymptotic intervals, and distinguishes descriptive parity from formal equivalence. This is a clear strength.

A few reproducibility details remain absent:

- The three-level map in Section 3.5 introduces \(\alpha\) and \(W_v\) without values or construction details.
- The bursty delay description gives “transition probabilities 0.20, 0.55” but not an explicit two-state transition matrix, although the self-transition probabilities can presumably be inferred.
- Section 3.3’s formula \(p=2/2^b\) should be written as \(\min(1,2^{1-b})\) for complete generality.

These are secondary because the associated results are either negative, confounded, or not central to the execution study.

### Presentation

The paper is dense but much better organized than v4. The execution study now provides a coherent center, and the appendix contains most of the secondary material. The scope boundary is stated repeatedly and clearly: no physical robot motion, perfect-state simulation, separate component studies, and no leaderboard-equivalence claim.

Several concrete presentation issues remain:

1. **Figure 1 still says “GT oracle ceiling” twice.** This directly contradicts Section 4.2’s statement that 55.67% is “not a proven upper bound,” and the routing result reaches 67.33%. Replace both with “GT-label execution reference.”
2. **Table 21’s columns and values appear misordered.** Its header is “ArUco hit / Obj. props. / Basket det.”, but the photo rows show 3.00 / 100% / 67%, and video rows show 3.75 / 100% / 25%. Since object proposals are counts and basket detection is a rate, the data appear ordered as “Obj. props. / Basket det. / ArUco hit.” This also matches Section 4.6’s 4/6 photo and 1/4 video calibration rates. Either reorder the values or correct the header.
3. **Table 10 does not define “Pick L/R,” and the main text mislabels it as marginal.**
4. **Table 5’s “Arm” and “Other” category definitions overlap unless “Arm” is restricted to pick-arm mismatch.**
5. **Table 6’s “GT-unreach.” label is stronger than the stated audit semantics.**
6. **Appendix E repeats the “Full prompt cards and parser scripts…” sentence twice.**
7. **The physical-loss explanation is generalized beyond the displayed evidence.** Table 6 says losses “occur where” the SFT0 arm is better, while the manuscript provides one verified example. Either document all 12 losses or soften this to “can occur.”

The manuscript’s broad component coverage still makes it feel somewhat collage-like, but the main execution narrative is now sufficiently clear that this is a presentation cost rather than a fundamental coherence problem.

### Contribution

The strongest contribution is the closed-loop falsification audit connecting symbolic plan quality to simulated physical execution. Three findings are particularly valuable:

- A large symbolic gain can be entirely explained by recovery of a generator-specific arm convention.
- Semantic target errors are not repaired by the rule, while physical execution can still succeed or fail for different reasons.
- GT symbolic arm labels can be physically suboptimal; reach-aware routing on the same destinations improves execution from 55.67% to 67.33%.

The last result is a meaningful positive finding rather than only a negative audit. It also gives a concrete recommendation: symbolic contracts should distinguish semantic convention labels from geometric executability.

The contribution is appropriately bounded. The spatial rule is not presented as a general law, hardware is not claimed, and the component studies are labeled as separate. The paper’s value is primarily diagnostic and methodological rather than a state-of-the-art benchmark result. The policy-ES, serving, and media-modeling components are less tightly connected to the central contribution, but they are now mostly confined to compact main-text summaries and appendices.

## 3. Remaining minor issues

### Major blockers

None identified. The core numerical results and main conclusions are supported. The following issues should nevertheless be corrected before publication because several are currently mathematically ambiguous or directly contradict the paper’s own caveats.

### Substantive but readily fixable

1. **Define Table 10’s “Pick L/R” correctly.** If 57/52 are side-conditional accuracies, say so and replace “marginal arm rates” in Section 4.3. If they are intended as marginal predictions, the values are impossible and must be recomputed.
2. **Fully specify the reach-aware routing audit.** Add arm-base transforms, tool offset, pick and place reach tests, collision policy, tie-breaking, relay selection, and whether handoff structure is preserved.
3. **Add paired routing statistics.** Report b/c, exact McNemar p-values, and paired CIs for 167→202 overall and for the feasible/flagged subsets. Explicitly report the implied feasible-subset 153→163 result.
4. **Scope the GT-use statement.** Clarify that GT DSL is offline-only for the Table 2 predicted-plan experiment, while the routing experiment is a separate oracle-target audit that uses GT destinations at routing time.
5. **Replace the remaining “oracle ceiling” and “unreachable” labels.** At minimum, fix Figure 1, the Abstract, Contribution 1, and Table 6.
6. **Correct the BC causal wording.** Change Contribution 2 and the Section 4.4 heading to reflect supervision dependence and MLP viability, not initialization alone.
7. **Fix Table 21’s column/value ordering.**
8. **Add the Gemma-12B semantic-error/physical-outcome breakdown.** This is important for interpreting why 99 wrong-target semantic errors coexist with 53.33% physical success.

### Minor polish

- Rename Table 5’s “Arm” category to “pick-arm/step-count” if that is the intended mutually exclusive definition.
- Either document all physical-loss cases or soften Table 6’s universal causal wording.
- Add paired HR/HL/NH transition counts to Table 10 or its appendix for direct auditability.
- State the three-level map’s \(\alpha\) and \(W_v\).
- Give the bursty delay transition matrix explicitly.
- Use \(\min(1,2^{1-b})\) for the general exact McNemar zero-loss formula.
- Remove the duplicated sentence in Appendix E.

## 4. Scores for v5

Soundness: 3/4
Presentation: 3/4
Contribution: 3/4
Overall: 5/6
Confidence: 4/5