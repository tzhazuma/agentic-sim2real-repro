## 1. Cross-evaluation of peer R3 reviews and adequacy of fixes

**DeepSeek V4.1 Flash.** The most important criticism was valid. The original causal explanation of the physical-success gap conflated nominal reachability failures with execution failures. Section 4.2 now establishes that 72 of 133 GT execution failures occur among flagged prompts and 61 among IK-feasible prompts. The new routing experiment substantially strengthens this explanation. The parameter count, maximum physical gain, evaluation-pair disjointness, and Figure 7 caption are also corrected. Two smaller concerns remain. The Twin-versus-stale Holm-adjusted values are recoverable but still absent from Table 13, and the contact warm-start explanation in Appendix D remains a plausible hypothesis without a reset ablation.

**MiniMax M4.** Its request for a reach-aware arm-selection control was particularly well motivated. The improvement from 167 to 202 successful executions on unchanged GT destinations directly refutes the former interpretation of 55.67% as an execution ceiling. The reachability protocol is substantially more reproducible. However, Table 6 provides physical transitions stratified by GT reachability, without the requested cross-tabulation by semantic target-error subtype. The detailed executor specification and complete search-candidate ledger also remain partial. These limitations warrant narrower mechanistic interpretations but do not undermine the principal measured gains.

**Gemini 4 Neon.** The parameter-count correction and five-regime position-flip reporting resolve its concrete numerical concerns. Its questions about BC outperforming its teacher and Gemma-4-12B retaining high physical success are reasonable diagnostic questions. Neither observation constitutes a mathematical contradiction. A supervised policy can outperform its teacher, and 160 physical successes are compatible with 99 wrong-target predictions among 300 prompts. The supplied evidence does not establish precisely why either phenomenon occurs.

I agree with the reviewers’ scope judgments. Physical hardware trials, external leaderboard comparisons, and full RTC/VLASH implementations are unnecessary for evaluating the stated simulation-based claims.

## 2. Independent assessment of v5

### Soundness

The central contribution is technically credible. The combination of decomposed rule interventions, paired physical execution, GT-label auditing, and an alternative routing control provides meaningful evidence about how symbolic benchmark conventions affect simulated manipulation.

**Rule decomposition and physical execution.** I independently reconstructed the integer outcomes from Tables 1, 2, 5, and 6.

| Backbone | Semantic correct off → +R | Physical successes off → +R | Physical gains/losses | RD (pp) |
|---|---:|---:|---:|---:|
| Llama-3.1-8B | 159 → 300 | 81 → 167 | 88/2 | +28.67 |
| Qwen3.5-4B | 155 → 282 | 105 → 166 | 69/8 | +20.33 |
| Qwen3.5-9B | 150 → 294 | 79 → 166 | 89/2 | +29.00 |
| Gemma-4-E4B | 296 → 296 | 165 → 165 | 0/0 | 0.00 |
| Gemma-4-12B | 167 → 169 | 160 → 161 | 1/0 | +0.33 |

All five Table 2 risk differences, paired Newcombe-Wilson intervals, and exact McNemar probabilities reproduce to the reported precision. The abstract and main experimental narrative agree with these results. Table 5's error categories sum correctly, and the reported zero repairs across 126 wrong-target errors support the central semantic finding.

**Reach-aware routing.** This is the strongest addition to v5.

| GT reachability stratum | GT-label execution | Reach-aware routing | Net successes |
|---|---:|---:|---:|
| Flagged | 14/86 | 39/86 | +25 |
| IK-feasible | 153/214 | 163/214 | +10 |
| Overall | 167/300 | 202/300 | +35 |

The overall improvement is exactly 11.67 percentage points. Its statistical credibility is unusually robust even without the missing paired routing transition counts. The two strata permit at most 14 and 51 losses, respectively. Consequently, the least favorable compatible overall transition counts are 100 gains and 65 losses, yielding a two-sided exact McNemar \(p\approx0.00793\). The observed paired result must be at least this statistically compelling under the stated testing framework.

The conclusion that GT arm assignments are physically suboptimal **in aggregate** is well supported. The author's stronger response statement that the experiment proves the destinations are reachable goes too far. Forty-seven flagged prompts still fail after routing. Furthermore, the ten additional successes on nominally feasible prompts show that the benefit extends beyond correcting flagged assignments.

**Counterfactual diagnostics.** Table 10's revised reversal rates are mathematically consistent. I checked joint feasibility against the directional accuracies, three-class priors, and any-class change rates for all five regimes. For example, R3Mix admits the following transition matrix, with rows representing L→R predictions and columns representing R→L predictions, ordered HR, HL, NH:

\[
\begin{pmatrix}
14&38&28\\
18&0&0\\
2&0&0
\end{pmatrix}.
\]

This produces exactly the reported 80%/38% accuracies, 57%/28%/15% priors, 56% true reversal rate, and 86% any-class change rate. The earlier impossibility objection is resolved. MP_MinPair's 57%/52% conditional arm accuracies are likewise compatible with nine position-induced switches.

**Policy replication.** Table 16's four mean differences correspond to integer aggregate differences of \(-1,-3,-7,+12\) successes over 288 evaluations. The reported percentages follow correctly. In particular, the medium two-level result necessarily has two-sided sign-flip \(p=1\), given its odd aggregate difference of magnitude one. The hard offset result is compatible with ten nonzero positive repeat differences, giving \(8/4096=0.001953125\) and Bonferroni-adjusted \(p=0.0078125\). The other reported permutation probabilities and bootstrap endpoints are arithmetically feasible. Exact reproduction of every bootstrap result would require the underlying repeat vectors.

The authors appropriately disclose shared task seeds and the offset/map confound. The replication supports the absence of a demonstrated hierarchy-only improvement. The positive hard-task result remains limited to the combined intervention.

**Latency.** Tables 13–15 support the main conclusions. The 0.24 s reactive comparisons reproduce, as do the main 0.80 s Holm-adjusted \(p=0.154\) and the StressBench 0.55×/0.48 s adjusted \(p=0.046875\). The evidence for chunking is substantially stronger than the evidence for calibration-dependent foresight benefits.

### Presentation

The main narrative is substantially clearer with the executed symbolic-to-physics study at its center. Section 3.2's explicit disclosure of the generator convention is particularly important for interpreting the headline accuracy improvements.

The manuscript remains dense for eight main-text pages. Several stale figure labels, captions, and causal statements survive despite the response claiming their complete correction. These are identifiable and readily repairable.

### Contribution

The paper offers a valuable diagnostic methodology for robot-learning researchers. Its most consequential finding is that recovering a symbolic arm-selection convention can deliver large simulated execution gains while simultaneously reproducing physically inferior arm assignments. The reach-aware routing intervention makes this finding actionable.

The counterfactual handoff results, constant-offset control, and latency experiments provide additional useful falsification evidence. Their contribution is primarily empirical and methodological. The paper's value lies in the controlled separation of mechanisms and the resulting implications for benchmark design.

## 3. Remaining minor issues (if any)

**Major blockers:** None for the explicitly bounded simulation and falsification-audit claims.

The following corrections remain worthwhile before publication.

1. **Figure 1 and §1, contribution 1.** Figure 1 still contains “GT oracle ceiling” twice, despite the corrected caption and manuscript prose. Replace both occurrences. Also distinguish 28.67% of prompts from 26.57% of placement units (\(93/350\)) when describing arm-target assignments.

2. **§4.2, reachability and routing.** Specify the routing tie-break when both arms pass the screen, the fallback when neither passes, and how prescribed handoffs are handled. Include the routing gain/loss counts and the implied 76.17% feasible-subset result. Qualify “arm misassignment dominates” because the experiment establishes a substantial contribution without identifying every failure's cause.

3. **§1, contribution 2, and §4.4.** “Tracing cold-start MLP failure to initialization” and “MLP failure = initialization” still contradict the appropriately qualified interpretation later in §4.4. The 533-parameter count is correct. Clarify whether teacher and BC evaluation used identical perception noise. Likewise, isolated selection prevents held-out leakage but cannot guarantee prevention of held-out performance degradation.

4. **Figure 3(a), §3.4, and Table 10.** Figure 3 still displays 37% for R3Mix R→L, whereas Table 10 correctly reports 38%. Define `Pick L/R` explicitly as conditional accuracies. Section 3.4 should identify the 100+100 matched pairs as evaluation sets to avoid confusion with training supervision.

5. **Table 16 and Appendix C.1.** Table 16 promises bootstrap confidence intervals in its caption but displays only differences and probabilities. Appendix C.1 still says Table 13 contains latency RD confidence intervals, although those intervals were removed. Correct both references.

6. **Table 21 and Appendix E.** The extracted Table 21 still appears to misalign the ArUco, object-proposal, and basket-detection columns. Verify the rendered alignment against the stated 67%/25% calibration rates. Appendix E repeats the sentence about supplementary prompt cards and parser scripts.

7. **Appendix D and §4.6.** Present retained contact warm-start state as a hypothesized explanation pending direct isolation. Clarify whether 62.4 ticks refers to a successful episode or primitive and specify the Skill-FSM control period underlying the five-second estimate.

These issues affect precision and reproducibility more than the validity of the principal results.

## 4. Scores for v5

I recommend **Accept (5/6)**. The central findings survive independent numerical scrutiny, and the routing experiment provides clear additional scientific value. The remaining limitations and editorial inconsistencies preclude an exceptional rating, but I find no unresolved major flaw within the paper's declared scope.

Soundness: 3/4
Presentation: 3/4
Contribution: 3/4
Overall: 5/6
Confidence: 4/5