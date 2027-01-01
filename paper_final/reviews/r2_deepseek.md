## 1. Cross-review of peer R1 reviews

### Reviewer M (R1-M)

**M1. Limited novelty / weak differentiation from contemporaneous work.**  
This criticism was mostly valid for v1 because the title/abstract framed the work as a general Real2Sim2Real or self-improving harness contribution. The 24-point harness space and the fact that the useful search edit is essentially “turn the rule on” did not support strong “evolved contract” language. v2 substantially repairs the framing: it renames the loop as verifier-gated search on frozen weights, explicitly bounds it to 24 points and L2–L3, and adds a positioning table (Appendix Table 6). For a controlled simulation diagnostic, demanding LIBERO/RoboTwin SOTA comparison is now out of scope and would be unfair. However, the novelty remains modest: there is still no direct RTC/VLASH-style asynchronous baseline, and the harness search is still a small discrete toggle whose main effect is already known from Table 1. v2 is honest about this, but it means the contribution should continue to be framed as diagnostic/falsification rather than a new self-improvement algorithm.

**M2. “Physical-invariant” rule is a benchmark convention.**  
This was technically correct and v2 addresses it well. The audit of 250/250 Exam A and 240/240 Exam B non-handoff labels, the explicit caveat in Section 3.2, and the changed title remove the physical-invariant overclaim. Remaining issues: the coordinate frame of \(o_x\) and tie handling at \(o_x=0\) are still not defined in the main text; no rotated-frame/noise stress test is reported; and the abstract’s “100% of non-handoff ground-truth labels” should be qualified as “audited Exam A/B labels,” since Exam C/Search/Check are not reported in that audit.

**M3. “Zero GT” ambiguity and prompt-label leakage.**  
This was a fair criticism of v1. v2 now distinguishes GT-free inference-time rule application from label-based harness selection/Check gating and GT-blind teacher generation. That is a genuine clarification. The deeper leakage concern remains only partially resolved: \(R_{\text{spat}}\) reads \(o_x\) from the prompt, and the audit shows that the generator assigned arms from the same side convention. v2 openly describes this as convention recovery, which is the right move. Still, the sentence “Rules read only predictions and input \(o_x\) (never GT plans)” should not be read as ruling out prompt–label correlation; v2 should explicitly say the prompt coordinate is label-correlated by construction and that the rules recover that benchmark convention. The hidden-GT teacher accuracy of 91.4% also deserves a sentence saying the teacher may infer the convention rather than independently repair semantics.

**M4. External validity and R2S2R framing.**  
Valid for v1 because the title, abstract, and Figure 1 implied real-to-sim-to-real transfer. v2’s narrowed title, explicit “no physical robot motion,” and Limitations item (1) make the hardware/leaderboard demand largely out of scope now. A reviewer asking for full LIBERO-Plus SOTA or physical robot trials from a paper explicitly scoped as simulation-only diagnostics is asking for out-of-scope work. What remains fair: the paper still does not evaluate the full integrated loop from real media → twin → symbolic plan → FSM rollout, and Figure 1’s “closed in simulation” arrow should not imply an end-to-end experiment that is not reported.

**M6. Latency/twin-foresight overclaims.**  
Valid in v1; v2 is much improved. The StressBench friction-mismatch table (Table 5) directly addresses the “twin may be privileged” concern, and the abstract now correctly says action chunking is the main robustness source. Remaining fair criticisms: (i) there is still no RTC/VLASH-style baseline, only stale-observation chunking; (ii) the \(K\ge4\) ticks claim in Section 4.6 is asserted rather than derived from the decoded plan; (iii) Table 4 reports a significant result at 0.80 s but does not give all p-values or a multiplicity correction across delays/metrics. v2 no longer overclaims superiority, so these are limitations rather than fatal contradictions.

**M7. Real-to-sim fidelity beyond loadability.**  
Valid, and v2 appropriately concedes that loadability is not fidelity. But the criticism is not fully resolved: Section 4.7 still says “34 runs” while Appendix Table 14 shows seven aggregated rows, with no run counts or per-input variance. More seriously, Table 14 as printed has an “ArUco” column showing 100% for all rows, which contradicts Section 4.7’s “4/6 photos and 1/4 videos.” This looks like a mislabeled column (“MuJoCo loadable”?) or a table-generation error. The paper still reports no object-level precision/recall, 3D position error, scale error, or basket-pose error. For a diagnostic paper this need not be a full fidelity benchmark, but the table and text must be consistent.

**M8. Missing definitions and statistical protocol.**  
Valid and only partly addressed. v2 adds repeat-level permutation tests, confidence intervals, and exact McNemar p-values, which is a real improvement. But several definitions are still missing from the main text: “Flip sens.” and “spatial sensitivity” in Table 2, the “wrong-target” error taxonomy in Table 1, medium/hard initial-state distributions and success criteria, the object coordinate frame, tie handling at \(o_x=0\), and the exact definitions of `CorrSFT`, `MP_MinPair`, `AnchorCPD`, and `R3Mix_SFT`. These are not cosmetic; they are needed to audit the central claims.

### Reviewer G (R1-G)

**G1. Rule generality and Gemma-4-12B anomaly.**  
This was a valid question. v2 answers the Gemma anomaly convincingly: 99 of 133 Exam A errors are wrong-target errors, and zero wrong-target errors are repaired, so the flat curve is explained. The generality issue is handled honestly by the convention audit and caveat. The remaining limitation is that generality is not empirically tested under rotated frames, coordinate noise, or obstacle-dependent arm choice; v2 says this would require re-auditing, which is acceptable for the narrowed scope.

**G2. Dynamics mismatch in twin-foresight.**  
This was a valid and important criticism. v2’s StressBench table (Table 5) is a good direct response: uncalibrated twin foresight does not significantly beat stale chunking, and oracle calibration helps at 0.55× friction at 0.24/0.48 s. This resolves the main overclaim. Small remaining issue: multiple delay/friction comparisons are reported without multiplicity discussion, and the sample is 64 paired episodes per cell.

**G3. End-to-end integration.**  
Not addressed. v2 still evaluates symbolic exams, low-level rollouts, and media modeling as separate components; there is no reported closed-loop pipeline from a reconstructed real-media twin through symbolic planning into FSM execution. Given the paper’s explicitly diagnostic scope, demanding a full reconstructed-scene closed loop may be beyond the minimum, but the framing should make clear that the pipeline is component-wise evaluated. Figure 1’s adaptation-loop arrow is somewhat stronger than the evidence.

**G4. Numerical/statistical discrepancies.**  
Mostly fixed. The Llama 53.0 vs 52.33 difference is now explained by standalone vs 4-bit NF4 quantization (footnote 1), and the 68.75/66.7/64.1 baseline distinction is explicitly separated in Section 4.4. However, new inconsistencies remain: Table 14’s ArUco column, the unreconciled “34 runs,” and Table 10’s caption defining stars/daggers that do not visibly appear in the table.

**G5. Fairness of MLP comparison.**  
This was valid in v1. v2’s BC-warm-start control is a strong response: cold-start MLPs fail, but BC-warm-started MLPs start at 100% on held-out seeds and remain there after ES. That correctly retracts “MLP architecture is inferior.” The key missing detail is whether the BC warm-start was trained only on training seeds and never on the 16 held-out seeds; without that statement, the 100% result could be misread as leakage. Also, “lossless genome round-trip” needs a one-sentence explanation.

**G6. Counterfactual training details.**  
Not adequately addressed. Section 3.4 gives the dataset size (200 pairs) but still does not define the objectives, pair-balancing ratios, replay sizes, or loss terms for `CorrSFT`, `MP_MinPair`, `AnchorCPD`, and `R3Mix_SFT`. This is a fair remaining criticism because Table 2 and the main RQ2 claim depend on these regimes. The fact that `MP_MinPair` reaches 100%/100% directional flip but only 57%/52% spatial arm grounding is interesting, but “spatial sensitivity 0.09” remains undefined.

## 2. Independent assessment of revised v2

### What is genuinely improved

- The scope correction is substantive: the title, abstract, and Limitations no longer claim physical-invariant rules or real robot deployment.
- The rule audit (250/250 Exam A, 240/240 Exam B) is exactly the right kind of check, and the Gemma-4-12B wrong-target explanation is convincing.
- The constant-offset control and BC-warm-start MLP control are strong falsification experiments; they materially improve the paper’s scientific honesty.
- The 12-repeat policy experiment (Table 3) is a real improvement over the n=6 pilot, with paired repeat-level tests and CIs. The numbers are internally consistent: fixed \(g_0=66.67/29.17\), flat \(66.67/29.17\), two-level \(\Delta=-0.35/-1.04\), three-level+offset \(\Delta=-2.43/+4.16\).
- The StressBench friction-mismatch table (Table 5) correctly weakens the twin-foresight claim and supports the revised conclusion that chunking is the primary latency mechanism.

### Remaining internal consistency and technical flaws

1. **Table 1 does not actually show the “holder+clamp” ablation claimed in the author response.**  
   Table 1 has only Off, Hold, and Full. There is no Hold+Clamp or Spatial-only column. Therefore the main-text claims “\(R_{\text{hold}}\) and \(R_{\text{clamp}}\) add zero points” and “all gains come from \(R_{\text{spat}}\)” are not directly supported by the displayed table. Hold-only supports the \(R_{\text{hold}}\) claim, but \(R_{\text{clamp}}\) is not isolated. This is a central evidence gap because the abstract’s main mechanistic claim depends on it. Add a Hold+Clamp column (and ideally Spatial-only) or soften the claim.

2. **Table 1’s error taxonomy is undefined.**  
   “Arm-only err.,” “Tgt-err,” and “Fixed arm/tgt” are used to explain the entire result, but the paper never defines what counts as a wrong-target error versus an arm error versus “other structural mismatch.” Without this, the “zero wrong-target errors repaired” claim is hard to audit. The categories should be defined in Section 3.2 or Table 1 caption.

3. **Table 14 is internally contradictory and unresolved.**  
   Section 4.7 says ArUco was detected in 4/6 photos and 1/4 videos, but Table 14’s “ArUco” column shows 100% in every row. The text also says “34 runs” while Table 14 has seven aggregated rows with no run counts. The “Basket” column values (3.00, 3.75) are not explained. This table needs a complete pass: correct column headers, add run counts/aggregation, and report the actual ArUco calibration rate. If the 100% column is MuJoCo loadability, rename it.

4. **Abstract overgeneralizes the convention audit.**  
   The abstract says the spatial convention “holds for 100% of non-handoff ground-truth labels.” The audit reports only Exam A (250/250) and Exam B (240/240); Exam C, Search, and Check are not reported. Qualify this as “audited Exam A/B non-handoff labels.”

5. **Latency plan-to-tick mapping is still unsupported.**  
   Section 4.6 says “One plan covers \(K\ge4\) ticks (0.32 s)” and then amortizes a 0.25 s query to 62.5 ms/tick. The arithmetic is fine, but the paper never establishes that one decoded symbolic plan yields at least four executable control ticks. R1-M’s original point was exactly that token length and tick length were conflated. Either give the decoder mapping or present \(K\ge4\) as an assumption.

6. **Table 4 significance reporting is incomplete.**  
   Only the 0.80 s foresight comparison is given with \(b,c,p\); other delays and the bursty column are not. The paper also performs several delay/metric comparisons without a multiplicity statement. Since the text now treats foresight as “modest and inconsistent,” this is less dangerous than in v1, but a small table of all paired counts/p-values would be cleaner.

7. **BC warm-start control lacks leakage detail.**  
   The 100% BC-warm-start result is important, but the paper must state the BC training data distribution and confirm that held-out seeds 700000+ were never used. Otherwise the control could be read as leaking the held-out evaluation distribution.

8. **Counterfactual regimes remain underdefined.**  
   `CorrSFT`, `MP_MinPair`, `AnchorCPD`, and `R3Mix_SFT` are named but not defined in a way that lets a reader reproduce or interpret Table 2. The “Flip sens.” and “spatial sensitivity” metrics need formulas. This is the largest remaining gap in RQ2.

9. **Low-level task protocol is still underspecified.**  
   Medium/hard initial-state distributions, success criteria, observation/action normalization, and the coordinate frame used for “left/right” are not defined in the main text. Section 3.5 gives architecture and genome maps but not the task distribution. This matters for Table 3 and Table 10.

10. **Some minor numerical/presentation inconsistencies.**  
   The Gemma-4-12B gain is reported as 0.67 points in text but 55.7→56.3 displays 0.6; give exact counts or say “0.67 using unrounded values.” Table 6’s positioning layout appears malformed in the provided text (missing/merged cells for RTC/VLASH and Physical RSI). Table 10’s caption defines stars and daggers but the markers are not visible. Section 4.4’s “75.0→81.25% verification runs” is not obviously mapped to Table 3 or Table 10.

### Soundness, presentation, and contribution

- **Soundness:** improved from v1. The paper now contains real falsification controls and better statistics. It is still not fully auditable because the clamp ablation, error taxonomy, counterfactual regime definitions, and BC leakage statement are missing or inconsistent. I would call it “good with important gaps,” not yet fully tight.
- **Presentation:** still weak. The main text is dense and several tables are malformed or unexplained; Table 14 is the worst offender. Definitions that belong in the main text are deferred or absent.
- **Contribution:** modest but real. The value is in the diagnostic protocol and negative/falsification results: rules restore a convention rather than physical reasoning; LLM-prior hard-task gains equal a 2 mm offset; cold-start MLP failure is initialization; chunking, not twin foresight, carries latency robustness. This is useful for CoRL, but the custom diagnostic scope and lack of integrated evaluation limit impact.

## 3. Concrete prioritized revisions

1. **Repair Table 1 and the rule-decomposition claim.**  
   Add a Hold+Clamp column and, if possible, a Spatial-only column so the statement “\(R_{\text{clamp}}\) adds zero points; all gains come from \(R_{\text{spat}}\)” is directly supported. Define “wrong-target,” “arm-only,” and “other structural” errors in the caption or Section 3.2. This is the highest-priority fix because it underpins the abstract’s main mechanistic claim.

2. **Fix Appendix Table 14 and reconcile the “34 runs.”**  
   Rename the 100% column if it is MuJoCo loadability, not ArUco; report the actual ArUco rates (4/6 photos, 1/4 videos); add a run-count column; explain the “Basket” column; and state how the 34 runs aggregate to seven rows. If per-run variance is unavailable, say so.

3. **Add missing definitions in the main text or a compact appendix table.**  
   Define the \(o_x\) coordinate frame and tie rule at \(o_x=0\); define medium/hard initial-state distributions and success criteria; define “Flip sens.” and spatial sensitivity; and give the training objectives/pair-balancing ratios for `CorrSFT`, `MP_MinPair`, `AnchorCPD`, and `R3Mix_SFT`. Also state that BC warm-start used only training seeds and not the 16 held-out seeds.

4. **Tighten the latency claims and reporting.**  
   Give the plan-to-tick decoder mapping or explicitly mark \(K\ge4\) as an assumption. Report paired counts/p-values for all Table 4 foresight comparisons, and add one sentence on multiplicity across delays/metrics. Clarify that the experiment has no direct RTC/VLASH baseline and does not claim superiority to it.

5. **Clean up scope and presentation consistency.**  
   Change the abstract’s “100% of non-handoff labels” to “audited Exam A/B non-handoff labels”; state explicitly that the pipeline components are evaluated separately rather than as an integrated closed loop; fix the Table 6 positioning layout and Table 10 markers; and clarify exact/unrounded 0.67-point Gemma gain. Also clarify whether the 5.2–10.6 s xhigh row is the same Muse-30B model on llama.cpp, since Table 13 labels it “llama q8/xhigh.”

## 4. Scores for revised v2

Soundness: 3/4
Presentation: 2/4
Contribution: 2/4
Overall: 4/6
Confidence: 4/5