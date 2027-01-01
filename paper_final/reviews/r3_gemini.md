## 1. Cross-evaluation of prior R2 reviews and revision adequacy

Both R2 reviews were fair, technically sharp, and well-calibrated to the paper's explicitly bounded simulation-diagnostic scope. Almost all of their core methodological and presentation critiques have been thoroughly resolved in v4, with only a few minor residual items.

### Fair R2 criticisms now resolved in v4
- **Rule decomposition and error taxonomy (Peer A #1, #2; Peer B A.1, A.2, A.4, A.5, A.6):** Table 1 now reports `Off`, `Hold`, `H+C`, `Spat`, and `Full` side by side with `Spat fix/brk` counts, directly proving that `R_spat` alone accounts for 100% of the gain while `R_hold` (0 edits) and `R_clamp` (2 edits on 12B, 0 fixes) add zero points. Appendix Table 6 defines a mutually exclusive error taxonomy summing exactly to total errors (141, 145, 150, 4, 133). The "three non-saturated models" misnomer is fixed to "three convention-sensitive backbones," the non-handoff subset (`n=250` Exam A, `n=240` Exam B) is explicitly defined, Figure 2 drops the stale "Invariant/holder" label, and the convention audit is accurately scoped to audited Exam A/B non-handoff labels (Peer A #4; Peer B A.3).
- **Harness search auditability and stack reconciliation (Peer B B.1–B.4):** Section 3.3 specifies the 70-point ledger, neighbor budget, and admission thresholds; Appendix Table 7 provides the full Search/Check acceptance trace; Table 9 is clearly labeled as 9 selected configurations; Footnote 1 reconciles standalone vs. NF4 Exam A and B numbers before and after rules; and Section 4.3 explicitly states both NF4 (+47.3/+33.0) and standalone (+47.0/+28.7) gains.
- **Counterfactual regime specification (Peer A #8; Peer B B.5):** Appendix Table 8 now specifies exact initial adapters, data counts, replay ratios, objectives, and hyperparameters for all five regimes, and Section 4.3/Table 10 resolve the 1.00 direction-flip vs. 0.09 object-position arm-flip sensitivity distinction.
- **Policy evolution protocol and attribution caveats (Peer A #7, #9; Peer B C.1–C.5):** Appendix C.1 updates the replication protocol (`12` run seeds `600000+100r`, `24` held-out seeds `700000–700023`, bootstrap CI procedure), Table 12 defines medium/hard task distributions and success criteria, Section 4.4 explicitly discloses the hierarchy null, the offset/map confounding, the `7/24` vs. `8/24` unit scale, and run-conditional inference over shared task seeds. Appendix C.2 documents the BC warm-start protocol (disjoint seeds `320000–320299`, Skill-FSM teacher, lossless genome round-trip).
- **Latency semantics, multiplicity, and StressBench anomalies (Peer A #6; Peer B D.1–D.4):** Section 3.6 clarifies chunk-return delay, zero-sensing-lag state access, and the continuous actor architecture (`formal_s0_r1.pt`, not $\pi_0$). Appendix Table 13 adds matched-pair 95% CIs and Holm-adjusted $p$-values (showing the main 0.80 s result has $p_{\text{Holm}}=0.154$ and only the 0.55$\times$/0.48 s StressBench cell survives 6-cell Holm at $p_{\text{Holm}}=0.047$). Appendix D explains the 1.0$\times$ Twin-vs.-Oracle discrepancy via MuJoCo contact warm-start memory in separate twin instances, and Section 4.5 explains why 0.55$\times$ block friction improves SR (gripper friction unchanged, lower peak forces and fewer lift-drops).
- **Serving amortization and modeling table (Peer A #3, #5, #10):** Unsupported $K \ge 4$ ticks is replaced by measured 62.4 ticks ($\approx 5.0$ s) per successful medium primitive; Table 19 and Figure 7 are unified to the exact same 9 rows; Appendix Table 20 now sums to 34 runs with accurate ArUco rates (67% photo, 25% video), `Obj. props.`, and `Basket det.`; Table 4 layout and Table 16 markers are fixed.

### Partially unresolved or newly introduced minor issues
- **BC warm-start parameter count and teacher-exceeding SR:** While Appendix C.2 resolves leakage concerns, Table 18 still lists `MLP (1061 params)` in contradiction to `533-weight MLP` in Section 4.4 and Appendix C.2, and the text does not explain how a BC clone of Skill-FSM achieves 100.0% on held-out seeds where the Skill-FSM teacher itself scores 68.8%.
- **Position-flip metric visibility:** The 0.09 position-flip arm sensitivity is explained in prose for `MP_MinPair`, but not tabulated across all five regimes in Table 10.

### Demands that would be out-of-scope
- Requiring real-world dual-arm robot execution, end-to-end media-to-robot integration, or competitive leaderboard results on LIBERO/RoboTwin would be out-of-scope: v4 explicitly bounds its claims to simulation and falsification audits, visually separates the executed symbolic-to-physics chain from component diagnostics in Figure 1, and stops hardware claims at interlocked dry-run. Similarly, requiring a full RTC/VLASH scheduling re-implementation is unnecessary given the explicit disclaimers in Sections 4.5 and 5.

---

## 2. Independent technical assessment of v4

### Contribution
The addition of the **closed-loop symbolic-to-physics execution study (Table 2)** and the **GT IK reachability audit** is a major upgrade that directly connects v4's symbolic diagnostics to physical manipulation outcomes—making the paper far more relevant to CoRL. Two findings stand out:
1. Post-hoc spatial convention rules convert directly into large physical gains (+20.33 to +29.00 pp, $p \le 3.1 \times 10^{-13}$) on the three convention-sensitive backbones, matching the 55.67% GT-plan executor ceiling without retraining, while failing to move Gemma-4-12B (+0.34 pp).
2. Even 100% semantic agreement with GT yields only 55.67% physical success because **28.7% (86/300) of Exam A GT prompts assign physically unreachable arm-target pairs** (GT SR is 71.50% on the 214 IK-feasible prompts vs. 16.28% on the 86 unreachable ones). This is a concrete, generalizable lesson about semantic-vs.-physical metric gaps in synthetic symbolic benchmarks.

Combined with the falsification controls (constant 2 mm offset reproducing LLM-prior hard gains; BC warm-start refuting cold-start MLP incapacity; minimal-pair counterfactuals exposing persistent 9% position-flip sensitivity; uncalibrated twin foresight failing to beat stale chunking under friction mismatch), v4 provides a genuinely useful diagnostic and methodological checklist for the robot-learning community.

### Soundness
Methodology, statistical discipline, and scientific honesty are strong. Matched-pair CIs, exact McNemar and sign-flip permutation tests, Holm/Bonferroni multiplicity corrections, and explicit disclosures of confounding and idealizations (perfect-state IK servoing, zero sensing lag, shared task seeds, dataset-specific $o_x$ convention) are all handled rigorously.

Cross-checking internal numbers across the abstract, main text, tables, and appendices confirms broad arithmetic consistency (e.g., Table 1 and Table 6 error sums; Table 2 $b/c$ counts and RDs; GT reachability split $153/214 = 71.50\%$, $14/86 = 16.28\%$, $167/300 = 55.67\%$; Table 13/14 Holm adjustments; Table 15/16/17 policy ES deltas; Table 19 speedup $273.6/31.1 = 8.8\times$; Table 20 $3\times 6 + 4\times 4 = 34$ runs). However, four concrete discrepancies/gaps remain:

1. **Table 18 vs. Section 4.4 / Appendix C.2 parameter count contradiction:** Section 4.4 (line 256) and Appendix C.2 (line 508) state that BC warm-start uses the **533-weight MLP-16** ($27 \to 16 \to 5$), whereas Appendix Table 18 (last row) labels it **`MLP (1061 params)`** (which corresponds to MLP-32).
2. **Introduction Contribution 1 peak physical gain understates Table 2:** Section 1 (line 45) states rules "lift physical success by up to +28.67 points," which is Llama-3.1-8B's gain, whereas Table 2 shows Qwen3.5-9B achieves **+29.00 pp** (26.33% $\to$ 55.33%, $b/c = 89/2$).
3. **Unexplained Gemma-4-12B physical-vs.-semantic gap (Table 2 vs. Table 1/Table 6):** Gemma-4-12B has 55.7% semantic accuracy with **99 wrong-target errors** out of 300 prompts, yet achieves **53.33% physical SR** (160/300)—only 2.34 pp below the 55.67% GT oracle ceiling and nearly double Llama's 27.00% physical SR at 53.0% semantic accuracy. Presumably, many of Gemma-4-12B's "wrong-target" semantic errors violate the strict 0.5 cm grammar coordinate tolerance while still landing within the 5 cm physical `PLACE_AT` tolerance or inside the container footprint (`PLACE_IN`), whereas Llama's arm-choice errors cause complete execution failures. Without stating this explicitly, Table 2 appears paradoxical.
4. **Unexplained BC clone outperforming its own teacher by +31.2 pp (Table 18 & Appendix C.2):** The BC warm-start MLP is cloned from Skill-FSM (`DEFAULT_POLICY_PARAMS`) on 300 training seeds with reduced perception noise, yet achieves **100.0%** on held-out seeds `700000–700015` where Skill-FSM (`Fixed initial g0`) scores only **68.8%**. The manuscript should clarify whether the BC MLP was evaluated under the exact same observation noise as Skill-FSM and why it outperforms its teacher by 31.2 points (e.g., smoothing discrete FSM phase transitions or noise resilience).

### Presentation
Presentation is substantially improved over v2. The 8-page main text is tight, readable, and cleanly structured; Figure 1 clearly distinguishes the executed closed-loop symbolic-to-physics chain from the separate component studies and hardware dry-run boundary; and the appendices are well-organized and cross-referenced. One remaining caption mismatch: **Figure 7's caption** (page 21) still reads "Muse-30B ... on the 32 GB desktop GPU," even though the updated plot and Table 19 now include Server-149 and Nano rows.

---

## 3. Remaining actionable improvements (up to 5)

1. **Fix the Table 18 MLP parameter count contradiction and clarify BC-vs.-teacher parity:** Reconcile `MLP (1061 params)` in Appendix Table 18 with `533-weight MLP` ($27 \to 16 \to 5$) in Section 4.4 and Appendix C.2. Add 1–2 sentences in Appendix C.2 confirming that the BC MLP and Skill-FSM were evaluated under identical held-out perception noise and briefly explaining why the BC clone achieves 100.0% vs. the Skill-FSM teacher's 68.8%.
2. **Explain Gemma-4-12B's high baseline physical SR (53.33%) despite 99 wrong-target semantic errors:** In Section 4.2, add a brief breakdown of Gemma-4-12B's 99 wrong-target errors (e.g., coordinate deviations between the 0.5 cm semantic tolerance and the 5 cm / container-footprint physical tolerance vs. wrong container identities), and add one sentence summarizing why GT physical SR is 71.50% (rather than 100%) on the 214 IK-feasible prompts.
3. **Fix the two minor text/caption mismatches:** Update Section 1 line 45 from "up to +28.67 points" to "up to +29.00 points" (matching Qwen3.5-9B in Table 2), and update Figure 7's caption to mention both the 32 GB desktop GPU and contended Server-149 GPU (including Nano), matching its plot title and Table 19.
4. **Add object-position arm-flip sensitivity to Table 10:** Include a `Pos. flip` column in Appendix Table 10 alongside `Dir. flip` for all five counterfactual regimes so readers can directly compare the 0.09 `MP_MinPair` value against `SFT0`, `CorrSFT`, `AnchorCPD`, and `R3Mix_SFT`.

---

## 4. Scores for v4

Soundness: 3/4
Presentation: 3/4
Contribution: 3/4
Overall: 5/6
Confidence: 4/5
