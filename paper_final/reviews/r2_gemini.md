## 1. Cross-review of peer R1 reviews

### Assessment of Peer Reviewer 1 (Reviewer D)
- **Valid criticisms that v2 genuinely resolved:**
  - *Abstract vs. Table 1 contradiction (Gemma-4-12B)*: A clear factual error in v1. Resolved in v2 by reporting 50.0–53.0% $\to$ 94.0–100.0% on the three non-saturated backbones, separating Gemma-4-E4B (98.7%) and Gemma-4-12B (55.7% $\to$ 56.3%), and explaining the latter via error decomposition (99/133 wrong-target errors).
  - *"Physical-invariant" overclaim and dataset-convention audit*: Completely valid. Resolved in v2 via the rule-factor ablation (Table 1 showing $R_{\text{hold}}$ and $R_{\text{clamp}}$ add 0 points) and the ground-truth convention audit (250/250 Exam A and 240/240 Exam B non-handoff labels obey $L \iff o_x < 0$).
  - *Small-sample policy RSI, cold-start MLP unfairness, and LLM-prior attribution*: All three were decisive methodological flaws in v1. V2 resolved them with actual experiments rather than prose hedges: the 12-repeat $\times$ 24-seed replication (Table 3), the fixed 2 mm offset control (`grasp_z=0.046` reproducing 37.50% in 6/6 runs without an LLM), and the BC-warm-started MLP control (100% init and post-ES in Appendix Table 12).
  - *R2S2R framing and 24-point "evolution" overclaiming*: Valid and resolved via the new title, updated Figure 1, L2–L3 scoping, and explicit no-hardware-motion framing.
- **Valid criticisms only partially resolved:**
  - *Baseline reconciliation and multiplicity*: V2 disambiguates 68.75%, 66.7%, and 64.1%, and adds CIs and Bonferroni adjustment for Table 3, but still leaves the `75.0% -> 81.25%` verification-run baseline in Section 4.4 unreconciled and omits multiplicity handling for Tables 4–5.
  - *Disconnected symbolic vs. closed-loop evaluation (Question 6)*: Still true that symbolic plans (Exams A/B/C) are never decoded into closed-loop MuJoCo rollouts; acceptable under v2's narrowed diagnostic scope, though worth keeping explicit.
- **Unfair or out-of-scope demands:**
  - *Weakness 5 (requiring full empirical baselines of RTC/TTRTC/VLASH, ACDC, Agentic Real2Sim, RoboExpand, RoboEvo2, and LIBERO/RoboTwin leaderboards)*: Overreaches for a controlled diagnostic and mechanism-falsification paper. Once v2 drops SOTA and end-to-end R2S2R claims, demanding re-implementation of half a dozen contemporaneous pipelines across external benchmarks is not a reasonable bar; the structured positioning table (Appendix Table 6) plus the StressBench friction-mismatch control (Table 5) are the right level of response.

### Assessment of Peer Reviewer 2 (Reviewer M)
- **Valid criticisms that v2 genuinely resolved:**
  - *Benchmark-convention vs. physical-feasibility distinction and "zero GT" ambiguity*: Valid and cleanly resolved in Sections 3.2–3.4 (distinguishing GT-free inference-time rules, GT-scored Search/Check pools, and GT-blind teacher generation).
  - *Twin-foresight oracle concern and dynamics mismatch*: A very sharp R1 catch. Resolved in v2 by specifying the exact continuous actor (`formal_s0_r1.pt`), delay/chunk parameters ($\hat L, H_{\text{chunk}}, T_q$), and adding StressBench (Table 5), which transparently shows uncalibrated twin foresight never significantly beats stale chunking under mismatch.
  - *Real2Sim loadability vs. fidelity overclaim*: Valid and resolved by explicitly retracting metric fidelity claims and reporting uncalibrated fallbacks and clutter false positives honestly in Section 4.7.
- **Valid criticisms only partially resolved:**
  - *Serving-to-rollout amortization conflation*: Section 4.6 still asserts `K >= 4` decoded ticks (0.32 s) without explaining how 8.8–10.1 symbolic tokens map to control ticks or bridging the Muse-30B symbolic planner to the separate continuous actor in Section 4.5.
  - *Missing definitions and minor statistical/table polish*: `Flip sens.` in Table 2 is still undefined; the unused `†` remains in Table 10's caption; the 34 Real2Sim runs are still not transparently summed in Table 14.
- **Unfair or out-of-scope demands:**
  - *Weaknesses 1 & 4 and Question 6*: Demanding LIBERO/RoboTwin 2.0 leaderboards, head-to-head comparisons against six contemporaneous systems, and 3D ground-truth pose/scale benchmarks on real lab media is out of scope now that the paper has explicitly repositioned itself as a simulation-only diagnostic study without real-robot transfer claims.

---

## 2. Independent assessment of revised v2

### Genuine resolution of R1 weaknesses
This is a strong, unusually disciplined revision. Instead of merely hedging claims, the authors executed targeted falsification experiments and reported deflationary outcomes candidly:
- $R_{\text{hold}}$ and $R_{\text{clamp}}$ add zero points; $R_{\text{spat}}$ accounts for the entire Exam A/B lift by restoring a generator convention.
- The "LLM prior" in policy evolution was a constant 2 mm grasp-height shift (`0.048 -> 0.046 m`), not semantic reasoning.
- Cold-start MLP failure under tiny-budget ES was an initialization artifact; BC-warm-started MLPs start and remain at 100.0%.
- Action chunking—not uncalibrated twin foresight—drives latency robustness.

### Internal consistency check and remaining concrete flaws
Most numbers across the abstract, main text, and tables are internally consistent (e.g., Table 1 error counts and NF4 53.0% vs. 52.33% reconciliation in Footnote 1; Table 3 deltas and Bonferroni $4p = 0.0078$ from exact $p = 8/4096 = 0.00195$; Table 4's $+7.8$ pp at 0.80 s). However, several concrete technical and writing issues remain:

1. **Unexplained `Twin != Oracle` on matched `1.0x` friction in Table 5 (Section 4.5):** Table 5 states that `Twin` assumes `1.0x` friction and `Oracle` uses true friction. On the `1.0x` friction rows, both therefore use `1.0x` friction—yet their success rates differ in all three rows (`64.06` vs. `57.81` at 0.24 s; `37.50` vs. `40.62` at 0.48 s; `14.06` vs. `15.62` at 0.80 s). If this comes from policy/rollout stochasticity, non-shared RNG streams, or another unmentioned dynamics parameter, it must be explained; otherwise it looks like a bug in the StressBench harness. Additionally, the much higher SR on slippery `0.55x` friction (`82.81–95.31%`) than on nominal `1.0x` friction (`56.25–64.06%`) is counterintuitive and needs a one-sentence physical explanation.
2. **Confounded row in Table 3 and understated null result on hierarchy (Section 4.4):** In the 12-repeat replication (Table 3), `two_level ES` shows no gain over `flat ES` (`-0.35 pp`, $p=0.977$ medium; `-1.04 pp`, $p=1.000$ hard), and the third row is `three_level + fixed z offset` (`+4.16 pp` hard, $p=0.0020$) without a `flat + fixed z offset` or `three_level`-only row. Thus Table 3 confirms the `+4.16 pp` hard gain is reproducible without an LLM, but confounds `three_level` with the 2 mm offset. Section 4.4 should state explicitly that hierarchical parameterization itself did not improve over flat ES in the high-power replication.
3. **Unreconciled `75.0%` baseline in Section 4.4 (line 216):** Line 212 cleanly separates `68.75%`, `66.7%`, and `64.1%`, but line 216 still states "improved held-out SR in verification runs (75.0 $\to$ 81.25% medium, 31.25 $\to$ 37.5% hard)" without explaining why that verification run started at `75.0%` instead of `68.75%`.
4. **Leftover v1 wording and missing table definitions:**
   - **Appendix Figure 2(a)** still has the panel title `"Invariant rule contract fixes holder/arm errors"`, directly contradicting v2's retraction of "invariant" and Table 1's finding that holder-only edits add zero points.
   - **Table 1** lists `Arm-only err. (A)` as `127` for Llama-3.1-8B while `Fixed arm / tgt` is `141 / 0`; the caption should clarify that the 141 includes the 14 mixed structural/arm errors repaired once $R_{\text{spat}}$ is active, and should note that `Hold+Clamp` equals `Hold` on all backbones.
   - **Table 2** still does not define `Flip sens.` (or `"spatial flip sensitivity 0.09"` in line 203).
   - **Appendix Table 10** caption defines a dagger `†` that never appears in the table, and states stars appear on the left panel where none are shown.
   - **Section 4.6** still asserts `K >= 4` decoded ticks (0.32 s) to amortize 0.25 s Muse-30B queries without clarifying that Muse-30B produces high-level symbolic plans spanning multi-second primitives, whereas Table 4 evaluates a separate 27-D continuous actor at 80 ms ticks.
   - **Minor formatting:** References [25, 35] have awkward line breaks around $\pi_0$ / $\pi_{0.5}$, and [39] has `H. ang Gao`.

### Soundness, Presentation, and Contribution
- **Soundness (improved to 3/4):** The new ablation, convention audit, falsification controls, 12-repeat replication, and StressBench study make the empirical claims much better supported. Only the Table 5 `1.0x` Twin-vs-Oracle discrepancy and Table 3 confounding keep it below 4/4.
- **Presentation (improved to 3/4):** Scope, limitations, and positioning (Appendix Table 6) are now clear and honest, and the 8-page main body is well-paced. Minor leftover v1 artifacts (Figure 2a, Table 10 caption, undefined `Flip sens.`) remain easy fixes.
- **Contribution (2/4):** With the overclaims stripped away, the positive algorithmic novelty is modest (none of $R_{\text{hold}}$, `two_level` ES, the LLM prior, or uncalibrated twin foresight provides a strong positive algorithmic advance, and the symbolic and low-level suites remain decoupled in simulation). The real contribution is a clean, honest set of *diagnostic protocols and falsification lessons*—genuinely useful to the community, though modest in scope for CoRL.

---

## 3. Concrete prioritized revisions (3-5 items)

1. **Explain the Table 5 `1.0x` Twin vs. Oracle discrepancy and `0.55x > 1.0x` SR jump (Priority 1 — Soundness):** Verify and state in Section 4.5 / Table 5 caption why `Twin` (1.0x) and `Oracle` (true 1.0x) differ on the `1.0x` rows (e.g., stochasticity/unshared RNG or another dynamics parameter), add a brief note on multiplicity across the 3 mismatch delays (where `p2 = 0.012, 0.0078` survive Holm–Bonferroni), and explain in one sentence why `0.55x` friction yields higher SR than `1.0x`.
2. **State the null result on hierarchy in Table 3 and reconcile `75.0%` in Section 4.4 (Priority 2 — Soundness):** Explicitly note in Section 4.4 that `two_level` does not outperform `flat` in the 12-repeat replication and that `three_level + fixed z offset` confounds hierarchy with the 2 mm shift (cross-referencing the pilot's `three_level`-alone and fixed-offset controls). Add a short clause explaining what run/seed pool produced the `75.0% -> 81.25%` verification-run baseline on line 216.
3. **Fix leftover v1 figure/table labels and missing definitions (Priority 3 — Presentation):**
   - Retitle Appendix Figure 2(a) to remove `"Invariant"` and `"holder/arm"` (e.g., `"Post-hoc spatial convention rule repairs arm errors"`).
   - Define `Flip sens.` in Table 2's caption (and spatial flip sensitivity in Section 4.3).
   - Clarify in Table 1's caption that `Hold+Clamp` equals `Hold` and that `Fixed arm` includes mixed structural/arm errors repaired when $R_{\text{spat}}$ is enabled.
   - Remove the unused `†` (and left-panel `*`) from Appendix Table 10's caption, and add an `n` column (`6` for photos, `4` for videos) to Appendix Table 14 so the 34 runs are immediately transparent.
4. **Decouple the RQ4–RQ5 latency amortization phrasing and polish minor LaTeX details (Priority 4 — Clarity):** In Section 4.6, state clearly that Muse-30B symbolic plan amortization (one plan per multi-second skill sequence) is complementary to—rather than directly executed inside—the continuous-actor 80 ms chunking benchmark of Section 4.5. Add a two-sentence summary of the 8 semantic categories in Section 3.3, and fix the BibTeX formatting in [25], [35], and [39].

---

## 4. Scores for revised v2

Soundness: 3/4
Presentation: 3/4
Contribution: 2/4
Overall: 4/6
Confidence: 4/5
