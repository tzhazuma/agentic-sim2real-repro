## 1. Summary of the Paper

This paper proposes a Real2Sim2Real (R2S2R) framework for dual-arm tabletop manipulation (dual-PiPER in MuJoCo) organized around an explicit symbolic skill contract, verifier-gated evolution, and a latency-aware execution bridge. The system combines four main components: (1) a tabletop Real2Sim pipeline using ArUco homography, color/motion CV, and optional LLM semantic refinement to generate MuJoCo MJCF scenes from photos or videos; (2) a compact 25-structural-token implicit-pick skill grammar paired with a deterministic physical-invariant rule operator $R(s, x)$ that enforces holder-chain consistency, spatial default arm selection ($o_x < 0$), and coordinate clamping; (3) two verifier-gated evolution loops—discrete frozen-weight harness search on disjoint Search/Check pools and train-only tournament evolutionary strategies (ES) over hierarchical Skill-FSM or MLP policies; and (4) a digital-twin foresight chunking bridge linked to empirical LLM serving/reasoning-effort latency benchmarks. In controlled diagnostics, the rule operator lifts held-out symbolic accuracy on non-saturated backbones from 50.0–55.7% to 94.0–100.0% without teaching untrained skills (Exam C stays 0% on SFT0), while counterfactual handoff flip tests expose severe directional priors (94% L→R vs. 0% R→L) that balanced minimal pairs eliminate directionally but not spatially. In a 128-episode MuJoCo latency-injection benchmark, reactive control collapses at 0.24 s delay (0–1.6% SR) while chunking retains 51.6–55.5%, with twin-foresight significantly outperforming stale-observation chunking at 0.80 s (20.3% vs. 12.5%, McNemar $p = 0.031$). All policy results are restricted to simulation and synthetic symbolic exams; real-robot deployment stops at read-only SSH preflight and a gated dry-run.

---

## 2. Strengths

1. **Unusually transparent reporting of negative results and scope boundaries.** The authors candidly report where their components fail or provide limited benefit rather than burying them: Exam C remains at 0% across all five SFT0 backbones with rules enabled (Table 1, Fig. 3); balanced minimal pairs leave spatial arm grounding weak (0.09 flip sensitivity, Table 2); the training-LLM prior applies nearly the same tiny grasp-height shift ($0.048 \to 0.046$ m) across all 24 calls and is honestly interpreted as warm-start stabilization rather than LLM intelligence (Section 4.4); and single-view color-CV Real2Sim over-detects clutter (blue boxes, tools, cups) as blocks without LLM text refinement removing them (Section 4.7, Fig. 6).
2. **Illuminating counterfactual shortcut diagnosis (RQ2, Table 2, Fig. 4).** Beyond aggregate accuracy, the 200-pair handoff flip evaluation cleanly dissects fine-tuning failure modes: SFT0 collapses to a one-sided prior (94% L→R, 0% R→L), naive counterfactual SFT (`CorrSFT`) and `AnchorCPD` over-correct to the opposite bias (13%/83% and 14%/86%), and only balanced minimal pairs (`MP_MinPair`) restore symmetric 100%/100% directional accuracy while still exposing a residual spatial-grounding deficit (57% Pick L|left, 52% Pick R|right). This is a concrete, actionable diagnostic for language-conditioned manipulation.
3. **Practical systems-level link between LLM serving budgets and closed-loop control (RQ4–RQ5, Table 4, Table 8).** Grounding inference-engine throughput and reasoning-effort measurements (e.g., Muse-30B on Basalt NVFP4 with `low` effort at 273 tok/s and 0.20–0.32 s planning vs. `xhigh` at 5.2–10.6 s and 58.3% repair truncation) directly against a 128-episode paired latency-injection study concretely explains why low-effort multi-tick symbolic plans and asynchronous chunking are necessary for real-time feasibility.
4. **Methodological discipline on evaluation leakage (RQ1, RQ3).** Using disjoint Search/Check/Exam splits for harness search and demonstrating empirically that naive train-score selection overfits (train SR 1.00 while held-out SR drops from 68.75% to 56.25%, Section 4.4) before enforcing a train-only 24-seed selection tournament isolated from held-out seeds is good experimental hygiene.

---

## 3. Weaknesses

### 1. Limited novelty, fragmented scope, and weak positioning against contemporaneous work
The manuscript stitches together five loosely connected subsystems (basic ArUco+color CV Real2Sim, a 25-token DSL with a 3-rule post-processor, LoRA SFT/distillation, 8-parameter ES on a hand-crafted Skill-FSM, and latency-injected chunking + LLM serving benchmarks) that read more like an engineering platform report (Fig. 7) than a cohesive scientific advance. Against the cited contemporaneous literature, the contribution is substantially narrower:
- **Vs. RoboEvo2 [7], FastHarness [43], DynaHarness [45], Physical RSI [10]:** Whereas RoboEvo2 co-evolves code/ICL/policy harnesses on standard VLA benchmarks, this paper's "Verifier-Gated Harness-RSI" searches over a tiny hand-coded space of 9 discrete toggle combinations (Table 5) and "converges in three accepted edits (turning rule normalization on)" (line 193). Framing a 3-step greedy toggle over 9 presets as recursive self-improvement (RSI) significantly overstates the algorithmic contribution.
- **Vs. RTC [11], TTRTC [48], VLASH [12]:** Future-state-aware asynchronous chunking is already established by VLASH, and real-time chunking by RTC/TTRTC. The paper's "digital-twin foresight chunking" simply forward-steps the MuJoCo simulator to obtain a predicted future state and is not compared against RTC/VLASH-style conditioning or inpainting baselines.
- **Vs. ACDC [18], Agentic Real2Sim [6], RoboExpand [8]:** The paper's Real2Sim module (ArUco homography + color-blob detection + text-only LLM relabeling) is rudimentary and fails on cluttered tabletops (Fig. 6), falling far short of modern VLM/physics-aware scene reconstruction.
- **Vs. LIBERO-Plus [9]:** Language shortcut diagnosis in manipulation is already documented on standard benchmarks; here it is studied only on a custom synthetic grammar.

### 2. Soundness of the physical-invariant rule contract $R(s, x)$: dataset-specific hardcoding and task-oracle leakage
The headline result in Table 1 (lifting Exam A from 50.0–55.7% to 94.0–100.0%) relies heavily on rule (ii): *"spatial default arm: without handoff, both arms are set from the input object coordinate $o_x$ in $x$ (L if $o_x < 0$, else R)"* (lines 110–111).
- **Trivial / dataset-specific hardcoding:** In general bimanual manipulation, arm selection is *not* a physical invariant of $\text{sign}(o_x)$—it depends on reachability, workspace overlap, obstacles, grasp orientation, and destination pose (e.g., an object at $o_x = -0.02$ m placed at $x = +0.30$ m). Hardcoding `L if o_x < 0 else R` encodes the exact synthetic data-generation rule of the authors' tabletop exam rather than a general physical law.
- **Prompt-label / oracle leakage:** Although $R$ does not read ground-truth output strings $y^*$, it hardcodes the deterministic labeling function for arm identity directly from the structured coordinates in prompt $x$. If `<ARM>` is a deterministic function of $o_x$ (no handoff) or `<HANDOFF_L/R>` (with handoff), it is unclear why the LLM predicts `<ARM>` at all rather than removing redundant arm tokens from the grammar.
- **Unexplained cross-backbone anomaly:** In Table 1, `Gemma-4-12B` SFT0+Rule improves by only +0.6 pp on Exam A (`55.7 -> 56.3`) and +0.4 pp on Exam B (`60.3 -> 60.7`), in stark contrast to Llama/Qwen (+42 to +48 pp). This anomaly is never analyzed, yet it strongly suggests that $R$ only fixes a narrow subset of errors specific to certain fine-tuned models' failure modes.

### 3. Severe evaluation scope and validity gaps (no real robot, no standard benchmarks, no end-to-end integration)
- **Zero real-robot execution:** Despite the title claiming *"Latency-Aware Real2Sim2Real"*, no physical robot motion is executed—verification stops at read-only SSH preflight and a 20-step dry-run (Section 4.1, 4.7). Without physical rollouts, sim-to-real transfer (contact dynamics, perception/calibration error, real latency jitter, force-gate behavior under real noise) is completely unvalidated.
- **No standard manipulation benchmarks:** All policy evaluations occur on a single custom MuJoCo task ("manipulate a block into a basket") and custom synthetic exams (Exams A/B/C), with no LIBERO, LIBERO-Plus, RoboTwin 2.0, or CALVIN results.
- **Disconnected subsystems (no end-to-end evaluation):** The symbolic-skill LLM + rule contract (RQ1–RQ2) is evaluated only on text semantic accuracy, while low-level Skill-FSM/MLP RSI and latency injection (RQ3–RQ4) are evaluated in MuJoCo without the LLM planner, and Real2Sim scenes (RQ6) are never used to train or evaluate policies. The "closed loop" in Figure 1 is never quantitatively evaluated end-to-end.
- **Oracle-model assumption in RQ4:** In the latency-injection benchmark (Section 3.6, 4.5), digital-twin foresight forward-predicts the future state using the MuJoCo twin. If the twin has *identical* dynamics and zero model mismatch relative to the evaluation environment, twin foresight acts as an unrealistic perfect-model oracle. Even under this favorable condition, twin foresight only significantly beats stale chunking at 0.80 s ($p = 0.031$), and shows **no significant gain at 0.24 s** ($p = 0.55$)—which is the exact latency regime (0.20–0.32 s) where the paper's recommended Basalt-low engine actually operates!
- **Real2Sim fidelity failure:** On 10 real lab inputs, ArUco succeeds in only 4/6 photos (67%) and 1/4 videos (25%), and clutter causes severe false positives (Fig. 6).

### 4. Underpowered RSI ablations, strawman MLP baseline, near-constant LLM priors, and over-interpreted non-significant trends
- **Small sample sizes and non-significant results (Table 3, Table 7):** The hierarchy/LLM-prior ablation uses only 6 run seeds and 16 held-out seeds ($G=6$, pop. 8). On medium difficulty, `two_level` vs. `flat` (+9.38 pp) is **not statistically significant** ($p_{\text{McN}} = 0.0784$, $p_{\text{perm}} = 0.250$), and `three_level` performs *worse* than `flat` (-2.08 pp). On hard difficulty, `two_level` ($p_{\text{McN}} = 0.289$), `three_level` ($p_{\text{McN}} = 1.000$), and `two_level + LLM` ($p_{\text{McN}} = 1.000$) show no significant gain. The sole $p < 0.05$ entry (`three_level + LLM` on hard, $p_{\text{perm}} = 0.031$) corresponds to a difference of exactly 1 out of 16 seeds (37.5% vs. 31.25%) repeated identically across 6 runs, with pooled McNemar $p = 0.1094$, and is driven by a near-constant LLM prior patch ($0.048 \to 0.046$ m). Discussing these underpowered results as evidence for hierarchical modulation and LLM-guided RSI overreaches the data.
- **Unfair MLP baseline (Table 3 right):** Running cold-start zero-order ES on 533–1,061 MLP weights with a budget of $6 \times 8 = 48$ evaluations against a hand-engineered, warm-started 8-parameter Skill-FSM is a strawman comparison. Getting 0–1.6% SR proves only that 48-eval black-box ES cannot train a 1,061-parameter neural network from scratch—not that Skill-FSM is superior to learned policies.

### 5. Statistical reporting inconsistencies and unexplained discrepancies
- **Invalid independence assumption in pooled McNemar tests:** Appendix C.1 states that exact McNemar tests pool $6 \times 16 = 96$ paired held-out outcomes across 6 runs on the *exact same* 16 fixed seeds. Because outcomes on the same seed are correlated across runs, pooling violates McNemar's independence assumption (which the authors partially acknowledge on line 229, yet still report as primary tests in Tables 3 and 7).
- **Unexplained numerical mismatches across tables/text:**
  - *Llama-3.1-8B SFT0*: Table 1 and Table 6 report Exam A/B = `53.0 / 54.0` (and `+Rule = 100.0 / 82.7`), whereas Section 4.2 (line 193–195) and Table 5 report `52.33 / 51.67` (and `+Rule = 99.67 / 84.67`). This discrepancy is never explained.
  - *Medium pre-RSI baseline*: Reported as `68.8%` in Table 3, `68.75%` on line 219, and `75.0%` on line 221 ("verification runs improved held-out SR from 75.0% to 81.25%"), while Table 3 right panel reports `64.1 ± 12.9` for `Skill-FSM flat` on $n=4$ runs vs. `66.7 ± 10.9` on $n=6$ runs.
- **Inconsistent significance notation and missing statistics:** Table 3 right uses `*` for $p < 0.05$, Table 3 left omits markers entirely, Table 4 omits all confidence intervals and p-values for 0.48 s, 1.20 s, and Bursty, and Figure 2 has no error bars.
- **Unreferenced Appendix Table 10:** Table 10 (vision-conditioned low-level policies with cryptic labels like `seed0_E_r3`, `pi0_noiseFT_1.5x`, and missing `-` entries) is never mentioned anywhere in the main text or appendix.

### 6. Clarity, missing core method details, and main-text vs. appendix imbalance
A reviewer cannot understand or reproduce the core methods from the 8-page main text alone:
- **Missing definitions:** Exams A, B, and C have no concrete prompt/output examples or category definitions; the five counterfactual training regimes (`CorrSFT`, `MP_MinPair`, `AnchorCPD`, `R3Mix_SFT`) are named without dataset sizes, loss functions, or construction rules; the Real2Sim pipeline has no method subsection; the MuJoCo task, 27-D observation space, 5-D MLP action space, reward function, and medium/hard difficulty definitions are omitted; the twin-foresight state-prediction mechanism and latency estimator $\hat{L}$ are not formalized; and Table 8's "E/M/H" tiers, "12 repair queries", `149 Basalt`, and unused caption legend `Desk. = 5090desktop` are unexplained.
- **Presentation polish:** Core quantitative tables (Tables 5–9) and figures (Figs. 3–7) are pushed into the appendix while the main text relies heavily on prose summaries. Also, the LaTeX footer states "Submitted to the 10th Conference on Robot Learning (CoRL 2026)" (needs updating if submitting to CoRL 2027).

---

## 4. Questions for the Authors

1. **Rule contract generality vs. exam-oracle encoding:** In Section 3.2, rule (ii) sets both arms to `L if o_x < 0 else R` whenever no handoff token is present. How does this behave when an object near the table midline ($o_x < 0$) must be placed on the opposite side, or when obstacles/kinematics dictate using the other arm? Furthermore, why did `Gemma-4-12B` SFT0+Rule gain only +0.6% on Exam A in Table 1 while Llama and Qwen gained +42–48%?
2. **Dynamics mismatch in twin-foresight (RQ4):** In Section 3.6 and Table 4, does the digital twin used for foresight prediction share *exact* physics parameters with the evaluation simulator, or is there modeled sim-to-real dynamics/observation noise? How does twin-foresight perform relative to stale-observation chunking when twin friction, mass, or object pose is perturbed?
3. **End-to-end integration:** Have you evaluated the full closed loop—where the symbolic LLM + rule contract generates multi-step plans that are decoded and executed by the evolved Skill-FSM inside MuJoCo (ideally on reconstructed Real2Sim scenes)—and if so, what is the end-to-end task success rate?
4. **Numerical and statistical discrepancies:** Why do Llama-3.1-8B SFT0 Exam A/B numbers differ between Table 1/6 (`53.0/54.0 -> 100.0/82.7`) and Line 193/Table 5 (`52.33/51.67 -> 99.67/84.67`), and why does the medium baseline differ between Table 3 (`68.8%`) and line 221 (`75.0%`)? Also, what is Appendix Table 10, which is never referenced in the text?
5. **Fairness of the MLP comparison:** In Table 3 (right), why was the 533–1,061-parameter MLP evaluated with cold-start ES over only 48 rollouts ($G=6$, pop. 8) rather than behavioral-cloning (BC) initialization or a standard RL/IL baseline?
6. **Counterfactual training details:** What are the exact training set sizes, pair-balancing ratios, and objective functions for `CorrSFT`, `MP_MinPair`, `AnchorCPD`, and `R3Mix_SFT`? Why did `MP_MinPair` fail to improve spatial arm sensitivity (0.09) despite achieving 100% directional flip accuracy?

---

## 5. Most Impactful Revisions (Ranked Top 6)

Below are the six highest-leverage revisions, clearly separating **must-do experiments before submission** from **writing/analysis fixes**, along with realistic hardware expectations.

1. **[MUST-DO EXPERIMENT] Evaluate end-to-end closed-loop execution + standard benchmark (e.g., LIBERO-Plus or RoboTwin 2.0) in simulation.**
   - *Action:* Connect the symbolic LLM + invariant contract directly to the low-level MuJoCo controller on multi-step tabletop tasks (including handoffs and reconstructed scenes), and port at least the counterfactual shortcut + rule-contract or latency-chunking study to one established benchmark (e.g., RoboTwin 2.0 dual-arm tasks or LIBERO-Plus language-perturbed tasks).
   - *Satisfying evidence:* End-to-end physics rollout SR (with and without $R$, and across `SFT0` vs. `MP_MinPair`) showing that symbolic accuracy gains actually translate into physical task success, plus benchmark numbers situating the method relative to prior work.
   - *Realism:* Fully feasible in simulation within a standard revision cycle (weeks, no hardware required).

2. **[MUST-DO EXPERIMENT] Stress-test twin-foresight under dynamics/perception mismatch and add an RTC/VLASH-style baseline (RQ4).**
   - *Action:* Inject realistic sim-to-real perturbations (e.g., object pose noise, mass/friction mismatch, unmodeled contact perturbations) between the "twin" and the evaluation plant in the 128-episode latency benchmark, and compare against a kinematic extrapolation or RTC/VLASH-style conditioning baseline.
   - *Satisfying evidence:* A degradation curve showing where twin-foresight still beats stale chunking and kinematic extrapolation under imperfect twin models, plus exact p-values and 95% CIs across all latency cells (0.24 s–1.20 s, Bursty).
   - *Realism:* Straightforward simulation experiment (days).

3. **[MUST-DO EXPERIMENT] Replace the strawman MLP baseline and properly power the RSI ablation (RQ3).**
   - *Action:* Either (a) warm-start the MLP via BC before ES (or compare against PPO/SAC/BC) and scale the RSI ablation to $\ge 15$–20 run seeds and $\ge 50$ held-out seeds with proper hierarchical/paired bootstrap or repeat-level tests (no pooled McNemar on repeated seeds), OR (b) drop the weak MLP and LLM-prior claims entirely if they cannot be powered to show a real effect beyond a constant $0.048 \to 0.046$ m offset.
   - *Satisfying evidence:* Statistically valid, adequately powered comparisons where claimed advantages hold at $p < 0.05$ under valid non-pooled tests, or clean removal of underpowered claims.
   - *Realism:* Feasible in simulation (each RSI run takes ~1–2.5 minutes per Table 7, so 20 seeds is a few hours of compute).

4. **[MUST-DO EXPERIMENT / ANALYSIS] Generalize or rigorously ablate the spatial arm rule ($o_x < 0$) and explain the Gemma-4-12B anomaly (RQ1).**
   - *Action:* Separate the gains of holder-chain consistency, coordinate clamping, and the `o_x < 0` spatial default rule in an ablation table; test cases where `o_x < 0` is *wrong* (e.g., midline cross-reach or obstacle-constrained grasps) so the rule is kinematics/reachability-grounded rather than a sign heuristic; and break down Gemma-4-12B's error types.
   - *Satisfying evidence:* A component-wise rule ablation showing how much of the +45% jump comes from holder-chain physics vs. the `o_x < 0` heuristic, and a reachability-based check that does not leak synthetic dataset conventions.
   - *Realism:* Fast offline evaluation on saved model outputs plus targeted test cases (days).

5. **[WRITING / FRAMING FIX] Reframe scope honestly away from "Real2Sim2Real" and "RSI" overclaims, and unify the paper's narrative.**
   - *Action:* Either narrow the title and claims to what is actually validated—e.g., *Symbolic Skill Contracts, Counterfactual Diagnostics, and Latency-Aware Simulation Control* (treating the Real2Sim studio and dry-run packaging as a system prototype rather than a validated Real2Sim2Real transfer method)—and stop calling a 9-config discrete toggle search "Harness-RSI."
   - *Satisfying evidence:* Claims tightly aligned with simulation evidence, zero overclaiming on "2Real" or "RSI", and clear positioning against RoboEvo2, VLASH, and LIBERO-Plus.
   - *Realism:* Pure writing/framing revision; note that **full physical dual-arm Real2Sim2Real hardware validation across cluttered scenes** (while the gold standard for CoRL) **cannot realistically be expected** in a short revision without months of hardware calibration, perception upgrades (replacing color blobs with VLM/3D segmentation), and safety-certified real-world trials. If the authors want to keep "Real2Sim2Real" in the title for CoRL, real-robot rollouts would be required; otherwise, reframing as a simulation/systems diagnostic paper is the realistic path.

6. **[WRITING / PRESENTATION FIX] Complete missing method details in the main text and fix all statistical/table inconsistencies.**
   - *Action:* Add concise main-text subsections/boxes showing (a) concrete Exam A/B/C examples and error cases, (b) exact `CorrSFT`/`MP_MinPair`/`AnchorCPD`/`R3Mix_SFT` training setups, (c) MuJoCo task/obs/action/difficulty definitions, and (d) the Real2Sim and foresight algorithms. Reconcile the Llama-3.1-8B SFT0 mismatch (Table 1 vs. Table 5) and medium baseline mismatch (68.8% vs. 75.0%), remove or properly integrate Appendix Table 10, add error bars to Fig. 2, fix Table 8's caption/labels, and update the CoRL 2026 footer.
   - *Satisfying evidence:* A self-contained 8-page main text with zero unexplained discrepancies or dangling tables.
   - *Realism:* Pure writing/editing work (days).

---

## 6. Scores

- Soundness: 2 / 4
- Presentation: 2 / 4
- Contribution: 2 / 4
- Overall Recommendation: 2 / 6
- Reviewer Confidence: 4 / 5
