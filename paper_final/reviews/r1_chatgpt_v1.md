# CoRL 2027 Review

**Paper:** Explicit Symbolic Skill Contracts and Verifier-Gated Evolution for Latency-Aware Real2Sim2Real

## 1. Summary of the Paper

The paper presents a manipulation framework combining scene reconstruction, symbolic skill generation, deterministic plan correction, evolutionary policy optimization, and latency-aware execution. Its central mechanism is a symbolic contract that enforces holder consistency, selects grasping arms from object coordinates, and constrains placement coordinates using predefined bounds. Experiments on five language-model backbones demonstrate substantial improvements on selected symbolic evaluation suites, while counterfactual experiments identify directional biases that balanced minimal-pair training substantially reduces. Additional MuJoCo experiments investigate evolutionary policy selection, hierarchical parameterizations, and digital-twin foresight for compensating inference latency. The authors also benchmark LLM serving configurations and demonstrate software deployment infrastructure, although physical robot execution and real-world transfer remain unverified.

## 2. Strengths

1. **The counterfactual shortcut analysis is informative.** Table 2 provides considerably more insight than aggregate semantic accuracy alone. The progression from SFT0’s 94%/0% directional accuracy through CorrSFT’s 13%/83% overcorrection to MP_MinPair’s 100%/100% recovery demonstrates a concrete failure mode and an effective intervention. The residual spatial grounding problem is particularly interesting because it distinguishes directional instruction following from coordinate-dependent reasoning.

2. **The paper investigates the boundaries of deterministic correction.** The cross-backbone experiments in Table 1 and the component ablations in Table 5 establish that post-processing can substantially improve certain existing capabilities without additional inference calls. The consistently zero Exam C performance of rule-augmented SFT0 models is a useful negative result that limits the interpretation of these improvements.

3. **The latency experiment includes a meaningful controlled comparison.** The stale-observation and foresight chunking strategies share query schedules, horizons, and safety mechanisms across 128 paired episodes per condition. This design helps isolate the incremental value of future-state prediction. The substantial degradation of reactive control under injected latency also motivates the practical importance of temporally extended actions.

4. **The separation of optimization and evaluation pools is methodologically valuable.** The Search/Check/Exam separation and independent champion-selection tournament are sensible safeguards against direct optimization on evaluation data. Appendix C provides useful information about seed allocation, mutation budgets, and selection procedures.

5. **The authors report several unfavorable results transparently.** These include forgetting following teacher distillation, failed cold-start MLP optimization, nearly constant LLM-generated parameter patches, clutter-induced reconstruction errors, and the absence of physical robot execution. This transparency makes it easier to assess the actual maturity of the system.

## 3. Weaknesses

### W1. Limited algorithmic novelty relative to contemporaneous work

The principal contribution appears to be an engineering integration accompanied by controlled diagnostic experiments. The manuscript does not yet establish a sufficiently distinctive methodological advance.

Based on the descriptions and references supplied in the manuscript, the overlap is substantial.

| Related work | Assessment of differentiation |
|---|---|
| **RoboEvo2 [7]** | Already studies harness–policy co-evolution on established robotics benchmarks. The proposed search space is substantially narrower, and the interaction between the two evolution loops is weakly demonstrated. |
| **FastHarness [43]** | Addresses inference efficiency through review scheduling. Skill-level amortization is complementary, but the paper provides no evidence of a superior quality–latency trade-off under comparable budgets. |
| **Physical RSI [10]** | Supplies a taxonomy for self-improvement. Classifying the proposed optimization loops as L2–L3 provides context but contributes little methodological novelty. |
| **RTC/VLASH [11, 12]** | Already address asynchronous execution and future-state-aware inference. In particular, the conceptual overlap with VLASH requires a substantially more precise technical distinction. |
| **ACDC [18], Agentic Real2Sim [6], RoboExpand [8]** | Establish closely related reconstruction and simulation-generation objectives. The proposed tabletop abstraction has practical engineering value, but its fidelity and downstream utility remain insufficiently characterized. |
| **LIBERO-Plus [9]** | Motivates language robustness diagnostics. The paper’s controlled minimal-pair analysis is promising, although its generality beyond the authors’ generated templates is unknown. |

The harness contains at most \(3 \times 2 \times 2 \times 2 = 24\) nominal configurations. Table 5 suggests that virtually all improvement comes from enabling a predefined rule operator. Three accepted search edits do not establish that evolution discovers meaningful physical knowledge.

The strongest potentially original contribution is the empirical decomposition of language shortcuts, symbolic correction, and residual grounding errors. I would encourage the authors to center the paper around this finding.

### W2. The central physical-invariant contract conflates logical consistency with dataset-specific conventions

Holder-chain consistency is a legitimate structural constraint under the assumed two-arm manipulation model. However, the rule assigning the left arm whenever \(o_x<0\) and the right arm otherwise is a hand-coded spatial heuristic.

A robot may legitimately use the opposite arm because of reachability, obstacles, existing grasp state, explicit task instructions, or asymmetric manipulator capabilities. Similarly, coordinate clamping guarantees membership in a predefined bounding box without guaranteeing collision-free motion, inverse-kinematic feasibility, or preservation of the intended placement.

The claim of zero ground-truth access also requires greater precision. Reading object coordinates from the input is legitimate when those coordinates are available at deployment. However, if the evaluation generator assigns the correct arm using exactly the same sign convention, the post-processor effectively reproduces the evaluated label-generation function.

This would constitute a benchmark shortcut or implicit label leakage through the task specification, even if no ground-truth annotation file is directly accessed. The manuscript does not establish whether this is occurring.

Furthermore, the handoff rule assumes that the predicted handoff direction is correct and that the predicted grasp arm is wrong whenever they conflict. The authors provide no justification for this asymmetric repair decision.

### W3. The cross-backbone transfer claim is overstated

The abstract and Section 4.2 claim that non-saturated backbones improve from 50.0–55.7% to 94.0–100.0% on Exam A. Table 1 directly contradicts this characterization.

| SFT0 backbone | Alone | With rule | Improvement |
|---|---:|---:|---:|
| Llama-3.1-8B | 53.0% | 100.0% | +47.0 pp |
| Qwen3.5-4B | 51.7% | 94.0% | +42.3 pp |
| Qwen3.5-9B | 50.0% | 98.0% | +48.0 pp |
| Gemma-4-E4B | 98.7% | 98.7% | 0.0 pp |
| Gemma-4-12B | 55.7% | 56.3% | +0.6 pp |

Gemma-4-12B is clearly unsaturated and receives almost no benefit. This is especially important because it demonstrates that the rule’s effectiveness depends on the underlying error distribution.

The assertion that the saturated Gemma model confirms that the rule injects physical consistency is also logically unsupported. A ceiling effect cannot establish the absence of label shortcuts.

The paper needs an error decomposition showing which tokens were initially incorrect, which errors were repaired, which correct predictions were damaged, and how these patterns vary across architectures.

### W4. The evaluation does not establish an effective Real2Sim2Real system

The title and Figure 1 emphasize a closed-loop Real2Sim2Real framework, while the experimental evidence consists primarily of separate component evaluations.

- Symbolic reasoning is evaluated on custom Exams A/B/C.
- Low-level policy optimization is evaluated on a custom MuJoCo block-to-basket task.
- Reconstruction is evaluated using ten real media inputs.
- Deployment verification stops at SSH preflight and a 20-step dry-run.
- No physical manipulation, real-world success rate, or feedback-driven adaptation is demonstrated.

The reconstruction results are particularly concerning. ArUco calibration succeeds on only four of six photographs and one of four videos. Figure 6 documents false-positive objects on the cluttered workbench, and semantic refinement fails to remove them. A 100% MJCF loading rate measures software compatibility, providing little evidence about geometric or physical fidelity.

There is also no convincing end-to-end experiment demonstrating that improvements in symbolic semantic accuracy translate into successful physical rollouts using reconstructed scenes. Appendix Table 10 introduces additional vision-conditioned results, but its heterogeneous checkpoints and missing experimental descriptions prevent a controlled interpretation.

A simulation-only contribution could be appropriate for CoRL. The present manuscript requires stronger evidence connecting its components and substantially narrower claims about real-world deployment.

### W5. The latency results primarily establish the benefit of chunking, with weaker evidence for digital-twin foresight

At 0.24 s latency, stale-observation chunking already achieves 51.6% success compared with 55.5% for foresight chunking. The incremental improvement is 3.9 percentage points, with \(p=0.55\).

At 0.80 s, the reported improvement from 12.5% to 20.3% is more encouraging, but it represents ten additional successes among 128 episodes. The nominal McNemar \(p=0.031\) deserves qualification given the multiple latency conditions and outcome metrics examined.

Several essential implementation details are missing.

- Which policy generates the action chunks?
- How is future state predicted during an outstanding query?
- Does the predictor have access to privileged simulator state?
- Are the predictive and evaluation simulators identical?
- How is the latency estimate \(\hat L\) computed?
- What distribution defines the bursty latency process?

The absence of model-mismatch experiments is particularly consequential given the demonstrated Real2Sim reconstruction failures.

The serving measurements also remain disconnected from the control experiments. Dividing a 250 ms query by four execution ticks establishes an average computational budget. It does not guarantee that predictions arrive before their execution deadlines. Real latency distributions, queueing, prediction overhead, and deadline misses should be evaluated together.

### W6. The evolutionary policy experiments contain substantial confounds

The low-level policy comparison places a manually initialized eight-parameter Skill-FSM against randomly initialized MLPs containing 533 or 1,061 weights. With six generations and a population of eight, direct weight-space evolutionary optimization is severely disadvantaged.

The resulting 0–1.6% MLP success rates establish that these particular cold-start optimization configurations fail under the selected budget. They provide little evidence about the relative merits of symbolic and neural policy representations.

The hierarchy experiments also require stronger controls. The hierarchical genome maps ultimately produce the same exported low-level parameter vectors as the flat representation. Their benefits could arise from altered mutation distributions, redundant parameterization, or search-space smoothing. The three-level representation averages prototype embeddings, making its modulation invariant to permutations of the four phase tokens. This raises questions about whether it represents meaningful temporal hierarchy.

Finally, the training LLM repeatedly proposes essentially the same 2 mm grasp-height adjustment. A deterministic initialization at 0.046 m is an essential baseline. Without it, any claimed contribution from adaptive LLM guidance remains unsubstantiated.

The isolated tournament is sensible, but comparing isolated and unguarded runs with different starting success rates does not establish the conclusion that isolated selection prevents overfitting.

### W7. Statistical reporting is inconsistent and sometimes overinterpreted

The six-repeat, sixteen-held-out-seed design provides limited evidence for generalization across training randomness and task instances.

Several issues require attention.

- **Dependence between observations.** Appendix C pools 96 outcomes for McNemar testing despite evaluating six trained policies on the same sixteen environments. These outcomes are potentially correlated through both training runs and environment seeds.
- **Different inferential targets.** The hard-task improvement has repeat-level permutation \(p=0.031\) and pooled McNemar \(p=0.1094\). These results can coexist because the tests operate on different units. With six repeats, \(2/2^6=0.03125\) is the smallest attainable two-sided sign-flip significance level. The observed gain corresponds to one additional success per sixteen evaluation episodes in each repeat.
- **Non-significant trends.** The medium-task two-level improvement has \(p=0.0784\) and \(p=0.250\). It is reasonable to report the estimated improvement as exploratory, but the evidence does not establish a reliable hierarchy advantage.
- **Multiple comparisons.** Numerous hierarchy, prior, latency, and metric comparisons are examined without an explicitly designated primary endpoint or multiplicity adjustment.
- **Baseline discrepancies.** Table 1 reports Llama SFT0 Exam A/B scores of 53.0%/54.0%, whereas Table 5 reports 52.33%/51.67%. The corresponding rule-augmented results also differ. Section 4.4 reports medium baselines of both 68.75% and 75.0%. The manuscript needs to identify the experimental conditions responsible.
- **Significance notation.** Table 3 defines stars only for the right-panel McNemar comparisons. No corresponding dagger convention is defined in the supplied manuscript. The hierarchy results should clearly distinguish repeat-level and episode-level inference wherever significance markers are used.

There is also a numerical issue with the blanket MLP comparison claim of \(p<10^{-12}\). Assuming four runs with sixteen paired episodes each, 64.1% versus 1.6% corresponds to 41 versus one success. Even the most favorable exact McNemar contingency table gives \(2/2^{40}\approx1.82\times10^{-12}\). The stated bound therefore cannot apply to every individual comparison under the described procedure.

### W8. The presentation is overly broad and omits essential reproducibility details

The manuscript attempts to cover symbolic grammar design, harness search, counterfactual fine-tuning, teacher distillation, hierarchical optimization, neural policies, inference engines, reconstruction, deployment safety, and software interfaces within one conference paper.

This breadth substantially reduces methodological clarity.

- Figure 1 presents a completed feedback loop despite the absence of physical execution.
- Table 3 combines experiments with different sample sizes, comparison baselines, and statistical procedures.
- Figure 2 would benefit from uncertainty intervals and a direct visualization of the paired foresight advantage.
- Table 2 does not adequately define flip sensitivity or distinguish the handoff and spatial evaluation populations.
- Tables 8–10 introduce several experimental configurations whose provenance and relationship to the main claims are unclear.

The main text should define the semantic correctness evaluator, exam generation procedure, template separation, minimal-pair construction, controller observations and actions, reward function, difficulty distributions, and foresight algorithm. Several of these details remain unavailable even after reading the appendix.

The paper would benefit from replacing some platform-specific implementation details with pseudocode, concrete task examples, and a clearer account of the experimental dependencies.

## 4. Questions for the Authors

1. **How are ground-truth arm assignments generated?** What fraction of non-handoff evaluation examples have an arm label exactly determined by \(\operatorname{sign}(o_x)\)? How does the rule perform when an explicit instruction or reachability constraint requires the opposite arm?

2. **What did harness evolution actually discover?** Were any physical rules, thresholds, or repair priorities generated or modified during search, or did the search simply select among predefined configurations? What advantage does the selected configuration provide over enabling the rule immediately?

3. **Why does Gemma-4-12B receive almost no benefit despite its low baseline?** Can the authors provide per-backbone error categories and reconcile the different Llama SFT0 results in Tables 1, 5, and 6?

4. **How was ground-truth blindness maintained during teacher distillation?** In particular, how were unsuccessful SFT0 Playground predictions identified before teacher querying, and were hidden semantic labels involved in selecting those prompts?

5. **What information is available to the foresight predictor?** Does it receive exact simulator state and identical dynamics parameters? How does its performance change under inaccurate object poses, friction coefficients, actuator dynamics, and latency estimates?

6. **Do the symbolic and low-level improvements survive an integrated evaluation?** Can the authors report paired task success for raw LLM plans, rule-corrected plans, and oracle symbolic plans executed through the same controller? Can they also provide the paired outcome counts underlying the reported significance tests?

## 5. Most Impactful Revisions (Ranked Top 6)

### 1. Establish whether the invariant contract generalizes beyond benchmark conventions

**Priority — MUST add before submission. New experiments required.**

Independently ablate the following components.

- Holder-chain correction only.
- Spatial sign rule only.
- Coordinate clamping only.
- Complete rule operator.
- A deterministic arm-selection baseline without harness search.
- A reachability-aware or inverse-kinematics-based arm selector.

Construct counterexamples containing crossed-arm instructions, asymmetric workspaces, obstructed grasps, near-center objects, and coordinate perturbations.

**Satisfactory evidence:** Performance remains beneficial when the evaluated arm labels are determined independently of the sign heuristic. Report arm accuracy, full-plan accuracy, correction rates, harmful overrides, and execution feasibility separately.

This is the most important revision because it directly determines whether the central contribution represents transferable physical reasoning or exploitation of the evaluation convention.

### 2. Demonstrate end-to-end simulated execution and independent task generalization

**Priority — MUST add before submission. New experiments required.**

Execute predicted and corrected symbolic programs through the same motion decoder and physics controller. Compare raw predictions, corrected predictions, and oracle plans on matched initial conditions.

A small, carefully selected RoboTwin or LIBERO-Plus evaluation would strengthen the paper substantially. If porting the complete system is impractical, an independently constructed task suite with different generation rules and several manipulation families would still provide meaningful evidence.

**Satisfactory evidence:** A measurable improvement in actual simulated task success, accompanied by failure breakdowns showing how semantic corrections affect grasping, handoffs, placement, and execution failures. Include reconstructed scenes alongside manually specified reference scenes where feasible.

A full benchmark leaderboard evaluation is unnecessary for a focused mechanistic paper.

### 3. Validate the distinctive contribution of twin foresight

**Priority — MUST add before submission if latency-aware foresight remains a headline contribution. New experiments required.**

Compare stale chunking and twin foresight against a strong asynchronous execution baseline inspired by RTC/VLASH and a simpler state-extrapolation predictor.

Test realistic model mismatch and replay measured inference-latency traces from the serving experiments. Include the computational overhead of prediction.

**Satisfactory evidence:** Paired improvements with confidence intervals under realistic timing and imperfect dynamics, together with deadline-miss rates, prediction errors, and force-gate activation statistics. Establish where the extra cost of twin prediction is justified.

These experiments should be achievable using the existing simulation infrastructure.

### 4. Remove the confounds in policy evolution and LLM guidance

**Priority — Required to retain strong evolution claims. Targeted additional experiments.**

Run the following matched comparisons.

- Fixed 0.046 m grasp initialization versus LLM-generated initialization.
- Behavior-cloned or otherwise warm-started MLP versus warm-started Skill-FSM.
- Hierarchical search versus flat search with matched parameter perturbation magnitudes.
- Training-score selection versus isolated tournament selection using identical candidate archives.

Increase the number of training repeats and independently sampled evaluation environments where computationally feasible.

**Satisfactory evidence:** Improvements persist after matching initialization, candidate budgets, and evaluation conditions. If the deterministic patch performs equally well, report that finding and remove claims about intelligent LLM guidance.

If resources are limited, substantially reducing the scope of the policy-evolution section would be preferable to retaining unsupported comparisons.

### 5. Reanalyze statistical evidence and reconcile all reported numbers

**Priority — MUST fix before submission. Primarily existing-data analysis and writing.**

Designate primary comparisons, report paired contingency tables, and provide confidence intervals for effect sizes. Use inference procedures that account for shared evaluation environments and training repeats, such as a crossed bootstrap or an appropriately specified hierarchical model.

Reconcile all baseline differences and correct the abstract’s cross-backbone claim. Clearly identify exploratory findings, distinguish the two statistical tests, and standardize significance notation throughout the paper.

**Satisfactory evidence:** Every headline comparison can be reconstructed from reported counts, experimental identifiers, and a clearly specified statistical procedure. Conclusions remain appropriately qualified when accounting for dependence and multiple comparisons.

This revision should require little additional experimental infrastructure.

### 6. Refocus the manuscript and calibrate the Real2Sim2Real claims

**Priority — MUST fix in writing. Limited additional analysis recommended.**

A more defensible title would be:

> **Symbolic Skill Contracts for Diagnosing Language Shortcuts and Latency-Aware Manipulation in Simulation**

Reorganize the paper around the symbolic contract, counterfactual diagnosis, and latency-aware execution. Move platform management, deployment packaging, and secondary serving configurations into the appendix. Mark unexecuted hardware feedback paths explicitly in Figure 1.

For the existing ten real inputs, manually annotate task-relevant objects and report detection precision, recall, object-position error, and reconstruction failure categories wherever reference measurements are available.

**Satisfactory evidence:** The revised manuscript clearly separates demonstrated capabilities from proposed deployment functionality and provides enough algorithmic detail to reproduce the principal experiments.

**Hardware expectations:** I would not require months of new dual-arm hardware development, extensive real-world trials, or a complete autonomous Real2Sim2Real feedback system for a revision framed as a simulation and diagnostic study. Those experiments would become necessary to substantiate the current claims of real-world transfer and validated closed-loop deployment. A small physical pilot would strengthen the paper, but its absence alone would not determine my recommendation.

## 6. Scores

**Overall assessment — Reject.** The manuscript contains promising empirical observations, particularly the counterfactual shortcut diagnosis and the controlled latency experiments. However, the central invariant mechanism may reproduce a dataset-specific labeling convention, the evolution contribution is insufficiently isolated, and the reported experiments do not establish the integrated Real2Sim2Real claims. The statistical and reporting inconsistencies further reduce confidence in the smaller improvements. A focused revision addressing the first three experimental priorities could materially change my assessment.

Soundness: 2/4
Presentation: 2/4
Contribution: 2/4
Overall: 2/6
Confidence: 4/5