## 1. Cross-evaluation of peer R3 reviews and adequacy of fixes

Across the three R3 reviews of v4, the substantive technical criticisms were well-targeted and have been decisively resolved in v5, with one concrete table-header bug caught by MiniMax M4 still unfixed in the rendered appendix.

- **ChatGPT 6.3 Astra (strongest R3 catches — all resolved):**
  - *Table 10 mathematical impossibility:* Valid catch. v5 replaces the old asymmetric flip metric with true symmetric `HR<->HL` reversal (`Dir. rev.`), recomputed from a single 4-bit prediction log. Every row now satisfies $N_{\text{rev}} \le \min(N_{\text{HR}}, N_{\text{HL}})$, position-flip sensitivity is reported for all five regimes, and `R3Mix_SFT` is corrected to `80.0/38.0` in Table 10.
  - *Rep12 permutation parity & float-rounding bug:* Valid catch. Recomputing from exact integer counts out of 24 yields exact integer permutation $p=1.000$ for `two_level` medium ($\sum d_{\text{int}}=-1$, odd) and hard, $p=0.3711$ for `three_level+offset` medium, and $+4.17\text{ pp}$ ($p=0.0020$, Bonferroni $4p=0.0078$) on hard, with exact integer bootstrap CIs.
  - *BC parameter contradiction & macro category mismatch:* Both valid catches and both fixed (Table 19 now states `MLP-16 (533 params)`; Appendix E explicitly lists the 6 Exam A core categories plus `rel_fb` and `handoff_rl`).
  - *GT reachability audit, "ceiling" framing, and semantic-to-physical link:* Valid Priority 1 and 3 requests. v5 replaces "executor ceiling" with "GT-label execution reference" in the text, documents the exact IK reachability grid parameters (§4.2), adds the per-backbone physical transition table split by GT feasibility (Appendix Table 6) explaining both `Other` repairs and physical regressions (2/8/2 losses), and adds a strong **new reach-aware arm-routing experiment** that lifts physical SR on identical GT destinations from 55.67% to 67.33% (+11.67 pp, 202 vs. 167/300; 16.28% → 45.35% on the 86 flagged prompts).
  - *Latency CI/McNemar mismatch and reactive $p$-value:* Resolved cleanly by reporting exact McNemar $b/c$, nominal $p$, and Holm $p$ in Table 13 (dropping conflicting asymptotic CIs) and using Newcombe paired CIs in Table 2. Note that ChatGPT's `2.7e-20` remark referred to stale-vs-freeze; v5 rightly clarifies foresight vs. freeze ($b/c=71/0$, $p=8.5\times 10^{-22}$) and vs. continue ($69/0$, $p=3.4\times 10^{-21}$).

- **DeepSeek V4.1 Flash (fair, scope-appropriate — resolved):**
  - Valid catches on the physical-gap causal sentence (now accurately split into 71.50% on 214 IK-feasible prompts vs. 16.28% on 86 flagged prompts), the `+28.67` → `+29.00` Intro typo, minimal-pair train/eval disjointness (now documented via explicit assertion and held-out paraphrase templates in §4.3), Figure 7's caption, and IK grid details. All resolved in v5.
  - Its secondary request for a MuJoCo contact warm-start reset ablation on the matched-friction `1.0x` Twin/Oracle cell is reasonable as future engineering verification, but not a blocker since all `1.0x` differences are non-significant ($p \ge 0.219$) and Appendix D discloses the mechanism transparently.

- **MiniMax M4 (mostly resolved, one valid catch missed in v5, a few requests beyond scope):**
  - *Missed in v5:* MiniMax M4 explicitly flagged that the Real2Sim modeling table (now **Appendix Table 21**) has misaligned column headers (`ArUco hit | Obj. props. | Basket det.`) over values (`3.00 / 3.75 | 100% | 67% / 25%`). This remains unfixed in v5 and must be corrected.
  - *Resolved:* Dropping the "ceiling" claim, adding the physics-aware feasible-arm routing control, fixing `+28.67` → `+29.00` and `533` params, qualifying Qwen 55.33% as "nearly matching" 55.67%, and labeling the 62.4-tick serving bridge as an illustrative cross-component estimate (§4.6).
  - *Out-of-scope / non-blocking:* Exhaustive sensitivity sweeps over the 5 cm `PLACE_AT` tolerance, listing all 70 ledger candidates in Table 7, or tabulating all 27 observation features in the main paper are unnecessary given the 8-page CoRL budget and accompanying supplementary code.

---

## 2. Independent assessment of v5

### Soundness
v5 is technically rigorous and internally verified. Independent numerical checks confirm:
- **Table 1 & Table 5 (Symbolic rule ablation & error taxonomy):** Mutually exclusive error counts sum exactly to total SFT0 errors (141, 145, 150, 4, 133), `Spat` fix/brk counts (`141/0`, `127/0`, `144/0`, `0/0`, `2/0`) match `Off` → `Spat`/`Full` percentages exactly, and zero wrong-target errors are repaired.
- **Table 2 & Table 6 (Closed-loop physical execution):** Integer success counts reconstruct cleanly across both tables: Llama `81 -> 167` (`74+7` → `153+14`, RD `+28.67` pp, $b/c=88/2$, exact McNemar $2(1+90+4005)/2^{90}=6.62\times 10^{-24}$); Qwen4B `105 -> 166` (`91+14` → `152+14`, RD `+20.33` pp, $b/c=69/8$); Qwen9B `79 -> 166` (`73+6` → `152+14`, RD `+29.00` pp, $b/c=89/2$, exact $p=3.38\times 10^{-24}$); Gemma-E4B `165 -> 165` (`152+13`, RD `0.00`, Newcombe paired CI `[-0.13, +0.13]` under $\hat{\phi}=1$); Gemma-12B `160 -> 161` (`148+12` → `149+12`, RD `+0.33` pp, $b/c=1/0$).
- **Reach-aware routing (§4.2):** Holding GT destinations fixed, routing by IK reachability with table-mediated relays raises physical SR from `14/86` (16.28%) to `39/86` (45.35%) on flagged prompts and `167/300` (55.67%) to `202/300` (67.33%, +11.67 pp) overall. This directly proves that GT arm labels—not destination geometry—drive a large fraction of the physical gap.
- **Table 10 (Counterfactual diagnostics):** Priors sum to 100.0% in every row; `Dir. rev.` obeys $N_{\text{rev}} \le \min(N_{\text{HR}}, N_{\text{HL}})$ everywhere (0, 13, 100, 14, 56 vs. mins 0, 13, 100, 14, 56); `Pos. flip` is reported for all five regimes.
- **Table 16 (Rep12 exact integer inference):** All percentage-point deltas (`-0.35`, `-1.04`, `-2.43`, `+4.17`), exact sign-flip permutation $p$-values (`1.0000`, `1.0000`, `0.3711`, `0.0020`, Bonferroni $4p=0.0078$), and bootstrap CIs (`[-5.21, 4.51]`, `[+2.78, +5.90]`) are mathematically consistent with integer counts over $12 \times 24 = 288$ episode-repeats.
- **Tables 13–15 (Latency & StressBench):** Exact two-sided McNemar $p$-values and Holm adjustments verify cleanly (e.g., 0.80 s Foresight vs. Stale $b/c=14/4$, $p=0.0309$, $p_{\text{Holm}}=0.154$; StressBench `0.55x` 0.48 s Oracle vs. Twin $b/c=8/0$, $p=0.0078$, $p_{\text{Holm}}=0.0469$; `0.55x` 0.24 s $b/c=10/1$, $p=0.0117$, $p_{\text{Holm}}=0.0586$).

### Presentation
The 8-page main body is well-paced, concise, and cleanly structured around the closed-loop symbolic-to-physics study (merging R5/R6 into §4.6 helped significantly). Limitations (§5) and scope boundaries are exemplary in their candor. However, several small figure/table synchronization and copy-editing issues remain from the v4→v5 edits (detailed in Section 3 below), most notably the shifted headers in Table 21 and two stale figure labels (Figure 1 and Figure 3a).

### Contribution
Within its explicitly bounded simulation and falsification-audit scope, v5 offers clear, lasting value to the robot learning community:
1. It demonstrates empirically that symbolic benchmark accuracy can mask large physical-execution failures (28.7% GT arm-reachability mismatch) and that simple reach-aware arm routing beats GT-label arm choices (+11.67 pp) on identical destinations.
2. It provides a disciplined blueprint for mechanism falsification—decomposing post-hoc rules into active vs. inert factors, exposing LLM-prior gains as a 2 mm constant grasp shift, isolating minimal-pair directional vs. spatial shortcuts, and separating action chunking from uncalibrated twin foresight under friction mismatch.
3. Its statistical and leakage-isolation hygiene (disjoint Search/Check/Exam pools, train-only ES tournaments, exact paired/integer tests with multiplicity control) sets a high standard for diagnostic robotics papers.

---

## 3. Remaining minor issues (if any)

There are **no major blockers**. All remaining items are quick camera-ready fixes:

1. **Appendix Table 21 (p. 20) — column header mismatch (must fix):** The headers read `ArUco hit | Obj. props. | Basket det.`, while the cell values are `3.00 / 3.75 | 100% | 67% / 25%`. Reorder the headers to `Obj. props. | Basket det. | ArUco hit` so they match §4.6's 4/6 (67%) photo and 1/4 (25%) video ArUco rates.
2. **Figure 1 artwork (p. 2) — stale terminology:** The embedded diagram still says `GT oracle ceiling` in Box 5 and the lower callout bar, contradicting the updated caption and text (`GT-label execution reference`). Regenerate the figure label.
3. **Figure 3(a) artwork (p. 17) — stale bar label:** The `R3Mix` `R->L instruction correct` bar still displays `37`, whereas Table 10 was updated to `38.0`. Regenerate Figure 3(a) from the clean prediction log.
4. **Introduction Contribution 2 (p. 2, lines 48–49) & §4.4 (p. 7, line 268):** Align the phrasing ("tracing cold-start MLP failure to initialization" / `MLP failure = initialization`) with the softened, more accurate claim in §4.4 (lines 271–272: "supervision dependence and MLP viability, not initialization alone").
5. **Minor caption & LaTeX polish:**
   - **Table 10 caption (p. 17):** Briefly define the final column `Pick L / R (%)` (e.g., pick-L rate on $x<0$ prompts / pick-R rate on $x>0$ prompts) so readers immediately understand why `57/52` does not sum to 100.
   - **Table 16 caption (p. 18):** Mentions "paired bootstrap 95% CI" though the table columns only display `∆ (pp, p)` (the CIs appear in §4.4); either add a note "(CIs in §4.4)" or include them in the table.
   - **Appendix E (p. 16, lines 538–542):** Remove the duplicated sentence *"Full prompt cards and parser scripts are included in the anonymous supplementary package."*
   - **Escaping artifacts:** Clean up rendered backslashes/backticks in a few spots (`PLACE\_IN`, `PLACE\_AT`, `left\_area`, `'Other'` in §4.2; `Dir.\ rev.` in §4.3; `MP\_MinPair`, `R3Mix\_SFT` in Table 10; `E\_mid`/`E\_hard`/`E\_ood` in Table 22).

---

## 4. Scores for v5

Soundness: 4/4
Presentation: 3/4
Contribution: 3/4
Overall: 5/6
Confidence: 4/5
