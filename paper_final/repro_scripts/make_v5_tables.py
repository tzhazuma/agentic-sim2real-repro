import json, math
from pathlib import Path

PKG = Path(r"C:\Users\tzh03\Downloads\R2S2R_Paper_Package")
EV = PKG / "evidence"
T = PKG / "tables"

# 1. tab_shortcut exact consistent metrics
cf = json.loads((EV / "cf_exact_metrics.json").read_text(encoding="utf-8"))
lr = json.loads((EV / "cf_lr_rates.json").read_text(encoding="utf-8"))
order = [("SFT0", "SFT0"), ("CorrSFT", "CorrSFT"), ("MP_MinPair", r"\code{MP\_MinPair}"), ("AnchorCPD", "AnchorCPD"), ("R3Mix_SFT", r"\code{R3Mix\_SFT}")]
s_lines = [
    r"\begin{table}[h]", r"\centering", r"\footnotesize",
    r"\caption{Counterfactual diagnosis on $100$ matched direction-word pairs ($200$ prompts) and $100$ matched object-$x$ position pairs ($200$ prompts), computed from clean 4-bit reloaded predictions. \emph{L$\to$R / R$\to$L} reports directional handoff accuracy (\%). Prior gives (HR/HL/NH) percentages over the 200 direction prompts. \emph{Dir.\ rev.} is the fraction of 100 pairs with a true HR$\leftrightarrow$HL reversal (always $\le\min(N_{\mathrm{HR}},N_{\mathrm{HL}})$; any-class changes including NH occur in $24/28/100/38/86\%$ of pairs across rows). \emph{Pos.\ flip} is the fraction of 100 position pairs where the pick arm switches when only object $x$ sign flips.}",
    r"\label{tab:shortcut}", r"\setlength{\tabcolsep}{3.2pt}",
    r"\begin{tabular}{lccccc}", r"\toprule",
    r"Regime & L$\to$R / R$\to$L & Prior (HR/HL/NH, \%) & Dir.\ rev. (\%) & Pos.\ flip (\%) & Pick L / R (\%) \\", r"\midrule",
]
for key, lbl in order:
    c = cf[key]
    m = c["marg_counts_over_200"]
    n = sum(m.values())
    pr = f"{m['HR']/n*100:.1f}/{m['HL']/n*100:.1f}/{m['NH']/n*100:.1f}"
    s_lines.append(f"{lbl} & {lr[key][0]:.1f}/{lr[key][1]:.1f} & {pr} & {c['dir_reversal_pairs_pct']:.1f} & {c['pos_arm_switch_pct']:.1f} & {c['pickL_left_pct']:.0f}/{c['pickR_right_pct']:.0f} \\\\")
s_lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(T / "tab_shortcut.tex").write_text("\n".join(s_lines) + "\n", encoding="utf-8")

# 2. tab_phys_exec with exact integer RD and Newcombe CIs + updated reference wording
pa = json.loads((EV / "symbolic_to_phys_analysis.json").read_text(encoding="utf-8"))
def fmt_p(p):
    if p >= 0.999: return "$1.000$"
    if p < 1e-4:
        e = math.floor(math.log10(p))
        mant = p / (10 ** e)
        return f"${mant:.1f}\\times10^{{{e}}}$"
    return f"${p:.4f}$"

tp = [
    r"\begin{table}[!t]", r"\centering", r"\footnotesize",
    r"\caption{Closed-loop MuJoCo physical execution of symbolic plans on Exam~A ($n=300$ paired prompts). \emph{Sem.} is symbolic semantic accuracy (\%); \emph{Phys.} is physical task success (\%) after executing predicted plans with closed-loop IK primitives. RD gives physical SR change in percentage points computed from integer success counts with Newcombe matched-pair 95\% CI, alongside exact McNemar $b/c$ and $p$. The GT-plan execution reference is $55.67\%$ overall ($71.50\%$ on the 214 IK-feasible prompts).}",
    r"\label{tab:phys_exec}", r"\setlength{\tabcolsep}{3.2pt}",
    r"\begin{tabular}{lcccccc}", r"\toprule",
    r"Backbone & Sem.\ off$\to$+R & Phys.\ off & Phys.\ +R & RD [95\% CI] (pp) & $b/c$ & $p$ \\", r"\midrule",
]
for m in ["Llama-3.1-8B", "Qwen3.5-4B", "Qwen3.5-9B", "Gemma-4-E4B", "Gemma-4-12B"]:
    r = pa["models"][m]
    rd = round(100.0 * (r["phys_b_win"] - r["phys_c_lose"]) / 300.0, 2)
    lo, hi = r["phys_rd_ci_lo"], r["phys_rd_ci_hi"]
    tp.append(f"{m} & {r['sem_off']:.1f}$\\to${r['sem_full']:.1f} & {r['phys_off']:.2f} & {r['phys_full']:.2f} & {rd:+.2f} [{lo:+.2f}, {hi:+.2f}] & {r['phys_b_win']}/{r['phys_c_lose']} & {fmt_p(r['mcnemar_p'])} \\\\")
tp += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(T / "tab_phys_exec.tex").write_text("\n".join(tp) + "\n", encoding="utf-8")

# 3. tab_trans_phys (clean 4 cols)
tl = [
    r"\begin{table}[h]", r"\centering", r"\footnotesize",
    r"\caption{Physical gain/loss transitions on Exam~A ($n=300$). $b$ counts SFT0 physical failures converted to successes by +R and $c$ counts SFT0 physical successes lost. Last two columns give physical SR (\%) split by the IK reachability audit of GT targets. Losses occur where an SFT0 non-convention arm happened to suit the target better than the GT-label arm.}",
    r"\label{tab:trans_phys}", r"\setlength{\tabcolsep}{4pt}",
    r"\begin{tabular}{lccc}", r"\toprule",
    r"Backbone & Gain $b$ / loss $c$ & Phys.\ off$\to$+R (GT-feas.) & Phys.\ off$\to$+R (GT-unreach.) \\", r"\midrule",
]
for m in ["Llama-3.1-8B", "Qwen3.5-4B", "Qwen3.5-9B", "Gemma-4-E4B", "Gemma-4-12B"]:
    r = pa["models"][m]
    b, c = r["phys_b_win"], r["phys_c_lose"]
    tl.append(f"{m} & {b}/{c} & {r['phys_off_feas']:.2f}$\\to${r['phys_full_feas']:.2f} & {r['phys_off_unreach']:.2f}$\\to${r['phys_full_unreach']:.2f} \\\\")
tl += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(T / "tab_trans_phys.tex").write_text("\n".join(tl) + "\n", encoding="utf-8")

# 4. tab_latency_ci with Newcombe CIs
def wilson(p, n, z=1.959964):
    den = 1.0 + z*z/n
    cc = (p + z*z/(2*n)) / den
    hh = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / den
    return cc - hh, cc + hh
def nc_ci(k1, n, b, c):
    k2 = k1 - b + c
    p1, p2 = k1/n, k2/n
    p11r = (k1 - b)/n
    l1, u1 = wilson(p1, n); l2, u2 = wilson(p2, n)
    phi = (p11r - p1*p2) / max(1e-12, math.sqrt(max(1e-12, p1*(1-p1)*p2*(1-p2))))
    phi = max(-1.0, min(1.0, phi))
    d = p1 - p2
    dL = d - math.sqrt(max(0.0, (p1-l1)**2 + (u2-p2)**2 - 2*phi*(p1-l1)*(u2-p2)))
    dU = d + math.sqrt(max(0.0, (u1-p1)**2 + (p2-l2)**2 - 2*phi*(u1-p1)*(p2-l2)))
    return round(d*100, 2), round(dL*100, 2), round(dU*100, 2)

sp = json.loads((EV / "r2_stats_pack.json").read_text(encoding="utf-8"))
stj = json.loads((EV / "stress_pareto_results.json").read_text(encoding="utf-8"))["summary"]
SR_MAP = {"L0.24": (55.5, 51.6), "L0.48": (35.9, 32.8), "L0.80": (20.3, 12.5), "L1.20": (11.7, 10.9), "Bursty": (34.4, 32.0)}
lc = [
    r"\begin{table}[h]", r"\centering", r"\footnotesize",
    r"\caption{Paired risk-difference (RD) 95\% Newcombe--Wilson score CIs and multiplicity adjustment for latency comparisons. Newcombe paired intervals remain non-degenerate and consistent with exact McNemar tests under sparse discordance. Holm $p$ adjusts within each declared family (Panel A: 5 non-zero-delay Foresight-vs-Stale cells; Panel B: 6 Oracle-vs-Twin cells).}",
    r"\label{tab:latency_ci}", r"\setlength{\tabcolsep}{4pt}",
    r"\begin{tabular}{lcccccc}", r"\toprule",
    r"\multicolumn{7}{l}{\textbf{Panel A: Main benchmark (128 pairs), Foresight chunk vs.\ Stale chunk}} \\",
    r"Delay & Foresight SR & Stale SR & $b$ / $c$ & RD pp [95\% CI] & Nominal $p$ & Holm $p$ \\",
]
for r in sp["main_latency_fs"]:
    ln = r["lat"]
    fsr, ssr = SR_MAP[ln]
    k1 = int(round(fsr * 128 / 100))
    d, lo, hi = nc_ci(k1, 128, r["b"], r["c"])
    ltxt = f"${float(ln[1:]):.2f}$\\,s" if ln != "Bursty" else "Bursty"
    lc.append(f"{ltxt} & {fsr:.1f} & {ssr:.1f} & {r['b']} / {r['c']} & {d:+.2f} [{lo:+.2f}, {hi:+.2f}] & {r['p']:.4f} & {r['p_holm']:.3f} \\\\")
lc += [r"\midrule", r"\multicolumn{7}{l}{\textbf{Panel B: StressBench (64 pairs/cell), Oracle foresight vs.\ uncalibrated Twin foresight}} \\",
       r"Condition & Oracle SR & Twin SR & $b$ / $c$ & RD pp [95\% CI] & Nominal $p$ & Holm $p$ \\"]
for fk, flab in (("Fric1.0", "1.0"), ("Fric0.55", "0.55")):
    for ln in ("L0.24", "L0.48", "L0.80"):
        k = f"{fk}_{ln}"
        v = sp["stress_stats"][k]
        sr_o = stj[fk][ln]["C_foresight_oracle"]["sr"] * 100
        k1 = int(round(sr_o * 64 / 100))
        d, lo, hi = nc_ci(k1, 64, v["b2"], v["c2"])
        lc.append(f"{flab}$\\times$, ${ln[1:]}$\\,s & {sr_o:.2f} & {stj[fk][ln]['C_foresight_twin']['sr']*100:.2f} & {v['b2']} / {v['c2']} & {d:+.2f} [{lo:+.2f}, {hi:+.2f}] & {v['p2']:.4f} & {v['p2_holm']:.4f} \\\\")
lc += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(T / "tab_latency_ci.tex").write_text("\n".join(lc) + "\n", encoding="utf-8")

print("v5 tables generated cleanly")
print("Panel A first row CI check (should contain nominal RD):", lc[8])
