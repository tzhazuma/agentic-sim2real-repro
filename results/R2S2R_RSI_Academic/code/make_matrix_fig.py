import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
RDIR = r"C:\Users\tzh03\piper_hier_bridge\rsi_results"

ALL_WEIGHTS = [
    ("W_sft0", "SFT0 初始"),
    ("W_r1_corrSFT", "R1 纠错SFT"),
    ("W_r2_anchor_cpd", "R2 Anchor-CPD"),
    ("W_r2_replaybal", "R2 回放SFT"),
    ("W_r1_dpo_nll", "R1 DPO+NLL"),
    ("W_r3_it_anchor", "R3 ItAnchor"),
    ("W_r3_weak_grpo", "R3 弱项GRPO"),
    ("W_r3_mix_sft", "R3 混合SFT"),
]
HS = [("H_base", "基础 Harness"), ("H_rule_only", "规则契约 Harness")]


def load_combos():
    combos = {}
    for fn in ("cross_wxh_results.json", "cross_wxh_r2_results.json", "cross_wxh_r3_results.json"):
        p = os.path.join(RDIR, fn)
        if os.path.exists(p):
            j = json.load(open(p, encoding="utf-8"))
            for k, v in (j.get("combos") or {}).items():
                combos[k] = v
    return combos


def render(combos, weights, out_name, title):
    rows, labels = [], []
    for wk, wn in weights:
        for hk, hn in HS:
            key = f"{wk}__{hk}"
            if key in combos:
                rows.append([combos[key][s]["semantic"] * 100 for s in ("ExamA_CompNew", "ExamB_NewTpl", "ExamC_NewSkillTpl")])
                labels.append(f"{wn}\n+ {hn}")
    if not rows:
        return None
    arr = np.array(rows)
    fig, ax = plt.subplots(figsize=(7.8, 0.5 * len(rows) + 1.5), dpi=160)
    im = ax.imshow(arr, cmap="YlGn", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["Exam A\n新组合", "Exam B\n未见句式", "Exam C\n新技能新句式"], fontsize=10)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=8.5)
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            v = arr[i, j]
            ax.text(j, i, f"{v:.1f}%", ha="center", va="center", fontsize=9, fontweight="bold",
                    color="white" if v > 70 else "#1b2a4a")
    ax.set_title(title, fontsize=11, pad=10)
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.03)
    cbar.set_label("语义通过率 (%)")
    fig.tight_layout()
    p = os.path.join(RDIR, out_name)
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


def make_matrix_fig():
    c = load_combos()
    render(c, ALL_WEIGHTS, "fig_weight_harness_matrix.png", "权重进化 × 物理规则 Harness 完整组合矩阵（冻结权重纯模型+契约）")
    sel_w = [w for w in ALL_WEIGHTS if w[0] in ("W_sft0", "W_r1_corrSFT", "W_r2_anchor_cpd", "W_r3_mix_sft", "W_r1_dpo_nll")]
    render(c, sel_w, "fig_weight_harness_matrix_ppt.png", "精选 5 组权重的规则契约外推效果（4bit 冻结口径）")


if __name__ == "__main__":
    make_matrix_fig()
    print("matrix figs regenerated")
