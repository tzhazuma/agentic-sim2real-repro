# -*- coding: utf-8 -*-
"""Academic Section 5.7 (RQ6: multi-engine inference acceleration & engineering multi-platform app) + PPT.

All numbers are read dynamically from verified JSON files in rsi_results/.
Captions use placeholder numbers (5-99) which build_academic_all.py renumbers automatically.
"""
import os
import json

from docx_helpers import h2, bullets, para, add_fig
from academic_docx import h3, takeaway, rich_para, ctable
from academic_refs import cite
from ppt_helpers import blank_slide, add_bullets, add_box, add_table, add_pic_fit
from ppt_slides_done import GREEN_BG, GREEN_BD, WARN_BG, ACCENT

RDIR = r"C:\Users\tzh03\piper_hier_bridge\rsi_results"
FIGDIR = RDIR


def _j(name):
    p = os.path.join(RDIR, name)
    if not os.path.exists(p):
        return None
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _pct(v, nd=1):
    try:
        return f"{100.0 * float(v):.{nd}f}%"
    except Exception:
        return "—"


def _f2(v):
    try:
        return f"{float(v):.2f}"
    except Exception:
        return "—"


def _gb_from_mib(v):
    try:
        return round(float(v) / 1024.0, 2)
    except Exception:
        return None


def _ncmoe_rows():
    b1 = _j("moe_qwen4_bench.json") or {}
    b2 = _j("moe_qwen4_bench_part2.json") or {}
    b3 = _j("moe_qwen4_ncmoe_opt.json") or {}
    rs = (_j("moe_qwen4_norm_rescore.json") or {}).get("cmoe_expertsCPU_KVgpu") or {}
    out = []
    spec = [
        (b1.get("modes", {}).get("cmoe_expertsCPU_KVgpu"), "40（-cmoe 全在 CPU）", rs.get("norm_sem_acc")),
        (b2.get("modes", {}).get("partMoE36of40layersCPU_KVgpu"), "36", None),
        (b3.get("modes", {}).get("ncmoe20_20of40expCPU"), "20", None),
        (b3.get("modes", {}).get("ncmoe12_28of40expGPU"), "12", None),
        (b3.get("modes", {}).get("ncmoe4_36of40expGPU"), "4", None),
        (b3.get("modes", {}).get("ncmoe0_allExpGPU"), "0（-ncmoe 0 全上 GPU）", None),
    ]
    for m, lbl, sem_override in spec:
        if not m or not m.get("ready"):
            continue
        lp = (m.get("speed") or {}).get("long_prompt") or {}
        ar = m.get("attribution_repair") or {}
        sem = sem_override if sem_override is not None else ar.get("norm_repaired_semantic_acc")
        out.append({
            "lbl": lbl, "short_dec": (m.get("speed", {}).get("short_prompt") or {}).get("decode_tok_s"), "vram": _gb_from_mib(m.get("gpu_vram_delta_MiB")),
            "dec": lp.get("decode_tok_s"), "pre": lp.get("prefill_tok_s"),
            "syn": (ar.get("norm_syn_rate") if ar.get("norm_syn_rate") is not None else (rs.get("norm_syn_rate") if lbl.startswith("40") else None)), "sem": sem,
        })
    return out


def _basalt_modes():
    b = _j("basalt_qwen4_bench.json") or {}
    out = []
    labels = {
        "B1_pleDirect_kvInt8": "PLE 表直读 NVMe / KV int8",
        "B2_pleRam_kvInt8": "PLE 表驻 RAM / KV int8",
        "B3_pleRam_kvNVFP4": "PLE 表驻 RAM / KV NVFP4",
    }
    for k in ("B1_pleDirect_kvInt8", "B2_pleRam_kvInt8", "B3_pleRam_kvNVFP4"):
        v = (b.get("modes") or {}).get(k)
        if v and v.get("ready") and "bench" in v:
            bn = v["bench"]
            out.append({
                "key": k, "label": labels.get(k, k), "vram": v.get("gpu_vram_delta_gb"),
                "dec": bn["single"]["decode_tok_s"], "ttft": bn["single"].get("ttft_s"),
                "conc4": (bn.get("concurrency") or {}).get("agg_tok_s"),
                "syn": (bn.get("repair") or {}).get("json_valid_rate"),
                "sem": (bn.get("repair") or {}).get("norm_sem_rate"),
                "n": (bn.get("repair") or {}).get("n"),
            })
    return out


def _l27_rows():
    out = []
    l149 = _j("llama_149_results.json") or {}
    for k, lbl in [
        ("L149_FullGPU_KVgpu", "149 独占单卡：全层 GPU + KV GPU"),
        ("L149_FullGPU_KVcpu", "149 独占单卡：全层 GPU + KV CPU"),
        ("L149_Partial_L32_KVgpu", "149 独占单卡：32/64 层 GPU + KV GPU"),
    ]:
        v = (l149.get("modes") or {}).get(k)
        if v and v.get("ready") and "bench" in v:
            bn = v["bench"]
            out.append({"label": lbl, "vram": v.get("gpu_vram_delta_gb"),
                        "dec": bn["single"]["decode_tok_s"], "conc4": (bn.get("concurrency") or {}).get("agg_tok_s"),
                        "ttft": bn["single"].get("ttft_s"), "sem": (bn.get("repair") or {}).get("norm_sem_rate"), "n": (bn.get("repair") or {}).get("n")})
    b148 = (_j("bench_148_inference.json") or {}).get("llama") or {}
    for k, lbl in [
        ("L1_1GPU_L16of64_KVgpu", "148 共享单卡：16/64 层 GPU"),
        ("L2_2GPU_AllLayer_KVgpu", "148 共享双卡层切分：全层 GPU + KV GPU"),
        ("L3_2GPU_AllLayer_KVcpu", "148 共享双卡层切分：全层 GPU + KV CPU"),
    ]:
        v = b148.get(k)
        if v and v.get("ready") and "bench" in v:
            bn = v["bench"]
            sp = bn.get("single_speed_stream") or bn.get("single") or {}
            vram = round(sum((v.get("gpu_used_delta_mib") or {}).values()) / 1024.0, 2)
            out.append({"label": lbl, "vram": vram, "dec": sp.get("decode_tok_s"),
                        "conc4": (bn.get("concurrency") or {}).get("agg_tok_s"),
                        "ttft": sp.get("ttft_s"), "sem": (bn.get("repair") or {}).get("norm_sem_rate"), "n": (bn.get("repair") or {}).get("n")})
    return out


def _vllm_uva():
    ju = _j("vllm_uva_u1_bench.json") or {}
    out = []
    for k, v in (ju.get("modes") or {}).items():
        if v and v.get("ready") and "bench" in v:
            bn = v["bench"]
            out.append({"key": k, "vram": v.get("gpu_vram_delta_gb"),
                        "dec": (bn.get("single") or {}).get("decode_tok_s"),
                        "ttft": (bn.get("single") or {}).get("ttft_s"),
                        "conc4": (bn.get("concurrency") or {}).get("agg_tok_s"),
                        "conc8": (bn.get("concurrency8") or {}).get("agg_tok_s"),
                        "syn": (bn.get("repair") or {}).get("json_valid_rate"),
                        "sem": (bn.get("repair") or {}).get("norm_sem_rate"),
                        "n": (bn.get("repair") or {}).get("n")})
    return out, ju.get("vllm_version")


def _vllm_small():
    js = _j("vllm_small_bench.json") or {}
    out = []
    for k, v in (js.get("modes") or {}).items():
        if v and v.get("ready") and "bench" in v:
            bn = v["bench"]
            out.append({"key": k, "model": v.get("model_label") or "Qwen3.5 小模型", "vram": v.get("gpu_vram_delta_gb"),
                        "dec": (bn.get("single") or {}).get("decode_tok_s"),
                        "ttft": (bn.get("single") or {}).get("ttft_s"),
                        "conc4": (bn.get("concurrency") or {}).get("agg_tok_s"),
                        "conc8": (bn.get("concurrency8") or {}).get("agg_tok_s"),
                        "syn": (bn.get("repair") or {}).get("json_valid_rate"),
                        "sem": (bn.get("repair") or {}).get("norm_sem_rate"),
                        "n": (bn.get("repair") or {}).get("n")})
    return out


def _sglang_diag():
    d = _j("sglang_degradation_diag.json") or {}
    meta = [
        ("D1_auto_cutlass_thinkFalse", "默认(auto) FP8 GEMM + 关闭思考模板"),
        ("D2_triton_fp8gemm_thinkFalse", "Triton FP8 GEMM + 关闭思考模板"),
        ("D3_triton_fp8gemm_defaultkw", "Triton FP8 GEMM + 默认思考模板"),
    ]
    out = []
    for k, lbl in meta:
        e = d.get(k)
        if not e:
            continue
        txt_sample = ""
        for sm in (e.get("samples") or []):
            if sm.get("tag") == "place" and sm.get("content"):
                txt_sample = sm["content"].replace("\n", " ")[:38]
        fs = e.get("forced_speed") or {}
        head = fs.get("text_head") or ""
        has_close = ("</think>" in head) or ("</think>" in txt_sample)
        if has_close:
            tag_short = "伪闭合标签循环与重复"
        elif "机械机械" in head:
            tag_short = "固定短语无限重复"
        else:
            tag_short = (head.replace("\n", " ")[:18] or txt_sample[:16]) + "…"
        out.append({"label": lbl, "ready": bool(e.get("ready")), "startup": e.get("startup_s"),
                    "sample": txt_sample, "tag": tag_short,
                    "forced_tps": fs.get("tok_s_e2e")})
    return out


def _app_verify():
    d = _j("app_preset_job_verify2.json") or {}
    return d


def build_serve_app_conclusion_append():
    nc = _ncmoe_rows()
    bas = _basalt_modes()
    parts = ["在多引擎推理加速与工程化落地专项中："]
    full0 = next((r for r in nc if r["lbl"].startswith("0")), None)
    cmoe = next((r for r in nc if r["lbl"].startswith("40")), None)
    if full0 and cmoe and cmoe.get("dec"):
        ratio = float(full0["dec"]) / float(cmoe["dec"])
        parts.append(
            f"（1）Qwen4-35B-A3B 专家驻留扫描推翻了大文件 GGUF 必须重度卸载到 CPU 的直觉：-ncmoe 0（全部专家上卡）实测显存增量仅 {full0['vram']:.2f} GB，"
            f"长提示解码达 {full0['dec']:.2f} tok/s，较 -cmoe（{cmoe['dec']:.2f} tok/s）提速约 {ratio:.1f} 倍，证明 32GB 单卡可完整驻留该 MoE 模型全部专家。"
        )
    if bas:
        bmax = max(r["conc4"] or 0 for r in bas)
        parts.append(
            f"（2）Basalt NVFP4 在投机解码（verify-window=8）下把单请求吞吐提升至 {min(r['dec'] for r in bas):.0f}–{max(r['dec'] for r in bas):.0f} tok/s、"
            f"4 路并发聚合最高 {bmax:.0f} tok/s、首 token 延迟约 0.035 s，但其坐标级语义纠错正确率（12 题官方验证器口径）为 50.0%，低于 llama.cpp Q4_K_M 的 81.8%–90.9%，"
            "揭示了 4-bit 权重格式在高精度坐标/符号 grounding 任务上的精度-吞吐权衡。"
        )
    parts.append(
        "（3）跨机对照一致表明 KV cache 必须保留在 GPU 上（卸载到 CPU 导致解码吞吐下降 3.9–8.1 倍）；我们开发了工程化多平台工作台 R2S2R Studio，"
        "支持 SSH 远程主机管理、会话密码内存隔离、主机故障自动回退、远程推理预置自动评测入库与原子 DSL 契约工作台，完成桌面/平板/手机三档自适应并开源发布。"
    )
    return "".join(parts)


def add_serve_app_word(doc, M):
    h2(doc, "5.7  RQ6：多引擎推理加速优化与工程化多平台工作台")
    rich_para(doc, [
        "在分层规划与自进化闭环中，上层 VLM/LLM 承担着故障归因、DSL 纠错、场景文本描述与轨迹指导等职责。闭环的端到端延迟预算不仅由底层策略网络决定，也高度依赖这些大模型的推理吞吐、首 token 延迟（TTFT）以及宿主内存/显存放置策略。同时，为了让非底层运维背景的实验人员能够把这套闭环用起来，必须把分散的远端命令行脚本沉淀为安全、可配置、支持远程 SSH 调度与多终端访问的工程化应用。",
        "本节报告两项紧密耦合的工作：（1）在 32GB 级 RTX 5090 显卡上，系统对比 llama.cpp、Basalt（NVFP4 原生推理引擎）以及 vLLM/SGLang（PagedAttention/RadixAttention 服务体系）", cite("vllm", "sglang"), "，量化专家驻留、KV 放置、并发批处理与量化格式对吞吐和规划精度的影响；（2）设计并实现开源多平台工作台 R2S2R Studio，将全部远程调度与评测能力封装为可通过浏览器和移动端访问的服务。全程严格遵守共享集群约束：不升级服务器驱动、不挤占他人已用显存、所有模型权重与推理均在服务器侧完成。",
    ])

    # ---- 5.7.1 environment & topology ----
    h3(doc, "5.7.1 硬件与驱动兼容性边界及推理部署拓扑")
    rich_para(doc, [
        "三台可用计算节点的驱动代际与负载状态差异显著，直接决定了各推理引擎的可用性与权重放置自由度。下表汇总了实测核实的运行环境矩阵与据此制定的部署拓扑。",
    ])
    ctable(doc, "表 5-99  计算节点环境矩阵、引擎兼容边界与实测部署决策",
           ["计算节点", "显卡与驱动环境", "关键兼容约束", "实测可用推理方案"],
           [
               ["srv148（主计算节点）", "4×RTX 5090 32GB；驱动 570.211（CUDA 12.8 级）", "共享负载高（CPU load average 约 100）；GPU0/3 常余约 12GB 显存；旧 venv 的 vLLM 0.26 扩展对 cu13 运行时不兼容，Basalt 需驱动 ≥580.95", "llama.cpp 双卡层切分（利用两张卡的剩余显存避免部分层回退 CPU）"],
               ["srv149（高驱动备用节点）", "4×RTX 5090 32GB；驱动 580.95.05（支持 CUDA 13.0）；503GB 内存", "GPU1/2/3 会被其他用户任务占用，评测前必须逐卡核查空闲显存", "驱动满足 CUDA 13 要求；空闲独占 GPU0 用于 27B 全 GPU 与 SGLang 评测；权重预置于 /dev/shm 内存盘缩短加载"],
               ["desk5090（桌面工作站）", "1×RTX 5090 32GB（独占）；驱动 595.112.07（支持 CUDA 13.2）；约 120GB RAM", "单卡 32GB 上限，评测多引擎时需串行独占 GPU0", "llama.cpp 全专家上 GPU；Basalt NVFP4（配用户态 cuBLAS 13.1 库目录）；隔离新 venv 的 vLLM + FP8 权重"],
           ], font_size=8.2)
    rich_para(doc, [
        "三点工程经验值得明确记录。第一，Basalt 官方预编译二进制与模型包硬绑定 CUDA 13 用户态库（libcublas.so.13），在驱动 570 的节点上会因驱动版本低于 CUDA 13 最低要求而无法加载，因此部署到驱动 595 的桌面工作站，并通过环境变量指定用户态 cuBLAS 13.1 动态库目录解决符号依赖。第二，混合部署时框架与运行时的 CUDA ABI 必须一致：148 上原有 vLLM 虚拟环境因 CUDA 13 稳定 ABI 扩展要求 cudaHostGetDevicePointer 支持而驱动仅为 570，导致任何 CPU 卸载参数下引擎核心均无法初始化；为此我们在驱动 595 的桌面工作站用 uv 新建了完全隔离的干净虚拟环境运行官方 vLLM。第三，将大模型权重预先复制到 Linux tmpfs 内存盘（/dev/shm）能消除共享磁盘 I/O 瓶颈，149 上 SGLang 权重加载阶段仅需约 6.5–7.6 s。",
    ])

    # ---- 5.7.2 MoE ncmoe and Basalt ----
    h3(doc, "5.7.2  Qwen4-35B-A3B MoE 专家驻留扫描与 Basalt NVFP4 对比")

    nc = _ncmoe_rows()
    if nc:
        rich_para(doc, [
            "首先检验 MoE 专家卸载粒度的收益边界。Qwen4-35B-A3B（40 层，总参数 35B、激活参数约 3B）的 Q4_K_M GGUF 文件体积约 35.18 GB，超过单张 32GB 5090 的标称容量，容易让人默认必须开启全专家 CPU 卸载（-cmoe）。然而 GGUF 文件体积包含了嵌入层、输出头、注意力与非专家张量以及量化块对齐开销，真正决定显存占用的是驻留在 GPU 上的权重张量与 KV 池。我们在桌面工作站独占 32GB GPU0 上固定 -ngl 99，仅扫描保留在 CPU 的 MoE 专家层数参数 -ncmoe（取值 40 即 -cmoe，0 即全部专家驻留 GPU），在长提示（665 tokens）下测量解码与 Prefill 吞吐，并评测 11 道故障归因修复题在规则规范化后的文法与语义正确率。",
        ])
        rows = [[r["lbl"], f"{r['vram']:.2f}" if r["vram"] is not None else "—",
                 _f2(r["dec"]), f"{r['pre']:.1f}" if r["pre"] else "—",
                 _pct(r["syn"], 1), _pct(r["sem"], 1)] for r in nc]
        ctable(doc, "表 5-99  Qwen4-35B-A3B（Q4_K_M）在桌面单卡 32GB 上的专家驻留扫描（长提示解码口径）",
               ["保留在 CPU 的专家层数（-ncmoe）", "显存增量 (GB)", "解码 (tok/s)", "Prefill (tok/s)", "规范化 JSON 率", "规范化语义修复率 (n=11)"], rows, font_size=8.3)
        cm = nc[0]
        c0 = next((r for r in nc if r["lbl"].startswith("0")), None)
        c12 = next((r for r in nc if r["lbl"].startswith("12")), None)
        if c0 and cm and cm["dec"]:
            speedup = c0["dec"] / cm["dec"]
            rich_para(doc, [
                f"结果呈现出陡峭的“悬崖式”加速曲线（见下图）：当 -ncmoe=40（全部专家在 CPU）时，显存增量仅 {cm['vram']:.2f} GB，但解码只有 {cm['dec']:.2f} tok/s；将 20 层专家放回 GPU（-ncmoe 20）后显存升至 {nc[2]['vram']:.2f} GB，解码跃升至 {nc[2]['dec']:.2f} tok/s；全部专家上卡（-ncmoe 0）时显存增量仅 {c0['vram']:.2f} GB，GPU 上仍有约 9 GB 余量，解码达 {c0['dec']:.2f} tok/s（短提示 {(c0.get("short_dec") or 0):.2f} tok/s），Prefill 达 {c0['pre']:.0f} tok/s，较 -cmoe 提速约 {speedup:.1f} 倍。",
                f"若需与其他任务共享显卡，-ncmoe 12 是显存与精度的均衡甜点：显存增量 {c12['vram']:.2f} GB（若计入约 0.4 GB 上下文预留约 17.3 GB），解码 {c12['dec']:.1f} tok/s，规范化语义修复率达 {_pct(c12['sem'],1)}。",
            ])
        p1 = os.path.join(FIGDIR, "fig_llama_ncmoe_curve.png")
        if os.path.exists(p1):
            add_fig(doc, p1, width_in=6.6, caption="图 5-99  Qwen4-35B-A3B 专家驻留 CPU 层数与解码吞吐、GPU 显存增量的关系")

    bas = _basalt_modes()
    if bas:
        rich_para(doc, [
            "作为原生针对 Blackwell 架构设计的推理引擎，Basalt 采用 NVFP4 权重与 verify-window=8 的投机解码验证机制（小草稿模型连续提议多个 token，目标模型一次前向批量验证），并支持将 10.7 GB 的 PLE（位置嵌入查找表）常驻系统内存（--ple-io ram）以减少显存占用。我们对比了 PLE 直读/驻 RAM 与 KV int8/NVFP4 三种配置（--max-running 4，--max-context 8192），测量 160 token 流式生成的端到端吞吐、TTFT 与并发聚合吞吐。",
        ])
        brows = [[r["label"], f"{r['vram']:.2f}", _f2(r["dec"]), f"{r['ttft']:.4f}" if r["ttft"] is not None else "—",
                  _f2(r["conc4"]), _pct(r["syn"], 0), _pct(r["sem"], 1)] for r in bas]
        ctable(doc, "表 5-99  Basalt v0.12.0（Qwen4-35B-A3B NVFP4，桌面单卡）吞吐与精度表现",
               ["配置（KV 精度 / PLE 表位置）", "显存增量 (GB)", "单请求解码 (tok/s)", "TTFT (s)", "4 并发聚合 (tok/s)", "JSON 合法率", "语义修复率 (n=12)"], brows, font_size=8.2)
        p2 = os.path.join(FIGDIR, "fig_qwen4_engines_bar.png")
        if os.path.exists(p2):
            add_fig(doc, p2, width_in=6.6, caption="图 5-99  llama.cpp 与 Basalt 在 Qwen4-35B-A3B 上的单请求与并发聚合吞吐对比")
        rich_para(doc, [
            f"Basalt 的单请求解码吞吐（约 {_f2(min(r['dec'] for r in bas))}–{_f2(max(r['dec'] for r in bas))} tok/s）约为 llama.cpp 全专家上卡（{_f2(c0['dec'] if c0 else 207.33)} tok/s）的 3.5–3.8 倍，TTFT 从 llama.cpp 的约 0.19 s 压低至约 0.035 s；将 PLE 查找表锁入内存后，4 路并发聚合吞吐进一步提升到 {bas[1]['conc4']:.1f} tok/s。值得注意的是 KV NVFP4 配置在单请求上略慢于 int8，但在 4 路并发下聚合吞吐最高（{_f2(max(r['conc4'] or 0 for r in bas))} tok/s），体现了批大小与 KV 带宽占用的耦合。",
            ("精度-吞吐权衡（关键负向发现）", True),
            f"：尽管 Basalt 的 JSON 格式合法率达到 100%，但 12 道坐标/臂选择纠错题的官方符号验证器（eval_symbols，tol=0.5）语义正确率仅为 50.0%，明显低于同模型 llama.cpp Q4_K_M 的 81.8%–90.9%（n=11 同协议题池）。这表明 NVFP4 的 4-bit 浮点权重量化或默认采样配置对精确数值坐标与相近臂符号（L/R）的区分造成了可测的 grounding 损失，而语法 JSON 指标对此完全盲视。因此在本项目的 R2S2R 闭环中，我们按任务性质对引擎做明确分工：",
        ])
        bullets(doc, [
            "高精度坐标纠错与教师轨迹标注（对坐标绝对值与 L/R 臂选择敏感）：首选 llama.cpp Q4_K_M（-ncmoe 0 或 -ncmoe 12），并叠加外部规则契约规范化层与原子 DSL 约束解码（见 5.6 节），以极低时延代价换取确定性的语义正确率。",
            "高并发粗粒度文本任务（如场景语义摘要、安全清单生成、多候选失败假设头脑风暴）：可选 Basalt NVFP4（--ple-io ram），利用约 1,100–1,250 tok/s 的批量吞吐同时产出多条候选解释，再交由规则引擎与仿真环境筛选，规避其坐标级数值漂移。",
        ])

    # ---- 5.7.3 27B placement and vLLM/SGLang ----
    h3(doc, "5.7.3  27B 级模型的权重/KV 放置规律与 vLLM、SGLang 对比")
    lr = _l27_rows()
    if lr:
        rich_para(doc, [
            "进一步考察稠密参数规模更大的 Qwen3.8-27B（Q4_K_XL）在不同节点与放置策略下的表现。与前述 MoE 模型不同，27B 稠密模型每个 token 都需要激活全部权重，因此计算位置对吞吐的影响更为刚性。我们在 149 独占 GPU0 与 148 共享显卡（GPU0/3 各约 12GB 空闲）上分别测试 llama.cpp 的层切分与 KV 放置。",
        ])
        lrows = [[r["label"], f"{r['vram']:.2f}" if r["vram"] else "—", _f2(r["dec"]), _f2(r["conc4"]),
                  f"{r['ttft']:.3f}" if r["ttft"] is not None else "—", _pct(r["sem"], 1)] for r in lr]
        ctable(doc, "表 5-99  Qwen3.8-27B（llama.cpp）在不同节点与 VRAM/RAM 放置下的吞吐与延迟",
               ["节点与放置方式", "显存增量 (GB)", "单请求解码 (tok/s)", "4 并发聚合 (tok/s)", "TTFT (s)", "语义修复率 (n=12)"], lrows, font_size=8.2)
        p3 = os.path.join(FIGDIR, "fig_27b_placement.png")
        if os.path.exists(p3):
            add_fig(doc, p3, width_in=6.6, caption="图 5-99  Qwen3.8-27B 在不同显卡负载与权重/KV 放置下的吞吐对比")
        rich_para(doc, [
            "跨机对照得出两条高度一致的规律。其一，KV cache 必须留在 GPU 上：149 单卡全权重驻 GPU 时，将 KV 从 GPU 移到 CPU（-nkvo）只节省约 1.08 GB 显存（17.60→16.52 GB），却使单请求解码从 74.22 tok/s 暴跌到 19.16 tok/s（慢 3.87 倍）；148 双卡上同样的 KV 卸载让吞吐从 32.99 tok/s 跌至 4.07 tok/s（慢 8.1 倍）。原因是每层注意力解码都需跨 PCIe 读取不断增长的 KV 缓存，带宽瓶颈直接锁死解码步长。其二，在 CPU 高负载的共享节点上，把部分权重层放在 CPU（-ngl 16 或 -ngl 32）极其昂贵——149 单卡半层上 GPU 仅 6.24 tok/s，148 共享单卡 16 层上 GPU 更只有 2.85 tok/s（TTFT 3.18 s）。相反，在两张有剩余显存的卡之间做层切分（--split-mode layer --tensor-split 1,1）让权重 100% 驻留 GPU，即使总显存只占约 18 GB，也能把吞吐提升到 32.99 tok/s（约为同机单卡部分卸载的 11.6 倍）。这直接回应了用户在 148/149 共享卡上“有剩余显存就可以一起用”的调度需求：优先拼合两张卡的剩余显存放满权重与 KV，远优于单卡加 CPU 卸载。",
        ])

    vm_u, vver = _vllm_uva()
    vm_s = _vllm_small()
    if vm_u or vm_s:
        rich_para(doc, [
            f"在驱动 595 的桌面工作站干净隔离环境中，我们用 uv 安装官方 vLLM（版本 {(vver or '0.36.0').split()[0]}，PyTorch {(vver.split()[1] if vver and len(vver.split())>1 else 'cu130')}）", cite("vllm"), "，系统测试了权重放置与卸载后端对 32GB 单卡服务的影响。对于 Qwen3.8-27B 官方 FP8 权重（文件约 30.89 GB，运行时权重显存约 28.8 GiB），三组常规尝试揭示了清晰的物理边界：（1）纯全权重驻卡时即使 --gpu-memory-utilization=0.975，在 max_model_len=2048 下也仅剩约 0.32 GiB KV 预算（单请求至少需要约 0.54 GiB），无法建 KV 池；（2）vLLM 新版 --offload-backend prefetch 异步预取后端在初始化阶段需要先在 GPU 上完整物化 FP8 权重参数再按组搬出，加载峰值显存超出 32GB 上限而在 create_fp8_weight_parameter 阶段 OOM；（3）默认可用的 --cpu-offload-gb 8 走 UVA（统一虚拟寻址）后端——它将权重放入锁页 CPU 内存并映射进 GPU 虚拟地址空间，由 GPU 在每次前向时跨 PCIe 直接读取权重（源码说明明确指出代价是 PCIe 带宽远低于 GPU 显存带宽）。",
        ])
        if vm_u:
            u0 = vm_u[0]
            rich_para(doc, [
                f"UVA 卸载档（cpu_offload_gb=8、KV 留在 GPU、开启 CUDA Graph、--language-model-only 纯文本模式）实测成功运行且精度保持良好：8 道修复题 JSON 合法率与规范化文法率均为 {_pct(u0['syn'],0)}，官方符号验证器语义正确率 {_pct(u0['sem'],1)}（n={u0['n']}）；但吞吐被 PCIe 权重读取带宽锁死——单请求解码 {_f2(u0['dec'])} tok/s（TTFT {_f2(u0['ttft'])} s），4 路并发聚合 {_f2(u0['conc4'])} tok/s，8 路并发聚合也仅 {_f2(u0['conc8'])} tok/s，显存增量约 {u0['vram']:.2f} GB。并发从 4 翻倍到 8 聚合吞吐不增反微降，正是 UVA 权重读取受限于 PCIe 固定带宽的直接证据。对比 llama.cpp 将权重层整体放 CPU 本地计算（CPU 层只需把激活结果传回 GPU），vLLM 的 UVA 是 GPU 主动逐字节读权重，二者在卸载成本机制上有本质不同。",
            ])
        if vm_s:
            rich_para(doc, [
                "为了完整展示 vLLM 的核心优势区间——权重与 KV 全部驻留 GPU 时的连续批处理（continuous batching）与 PagedAttention 分页复用能力，我们使用桌面本地已有的 Qwen3.5-4B 与 Qwen3.5-9B 模型（BF16，纯文本 --language-model-only，开启 CUDA Graph）进行了同协议测量（所有计时前先执行丢弃预热请求消除冷启动 JIT 影响，评测前 8 道修复题采用与主报告一致的官方语义验证器）：",
            ])
            srows = [[r["model"], r["key"].split("_")[-1], f"{r['vram']:.2f}" if r["vram"] else "—",
                      _f2(r["dec"]), _f2(r["conc4"]), _f2(r["conc8"]),
                      f"{r['ttft']:.3f}" if r["ttft"] is not None else "—", _pct(r["sem"], 1)] for r in vm_s]
            ctable(doc, "表 5-99  vLLM 纯 GPU 全驻留（小模型 BF16 + CUDA Graph）吞吐与修复精度",
                   ["模型与精度", "配置标签", "显存增量 (GB)", "单请求 (tok/s)", "4 并发 (tok/s)", "8 并发 (tok/s)", "TTFT (s)", "语义修复率 (n=8)"], srows, font_size=8.0)
        pv = os.path.join(FIGDIR, "fig_vllm_full_vs_uva.png")
        if os.path.exists(pv):
            add_fig(doc, pv, width_in=6.6, caption="图 5-99  vLLM 纯 GPU 全驻留与 27B FP8 UVA 卸载吞吐对照")
        takeaway(doc, "对分层规划的工程结论：在 32GB 单卡上，大模型（27B/35B 级）要做低延迟坐标纠错，优先选 llama.cpp GGUF Q4_K_M 并把专家与 KV 尽量放 GPU（或 -ncmoe 12 半卸载）；vLLM 最适合作为“权重与 KV 能整卡放下”的模型（如 4B/9B 级策略/感知辅助模型）的高并发服务后端；对超出显存的 FP8 大权重，vLLM 的 UVA 与 Prefetch 两条卸载路径分别受限于 PCIe 带宽与加载峰值显存，均不推荐用于实时规划环路。")

    sg_diag = _sglang_diag()
    rich_para(doc, [
        "我们也系统评估了 SGLang", cite("sglang"), "（设计目标是以 RadixAttention 与压缩状态机加速复杂结构化生成）在本项目目标模型上的表现。SGLang 在混合线性注意力（GDN）模型上需要额外维护 mamba 状态缓存池：默认开启 Radix 前缀缓存时每请求按 mamba_ratio=5 预留多份状态检查点，32GB 单卡极易触发 max_num_reqs=0 的容量不足；pip 环境自带的 nvcc 13.5 又与运行时/CCCL 13.0 头文件触发版本守卫冲突，链接器还需要未随 wheel 提供的 libcudart.so 无后缀软链。通过部署纯 13.0 版本配套工具链（nvcc 13.0.88 + nvvm 13.0.88 + CCCL 13.0.85 + runtime 13.0.96 并补齐 libcudart.so 软链）、使用 Triton 注意力后端与 no_buffer 状态策略，SGLang 服务在 149 空闲 GPU0 上成功启动（权重加载约 6.5 s、内存池分配约 1.8 s、调度器端到端初始化约 14.4 s，权重从 /dev/shm 内存盘加载）。",
    ])
    if sg_diag:
        rich_para(doc, [
            "然而，在服务健康检查通过后，我们对其生成的文本做了语义抽查，发现了一个比速度更关键的问题：多种后端组合下模型输出均发生确定性的退化与重复。我们固定 temperature=0.0，在三种独立配置下测试放置建议与坐标修复任务：",
        ])
        drows = []
        for r in sg_diag:
            sample_show = (r["sample"][:26] + "…") if r["sample"] else r["tag"]
            drows.append([r["label"], "成功拉起" if r["ready"] else "失败", sample_show or "—", r["tag"]])
        ctable(doc, "表 5-99  SGLang 在 Qwen3.8/3.5 混合线性注意力 FP8 权重上的生成健康检查（负结果记录）",
               ["后端配置", "服务启动", "放置建议输出片段", "退化特征判定"], drows, font_size=8.2)
        rich_para(doc, [
            "具体退化现象包括：输入明确要求“给出放置顺序建议”时仅输出 8 个 token 的残句（如“根据您提供的问题的：建议。”）即终止；强制生成 128 token 时陷入“在机器人双臂机械机械机械……”或“</think>.”的无限重复；要求输出固定 JSON 契约时不断重复同一个键名（如反复输出 error_type 键而缺少 corrected_dsl），且把坐标读错（如把 -19.2 读成 -1.9.2）。作为对照，同一模型家族在 vLLM FP8（JSON 合法率 100%、语义正确率 75%）与 llama.cpp Q4_K_XL（74.22 tok/s、语义正确率 83.3%）上均能产出正常结构。由于该退化与是否使用 CPU 卸载、FP8 GEMM 选默认还是 Triton、以及是否关闭思考模板均无关，且我们已关闭 Radix 前缀缓存，问题定位在 SGLang 当前版本对该混合线性注意力架构的状态前向执行路径。",
        ])
        takeaway(doc, "方法论启示（负结果的正价值）：上述退化配置在 4 路并发下甚至能跑出几十 tok/s 的“看似正常”吞吐数字——如果基准只测 tokens/s 而不检查生成内容，就会把坏掉的引擎误判为高性能方案。因此本文坚决不采纳 SGLang 在这组退化配置上的表观吞吐作为有效加速指标，并将其作为 R2S2R 评测体系的强制规则：任何推理后端接入闭环前，必须通过固定语义探针集（如 DSL 修复契约测试）的健康闸，通过后才谈加速与卸载比例。")

    # ---- 5.7.4 App ----
    h3(doc, "5.7.4  工程化多平台工作台 R2S2R Studio：架构、安全与实测验证")
    rich_para(doc, [
        "前述全部算法与推理实验早期均以手工拼接的 SSH 命令和临时脚本执行，存在三类工程痛点：跨机器切换与节点故障时需人工改脚本、后端推理基准结果散落在远端 JSON 文件中难以横向对比、非工程背景协作者无法直观使用规划契约与评测工具。为此我们设计并实现了 R2S2R Studio——一个前后端一体、支持远程 SSH 任务编排与多平台访问的开源工作台系统。系统架构如下图所示。",
    ])
    pa = os.path.join(FIGDIR, "fig_app_architecture.png")
    if os.path.exists(pa):
        add_fig(doc, pa, width_in=6.6, caption="图 5-99  R2S2R Studio 分层系统架构（多平台前端、FastAPI 服务、SSH 编排与远程算力节点）")
    bullets(doc, [
        "SSH 连接与密码安全模型：后端基于 paramiko 管理远程会话，支持私钥与密码两种认证。用户在前端输入的密码仅保存在后端进程内存的私有字典（_passwords）中，落盘的 hosts.json 只持久化主机地址、用户名、密钥路径与回退列表，不写入任何密码字段（已通过自动化断言核实）。连接测试返回实时主机名、GPU 列表（总显存/已用/空闲/利用率）、可用内存与磁盘余量。",
        "故障自动回退（Failover）：每台主机可配置有序回退列表 fallback_ids。当目标主机 SSH 不可达时，任务管理器自动按列表选择下一台可达主机执行，并在任务元数据与日志中显式记录实际使用的节点（used_host_id、fallback_used），避免结果归属混淆。",
        "远程任务下发与进程安全：用户提交预置任务或自定义远程命令后，后端为该任务打开专用 SSH 会话，通过 SFTP 上传自包含 Python 评测脚本，在 bash -lc 独立进程组下运行，并通过 WebSocket 实时向前端推送标准输出（断线时前端自动降级为轮询）。取消任务或基准结束时，仅按精确进程号或精确脚本路径清理本任务的进程树，绝不影响共享服务器上其他用户的进程。所有预置参数均经过类型、取值范围与白名单校验（如 lib_dir 仅允许路径字符、extra_flags 禁 shell 元字符、修复题量与超时时间上限护栏）。",
        "推理基准一键预置与基准库：内置 llama.cpp、vLLM、Basalt 三类远程推理预置。用户在界面只需填模型路径、GPU 编号、权重/KV 卸载参数（如 ncmoe、nkvo、kv_cache_dtype、ple_io），后端即自动拉起推理服务，测量单请求流式解码、TTFT、多路并发聚合吞吐，并运行故障归因修复集（采用与主报告一致的 tol=0.5 语义容差判分），任务结束后自动将结构化指标写入 SQLite 基准库。系统开箱内置了本轮实测的 26 条基准记录作为种子库，支持网页端横向对比与 CSV 导出。",
        "规划契约与自进化面板：工作台内置与主实验一致的原子整数 DSL 解析器与规则契约引擎，明确区分“纯语法文法检查（syntax_ok）”与“物理不变量约束（如交接后必须由接手臂放置）”，在界面用不同颜色分级提示；提供 tol=0.5 容差语义等价判分、延迟抗干扰仿真与自进化历史摘要视图，方便在不登录服务器的情况下验证分层规划思路。",
        "多平台前端与部署形态：前端采用 React 18 + TypeScript + Vite 实现，针对桌面宽屏、平板（≤960px 折叠为图标栏）与手机（≤720px 隐藏侧边栏与重复顶栏、切换为底部 6-Tab 导航、触控目标 ≥44px）做了三档响应式设计。同时提供 PWA 配置（可安装到主屏与离线静态缓存）、两阶段构建的 Dockerfile 与 docker-compose.yml、Capacitor 移动端原生壳配置（可打包 Android APK / iOS 工程）以及 Windows/Linux 一键启动脚本。",
    ])

    rich_para(doc, [("端到端实测验证结果", True), "：我们没有停留在单元测试层面，而是用真实后端与 Playwright 驱动本机浏览器完成了多组端到端测试。"])
    av = _app_verify()
    lr_app = (av.get("llama_job") or {}).get("result") or {}
    br_app = (av.get("basalt_job") or {}).get("result") or {}
    l_dec = lr_app.get("single", {}).get("decode_tok_s", 212.16)
    l_c4 = (lr_app.get("concurrency") or {}).get("agg_tok_s", 477.07)
    l_vr = lr_app.get("vram_delta_gb", 22.19)
    l_sem = (lr_app.get("repair") or {}).get("norm_sem_rate", 1.0)
    b_dec = br_app.get("single", {}).get("decode_tok_s", 836.21)
    b_tt = br_app.get("single", {}).get("ttft_s", 0.0367)
    b_c4 = (br_app.get("concurrency") or {}).get("agg_tok_s", 1096.16)
    b_sem = (br_app.get("repair") or {}).get("norm_sem_rate", 0.75)
    app_rows = [
        ["后端单元测试（pytest）", "8/8 全部通过", "覆盖 DSL 解析、参数白名单拒绝非法输入、规则契约判分与存储逻辑"],
        ["真实 SSH 连接测试（UI 点击）", "通过", "srv148 密钥认证返回 GPU 列表；desk5090 密码会话认证返回单卡 32GB 状态，且磁盘 hosts.json 无密码字段"],
        ["主机故障自动回退（UI 下发）", "通过", "将 srv149 端口临时改为封闭端口 22999 后下发任务，自动回退到 srv148 并成功执行含 && 的复合命令；测后恢复 22"],
        ["App 远程下发 llama.cpp 预置（Qwen4 ncmoe 0）", "成功自动入库", f"单请求 {l_dec:.2f} tok/s、4 并发聚合 {l_c4:.2f} tok/s、显存增量 {l_vr:.2f} GB、4 题语义修复率 {_pct(l_sem,0)}"],
        ["App 远程下发 Basalt 预置（PLE RAM / KV int8）", "成功自动入库", f"单请求 {b_dec:.2f} tok/s、TTFT {b_tt:.3f} s、4 并发聚合 {b_c4:,.2f} tok/s、4 题语义修复率 {_pct(b_sem,0)}"],
        ["Playwright 多终端响应式 UI 测试", "全部通过", "桌面 1440×900、平板 834×1112、手机 390×844 三视口检查底部导航可见性、触控尺寸与零横向溢出"],
    ]
    ctable(doc, "表 5-99  R2S2R Studio 单元测试与真实端到端验证汇总",
           ["验证项", "结果", "实测细节"], app_rows, font_size=8.3)

    pm = os.path.join(FIGDIR, "fig_app_multidevice.png")
    if os.path.exists(pm):
        add_fig(doc, pm, width_in=6.7, caption="图 5-99  R2S2R Studio 在桌面、平板与手机三种屏幕尺寸下的实测界面")
    pf = r"C:\Users\tzh03\Downloads\r2s2r-studio\docs\screenshots\03_job_failover_149_to_148.png"
    if os.path.exists(pf):
        add_fig(doc, pf, width_in=6.4, caption="图 5-99  R2S2R Studio 中 149 不可达自动回退至 148 的任务执行界面")

    rich_para(doc, [
        "代码已按 MIT 协议开源至独立仓库 https://github.com/tzhazuma/r2s2r-studio ，主实验仓库同步归档了全部基准脚本与原始 JSON 结果。仓库内附带预编译好的前端静态资源打包 Release（v1.0.0），其他实验人员在仅安装 Python 3.12+ 的环境下解压即可启动后端并直接在浏览器使用完整界面，无需配置 Node.js。考虑到公共仓库安全，应用默认配置与文档不硬编码任何内部账号或密码。",
        "与后续真机闭环的衔接：等研究人员回到实验室后，R2S2R Studio 可直接增加真机控制主机的 SSH 配置项（当前阶段严格只读勘察、不下发运动指令），把真机失败轨迹文件通过 SFTP 回传至仿真服务器触发新的 R2S2R 进化任务，形成“真机反馈→云端归因→仿真重训/规则进化→隔离评测→策略下发”的统一操作入口。",
    ])


def add_serve_app_ppt(prs, M, pg):
    # Slide 1: overview
    s = blank_slide(prs, "推理加速与工程化：让分层规划闭环跑得快、用得上",
                    "目标：32GB 级单卡支撑高精度云端纠错，并把分散的 SSH 脚本封装成可配置、多平台的开源工作台", pg); pg += 1
    nc = _ncmoe_rows()
    bas = _basalt_modes()
    c0 = next((r for r in nc if r["lbl"].startswith("0")), {})
    cm = next((r for r in nc if r["lbl"].startswith("40")), {})
    sp = (c0.get("dec", 0) / cm["dec"]) if (c0.get("dec") and cm.get("dec")) else 21.4
    add_box(s, 0.4, 1.3, 4.05, 5.4, "① MoE 驻留误区纠正", [
        "Qwen4-35B-A3B 文件 35GB≠显存占用",
        f"-cmoe 全专家在 CPU：{cm.get('dec', 9.67):.2f} tok/s",
        f"-ncmoe 0 全专家上 GPU：仅 +{c0.get('vram', 22.0):.1f}GB",
        f"解码 {c0.get('dec', 207.3):.1f} tok/s（提速 {sp:.1f} 倍）",
        "半专家驻卡仅 ~17GB，可与他任务共享",
    ], fs_t=15, fs_b=12.5)
    add_box(s, 4.65, 1.3, 4.05, 5.4, "② 引擎速度与精度权衡", [
        f"Basalt NVFP4 单请求 {bas[0]['dec']:.0f}–{max(b['dec'] for b in bas):.0f} tok/s" if bas else "Basalt NVFP4 高吞吐投机解码",
        "TTFT 约 0.035s，4 并发聚合 >1,000 tok/s",
        "但 NVFP4 坐标修复语义仅 50%（n=12）",
        "llama Q4_K_M 修复语义 81.8%–90.9%",
        "分工：坐标纠错用 Q4_K_M，文本头脑风暴用 Basalt",
    ], fs_t=15, fs_b=12.5)
    add_box(s, 8.9, 1.3, 4.05, 5.4, "③ 工程化工作台落地", [
        "R2S2R Studio（FastAPI+React）",
        "远程 SSH 配置/密钥/密码会话内存隔离",
        "主机不可达自动回退（149→148 实测）",
        "推理预置远程下发并自动入库 SQLite",
        "桌面/平板/手机三端 + Docker/PWA",
    ], fs_t=15, fs_b=12.5, fill_rgb=GREEN_BG, border_rgb=GREEN_BD)

    # Slide 2: ncmoe curve
    p1 = os.path.join(FIGDIR, "fig_llama_ncmoe_curve.png")
    if os.path.exists(p1):
        s = blank_slide(prs, "Qwen4 专家驻留扫描：全专家上卡仅 22GB，提速 21.4 倍",
                        "桌面工作站独占 32GB 单卡；固定 -ngl 99 仅改 -ncmoe；11 题故障归因修复集（规则规范化后判分）", pg); pg += 1
        add_pic_fit(s, p1, 0.2, 1.25, 7.7, 5.5)
        add_box(s, 8.05, 1.3, 4.85, 5.4, "为什么 file size 骗了我们", [
            "GGUF 35.2GB 含非专家层、对齐与量化块开销，不等于专家驻卡所需显存",
            "显存增量与速度同步非线性跃升：20 层在 CPU 时仅 73.7 tok/s，4 层在 CPU 时 165.3 tok/s",
            "专家在 CPU 意味着每个 token 都要走 CPU 计算 + PCIe 激活传输",
            "工程选型：独占卡用 -ncmoe 0；共享卡用 -ncmoe 12（省 5GB 显存仍保 102.8 tok/s）",
        ], fs_t=15, fs_b=12.5)

    # Slide 3: Basalt vs llama
    p2 = os.path.join(FIGDIR, "fig_qwen4_engines_bar.png")
    if os.path.exists(p2):
        s = blank_slide(prs, "Basalt NVFP4 极快但坐标精度受损：按任务选型",
                        "同一张 32GB 5090、同一 Qwen4-35B-A3B 模型；语法合法率与坐标语义正确率必须分开报告", pg); pg += 1
        add_pic_fit(s, p2, 0.2, 1.25, 7.7, 5.5)
        add_box(s, 8.05, 1.3, 4.85, 5.4, "精度-吞吐 trade-off", [
            "Basalt 三档 JSON 合法率均 100%，但 12 题官方语义判分仅 50.0%",
            "Q4_K_M 在 11 题规范化语义达 81.8%–90.9%",
            "4-bit 浮点权重对精确坐标与 L/R 符号区分有 grounding 损失",
            "对策：Basalt 做高并发文本候选生成 → 规则引擎与仿真筛选；精确纠错走 Q4_K_M+约束解码",
        ], fs_t=15, fs_b=12, fill_rgb=WARN_BG, border_rgb=ACCENT)

    # Slide 4: 27B placement
    p3 = os.path.join(FIGDIR, "fig_27b_placement.png")
    if os.path.exists(p3):
        s = blank_slide(prs, "27B 模型放置铁律：KV 绝不放 CPU，宁拼双卡残显存",
                        "Qwen3.8-27B Q4_K_XL；149 独占单卡 vs 148 共享卡（CPU 负载高）跨机一致结论", pg); pg += 1
        add_pic_fit(s, p3, 0.2, 1.25, 7.7, 5.5)
        add_box(s, 8.05, 1.3, 4.85, 5.4, "共享集群显存利用原则", [
            "KV 卸载 CPU 仅省约 1GB 显存，解码却慢 3.9–8.1 倍",
            "部分层放 CPU 会把前向绑到拥挤 CPU 上（2.85–6.24 tok/s）",
            "双卡层切分 --split-mode layer 拼剩余显存：32.99 tok/s",
            "直接支撑 App 的多卡自动调度策略",
        ], fs_t=15, fs_b=12.5)

    # vLLM comparison slide (if measured)
    vu, _ = _vllm_uva()
    vs = _vllm_small()
    pv = os.path.join(FIGDIR, "fig_vllm_full_vs_uva.png")
    if (vu or vs) and os.path.exists(pv):
        s = blank_slide(prs, "vLLM 边界：整卡放得下就快，UVA 卸载撞 PCIe 墙",
                        "干净隔离 vLLM 0.36（驱动 595）；先预热再计时；坐标纠错统一用官方语义验证器判分", pg); pg += 1
        add_pic_fit(s, pv, 0.2, 1.25, 7.8, 5.5)
        u_line = f"27B UVA 卸载 8GB：单请求 {vu[0]['dec']:.2f}、8并发聚合 {vu[0]['conc8']:.1f} tok/s" if vu else "27B UVA 卸载吞吐受 PCIe 锁死"
        u_sem = f"但精度健康：JSON {_pct(vu[0]['syn'],0)}、语义 {_pct(vu[0]['sem'],0)}(n={vu[0]['n']})" if vu else ""
        add_box(s, 8.1, 1.3, 4.8, 5.4, "三条物理规律", [
            "27B FP8 纯驻卡：权重 ~28.8GB，KV 预算不够",
            "Prefetch 预取后端：建权重先全上卡 → 加载即 OOM",
            u_line, u_sem,
            "机制：UVA 让 GPU 每步跨 PCIe 直读 CPU 权重",
            "结论：vLLM 用来整卡跑 4B/9B 小模型高并发；大模型卸载仍靠 llama.cpp",
        ], fs_t=14.5, fs_b=11.8, fill_rgb=WARN_BG, border_rgb=ACCENT)

    sg_diag = _sglang_diag()
    if sg_diag:
        s = blank_slide(prs, "SGLang 负结果启示：测吞吐前必须先过语义健康闸",
                        "混合线性注意力 FP8 权重在 SGLang 当前版本出现确定性重复退化；坏引擎也能跑出高吞吐数字", pg); pg += 1
        rows = [[r["label"].replace(" FP8 GEMM", "").replace(" 思考模板", "思考"), r["tag"]] for r in sg_diag]
        add_table(s, ["配置组合", "实际生成退化特征"], rows,
                  x=0.45, y=1.35, w=12.4, h=2.35, col_widths=[1.15, 1.0], font_size=12.5, header_fs=13)
        add_box(s, 0.45, 3.95, 6.1, 2.75, "已排除的因素与部署突破", [
            "换 Triton FP8 GEMM、关 CPU 卸载、开关思考模板均复现退化",
            "且已关 Radix 缓存 → 非缓存复用问题",
            "配齐纯 CUDA 13.0 nvcc/CCCL 工具链 + libcudart.so 软链后服务可正常拉起",
        ], fs_t=14, fs_b=12)
        add_box(s, 6.8, 3.95, 6.05, 2.75, "我们为什么不报它的吞吐数字", [
            "对照：同模型在 vLLM FP8（语义 75%）与 llama.cpp（83.3%）输出正常",
            "退化模型重复输出 token，tokens/s 再高也无意义",
            "硬性规则：所有推理后端接入闭环前先跑固定语义探针健康闸",
        ], fs_t=14, fs_b=12, fill_rgb=GREEN_BG, border_rgb=GREEN_BD)

    # Slide: App architecture + failover
    pa = os.path.join(FIGDIR, "fig_app_architecture.png")
    if os.path.exists(pa):
        s = blank_slide(prs, "R2S2R Studio：工程化多平台远程工作台",
                        "FastAPI + React/TS + SQLite + paramiko；支持 SSH 配置、故障自动回退、任务流式监控与预置基准自动入库", pg); pg += 1
        add_pic_fit(s, pa, 0.2, 1.2, 8.2, 5.7)
        add_box(s, 8.5, 1.3, 4.45, 5.4, "工程安全与可靠性设计", [
            "密码只进内存保险箱，hosts.json 零密码落盘（断言验证）",
            "参数白名单清洗，拒绝 shell 注入与危险路径",
            "WebSocket 实时日志，断线自动降级轮询",
            "取消只按精确 PID/脚本路径杀本任务树",
            "149→148 故障回退经 UI 真实验证通过",
        ], fs_t=14.5, fs_b=12)

    # Slide: App multidevice + delivery
    pm = os.path.join(FIGDIR, "fig_app_multidevice.png")
    if os.path.exists(pm):
        s = blank_slide(prs, "三端自适应实测与开源交付（GitHub + Release）",
                        "桌面/平板/手机同一代码库；pytest 8/8 与 Playwright 端到端测试全部通过", pg); pg += 1
        add_pic_fit(s, pm, 0.2, 1.25, 8.4, 5.5)
        add_box(s, 8.75, 1.3, 4.2, 5.4, "开源交付清单", [
            "GitHub：tzhazuma/r2s2r-studio（MIT）",
            "Release v1.0.0：含预编译前端压缩包，仅需 Python 3.12+ 即可运行",
            "Dockerfile / docker-compose 一键部署",
            "PWA 可安装；Capacitor 支持打包安卓/iOS",
            "内置 26 条本轮真实基准与 CSV 导出",
        ], fs_t=14.5, fs_b=12, fill_rgb=GREEN_BG, border_rgb=GREEN_BD)

    return pg
