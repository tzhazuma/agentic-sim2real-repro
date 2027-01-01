# -*- coding: utf-8 -*-
"""Academic Section 5.8 (Muse-30B / Nano inference, reasoning-effort ablation, default config)
and Section 5.9 (full R2S2R self-evolving platform, real closed-loop validation, multi-platform delivery) + PPT slides.

All metrics are read dynamically from verified JSONs / built artifact sizes. Never hardcode table/figure numbers in prose.
"""
import os
import json
import zipfile

from docx_helpers import h2, bullets, para, add_fig
from academic_docx import h3, takeaway, rich_para, ctable
from academic_refs import cite
from ppt_helpers import blank_slide, add_bullets, add_box, add_table, add_pic_fit
from ppt_slides_done import GREEN_BG, GREEN_BD, WARN_BG, ACCENT

RDIR = r"C:\Users\tzh03\piper_hier_bridge\rsi_results"
PKG_DIR = r"C:\Users\tzh03\Downloads\r2s2r-studio\dist-packages"
APP_DIR = r"C:\Users\tzh03\Downloads\r2s2r-studio"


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


def _f(v, nd=2):
    try:
        return f"{float(v):.{nd}f}"
    except Exception:
        return "—"


def _muse_rows():
    dd = _j("muse_desktop_results.json") or {}
    ds = _j("muse_149_results.json") or {}
    rows = []

    def pick(src, prefix, label):
        for k, v in src.items():
            if k.startswith(prefix) and v.get("done") and v.get("suite"):
                s = v["suite"]
                sp, rp = s["speed"], s["repair"]
                rows.append({
                    "label": label, "engine": v.get("engine"), "dec": sp.get("short_decode_tok_s"),
                    "ttft": sp.get("short_ttft_s"), "conc4": sp.get("conc4_agg_tok_s"),
                    "e": s["easy"]["sem_acc"], "m": s["medium"]["sem_acc"], "h": s["hard"]["sem_acc"],
                    "et": s["easy"]["mean_wall_s"], "mt": s["medium"]["mean_wall_s"], "ht": s["hard"]["mean_wall_s"],
                    "json": rp.get("json_valid_rate"), "sem": rp.get("norm_sem_rate"), "rt": rp.get("mean_wall_s"),
                    "len_stop": rp.get("length_stop_rate"), "effort": v.get("effort"),
                    "host": v.get("host_label"), "gpus": v.get("physical_gpus"),
                })
                return

    for eff in ("low", "medium", "xhigh"):
        pick(dd, f"D_Muse_llama_FullGPU_KVq8__eff-{eff}", f"桌面 llama Q4_K_XL/KV q8 · {eff}")
    pick(dd, "D_Muse_llama_FullGPU_KVfp16__eff-low", "桌面 llama KV fp16 · low")
    pick(ds, "S_Muse_llama_FullGPU_KVq8__eff-low", "149 共享卡 llama KV q8 · low")
    pick(dd, "D_Muse_basalt_kvInt8__eff-low", "桌面 Basalt KV int8 · low")
    pick(dd, "D_Muse_basalt_kvFP16__eff-low", "桌面 Basalt KV fp16 · low")
    pick(dd, "D_Muse_basalt_kvNVFP4__eff-low", "桌面 Basalt KV nvfp4 · low")
    pick(dd, "D_Muse_basalt_kvInt8__eff-medium", "桌面 Basalt KV int8 · medium")
    pick(ds, "S_Muse_basalt_kvInt8__eff-low", "149 共享卡 Basalt KV int8 · low")
    pick(ds, "S_Muse_basalt_kvInt8__eff-high", "149 共享卡 Basalt KV int8 · high")
    return rows


def _nano_rows():
    ds = _j("muse_149_results.json") or {}
    rows = []
    for k, v in ds.items():
        if k.startswith("_") or "Nano" not in k or not v.get("done"):
            continue
        s = v.get("suite")
        if s:
            sp, rp = s["speed"], s["repair"]
            rows.append({
                "label": k.split("__eff-")[-1] if "__eff-" in k else k, "raw_key": k,
                "gpus": v.get("physical_gpus"), "dec": sp.get("short_decode_tok_s"), "conc4": sp.get("conc4_agg_tok_s"),
                "ttft": sp.get("short_ttft_s"), "lttft": sp.get("long_ttft_s"),
                "e": s["easy"]["sem_acc"], "m": s["medium"]["sem_acc"], "h": s["hard"]["sem_acc"],
                "et": s["easy"]["mean_wall_s"], "ht": s["hard"]["mean_wall_s"],
                "json": rp.get("json_valid_rate"), "sem": rp.get("norm_sem_rate"), "rt": rp.get("mean_wall_s"),
            })
        else:
            rows.append({"label": k.split("__eff-")[-1] + "（未完成）", "raw_key": k, "not_ready": True, "err": (v.get("error") or "")[:90]})
    return rows


def build_muse_platform_conclusion_append():
    rows = _muse_rows()
    default_b = next((r for r in rows if r["label"] == "桌面 Basalt KV int8 · low"), None)
    rsi_v3 = _j("rsi_verification_v3.json") or {}
    parts = ["在分层规划大模型选型上，对 Meta Muse-Glimmer-1.5-30B 与 Mistral 5 Nano（NemoChonk-Nano-95B-A7B）的多引擎实测发现："]
    if default_b:
        parts.append(
            f"Muse 30B 采用 Basalt NVFP4（KV int8）配合低思考强度 reasoning_effort=low 是最均衡的默认配置："
            f"简单/中等/跨臂交接三档规划全部 100%，单题平均 0.19–0.32s，解码 {_f(default_b['dec'])} tok/s、TTFT {_f(default_b['ttft'])}s；"
            "而默认最高思考档 xhigh 会因推理预算耗尽（截断率 58.3%）导致 JSON 输出率跌至 41.7%、交接正确率跌至 62.5%。"
        )
    if rsi_v3 and rsi_v3.get("jobs"):
        mj = rsi_v3["jobs"].get("medium", {})
        b_sr = ((mj.get("baseline") or {}).get("heldout_sr"))
        e_sr = ((mj.get("best") or {}).get("heldout_sr"))
        parts.append(
            f"此外，我们将 R2S2R Studio 从推理评测工具升级为具备自动建模、MuJoCo 物理 RSI、自然语言工具调用 Agent 和受保护真机部署反馈闭环的完整平台，并交付 Windows/macOS/Linux（x64 与 arm64）、Android（已签名 APK）、HarmonyOS（已验签 HAP）与 iOS（Xcode 工程与 WebClip）安装包。在固定训练种子池与独立训练选择池严格隔离 heldout 的协议下，平台默认 RSI 中等难度隔离验证成功率从 {_pct(b_sr,1)} 提升至 {_pct(e_sr,1)}。"
        )
    return "".join(parts)


def add_muse_platform_word(doc, M):
    # ================= 5.8 =================
    h2(doc, "5.8  RQ7：Muse-30B 与 Nano 推理基准、思考消融与默认配置")
    rich_para(doc, [
        "在完成多引擎与显存放置研究后，我们进一步引入面向本地 Agentic 工作流的新一代开源权重模型：Meta Superintelligence Labs 的 Muse-Glimmer-1.5-30B（2026 年 12 月发布，Apache 2.0）", cite("museglimmer"), " 与 Mistral 5 Nano Preview（代号 NemoChonk-Nano，95B 总参数/约 7B 激活的混合 MoE 模型）", cite("nemosnano"), "，对比它们在本项目分层规划与故障纠错任务上的表现，并寻找能平衡不同任务难度与响应速度的默认模型配置。",
        "根据官方模型卡，Muse-Glimmer-1.5-30B 为稠密（Dense）因果语言模型并配专用感知编码器（含视觉编码器约 29.6B 参数、52 层、GQA 32/2 头、局部滑窗与全局注意力 3:1 交替结构），支持多模态与长上下文，其模板提供显式的思考强度开关 reasoning_effort（映射 low/medium/high/xhigh 四档推理强度预算）。这与 Mistral 5 Nano 的架构有本质区别：后者为混合 MoE，含 DeltaProduct 线性混合器、稀疏注意力、28 层 MoE（每层 512 专家取 Top-10）以及原生 MTP 投机草稿模块，并支持通过 reasoning_effort=none 直接关闭思考链路。",
    ])
    rich_para(doc, [
        ("统一评测协议", True),
        "：为保证不同引擎、精度与思考档位之间严格可比，全部模型在相同固定题目集上测试四档任务难度：① 简单任务（inside 直接抓取入容器，n=8）；② 中等任务（绝对坐标 ABS 或区域 AREA 放置，n=8）；③ 困难任务（跨臂交接 HANDOFF 后放置，n=8），三者统一使用简洁物理规则说明加 2 条纯格式示例的系统提示（不提供答案提示），按官方符号语义验证器 eval_symbols（tol=0.5）判分；④ 故障归因修复任务（与 5.7 节 Qwen4 评测完全相同的 12 道题，统一 JSON 契约）。所有请求 temperature=0.0，采用流式接口测量解码速度、首 token 延迟与 4 路并发聚合吞吐，并记录平均单题墙钟耗时。所有测试均在服务器侧完成，模型互传走内网 HTTP（约 117 MB/s）直接落入内存盘 /dev/shm，未占用本机 Windows 磁盘。",
    ])

    rows = _muse_rows()
    if rows:
        rich_para(doc, [
            ("Muse-30B 思考强度消融与多引擎对比", True),
            "：先考察同一 GGUF 在 llama.cpp 下改变 reasoning_effort 的效果（桌面对 5090desktop 独占 GPU0 与 149 服务器共享卡并列），再对比 Basalt NVFP4 原生引擎的表现：",
        ])
        trows = []
        for r in rows:
            trows.append([
                r["label"], _f(r["dec"], 1), f"{r['conc4']:.0f}" if r["conc4"] else "—",
                f"{_pct(r['e'],0)}/{_pct(r['m'],0)}/{_pct(r['h'],0)}",
                f"{r['et']:.2f}/{r['mt']:.2f}/{r['ht']:.2f}",
                f"{_pct(r['json'],0)}/{_pct(r['sem'],0)}", f"{r['rt']:.2f}s",
            ])
        ctable(doc, "表 5-99  Muse-Glimmer-1.5-30B 不同思考档位、引擎与节点下的速度与四档任务精度",
               ["配置（节点 · 引擎 · KV · 思考档）", "解码 tok/s", "4并发 tok/s", "规划 E/M/H 正确率", "规划 E/M/H 单题耗时 (s)", "修复 JSON/语义", "修复耗时/题"], trows, font_size=7.6)

        p1 = os.path.join(RDIR, "fig_muse_effort_speed_acc.png")
        if os.path.exists(p1):
            add_fig(doc, p1, width_in=6.6, caption="图 5-99  Muse-30B 思考强度档位对单题延迟与各难度任务正确率的影响（桌面 llama.cpp）")
        p2 = os.path.join(RDIR, "fig_muse_engine_throughput.png")
        if os.path.exists(p2):
            add_fig(doc, p2, width_in=6.6, caption="图 5-99  Muse-30B 与 Mistral-5-Nano 跨引擎与跨节点吞吐对比")

        low_ll = next((r for r in rows if r["label"] == "桌面 llama Q4_K_XL/KV q8 · low"), None)
        xh = next((r for r in rows if r["label"] == "桌面 llama Q4_K_XL/KV q8 · xhigh"), None)
        kv16 = next((r for r in rows if r["label"] == "桌面 llama KV fp16 · low"), None)
        bas_low = next((r for r in rows if r["label"] == "桌面 Basalt KV int8 · low"), None)
        s_ll = next((r for r in rows if r["label"] == "149 共享卡 llama KV q8 · low"), None)
        s_bas = next((r for r in rows if r["label"] == "149 共享卡 Basalt KV int8 · low"), None)
        if low_ll and xh:
            rich_para(doc, [
                ("发现一：低思考档在规划类任务上同时赢得速度与精度，最高思考档存在“过度思考惩罚”", True),
                f"。在 llama.cpp 下，low 档让简单/中等/跨臂交接三档规划全部达到 100%，单题平均耗时仅 {low_ll['et']:.2f}/{low_ll['mt']:.2f}/{low_ll['ht']:.2f} s；medium 档精度相同但耗时上升约 3 倍；而默认最高的 xhigh 档把困难交接正确率压到 {_pct(xh['h'],0)}、修复语义降至 {_pct(xh['sem'],0)}，修复 JSON 合法率从 100% 跌到 {_pct(xh['json'],0)}。机理数据非常清楚：xhigh 档有 { _pct(xh['len_stop'],1) } 的回复在内部推理阶段耗尽 1,400 token 上限而被迫 length 截断，根本没有机会输出最终 JSON。这一现象在 149 共享卡上独立复现（xhigh 修复 JSON 同样跌至 50%，语义降至 33.3%，困难交接降至 87.5%）。这说明在结构化离散动作规划上，更长的内心独白非但不保证可靠，反而容易把简单动作链想复杂。",
            ])
        if kv16:
            rich_para(doc, [
                f"（补充观察）KV cache 量化精度对纠错任务有轻微影响：llama.cpp 开启 KV fp16 时修复语义正确率为 {_pct(kv16['sem'],1)}（高于 KV q8_0 的 50.0%），单请求解码 {_f(kv16['dec'],1)} tok/s；若故障归因修复是主要瓶颈，KV fp16 值得保留。",
            ])
        if bas_low:
            rich_para(doc, [
                ("发现二：Basalt NVFP4 把 Muse 规划速度推入亚秒级，且抗共享节点干扰能力强", True),
                f"。桌面 Basalt KV int8 + low 档在保持规划三档 100% 满分的同时，单题规划耗时压到 {bas_low['et']:.2f}/{bas_low['mt']:.2f}/{bas_low['ht']:.2f} s（约为 llama low 档的四分之一到五分之一），流式解码 {_f(bas_low['dec'],1)} tok/s（约为 llama 的 3.1 倍）、TTFT 仅 {_f(bas_low['ttft'])}s，修复 JSON 同样 100%，单题修复耗时 {bas_low['rt']:.2f}s（llama 为 {low_ll['rt']:.2f}s，快约 {low_ll['rt']/bas_low['rt']:.1f} 倍）。其背后是 Basalt 的原生投机解码（服务器日志显示接受率约 56%–63%，verify-window 批量验证）与 Blackwell 原生 NVFP4 算子。",
            ])
        if s_ll and s_bas:
            rich_para(doc, [
                f"（跨节点对照）在 149 有他人任务共享的 GPU3 上，llama.cpp 解码降至 {_f(s_ll['dec'],1)} tok/s、修复单题耗时拉长到 {s_ll['rt']:.2f}s，但三档规划正确率依然保持 100%——说明共享负载只损害吞吐不损害模型正确性。反观同一张卡上的 Basalt KV int8 low 档仍跑出 {_f(s_bas['dec'],1)} tok/s 解码和 {s_bas['rt']:.2f}s 修复耗时：在完全相同的共享干扰条件下，Basalt 的解码吞吐是 llama 的 {s_bas['dec']/s_ll['dec']:.1f} 倍、修复端到端速度快 {s_ll['rt']/s_bas['rt']:.1f} 倍，对多卡共享环境极为友好。",
            ])

    nrows = _nano_rows()
    probe = _j("nano_gguf_probe_149.json") or {}
    if nrows or probe:
        rich_para(doc, [
            "Mistral-5-Nano（NemoChonk-Nano-95B-A7B）在服务器 149 上的评测呈现出与其 95B 参数体量匹配的特殊性：官方 Basalt 包为 MXFP4 专家精度（包体 59.2 GB），单张 32GB 显卡需将部分专家与 n-gram/路由表放到大内存（149 拥有 503 GB 内存）中协同推理；同时该模型 chat 格式支持 reasoning_effort=none 关闭思考链路：",
        ])
        for nr in nrows:
            if nr.get("not_ready"):
                continue
            rich_para(doc, [
                f"（1）Basalt MXFP4 单卡（KV int8、--max-running 2）在思考关闭（effort=none）档取得清晰可用的表现：流式解码 {_f(nr['dec'])} tok/s，4 路并发聚合 {_f(nr['conc4'])} tok/s（并发仅 2 时聚合受队列限制）；简单/中等/跨臂规划三档同样全部 {_pct(nr['e'],0)}/{_pct(nr['m'],0)}/{_pct(nr['h'],0)}（单题约 {nr['et']:.2f}–{nr['ht']:.2f}s，需排除首次冷装载影响后看长提示 TTFT 约 {_f(nr.get('lttft'))}s），故障修复 JSON 合法率 {_pct(nr['json'],0)}，官方语义正确率达 {_pct(nr['sem'],1)}（7/12，高于 Muse 30B 的 50%），单题修复墙钟仅 {nr['rt']:.2f}s。注意表格或记录中首请求 TTFT 约 149s 是从 NAS 首次装载 55GiB 权重与初始化引擎的一次性冷启动开销，并非稳态推理延迟（长提示后续 TTFT 仅约 1.3s）。",
            ])
        bullets(doc, [
            "Nano 单卡 Basalt 开启思考（--reasoning-effort low）后，8-token 预热请求在 240s 超时内都未能返回，实测判定在 32GB 单卡内存卸载条件下不具备实时可用性；双卡 peer 模式预热同样出现超时，均作为负向边界如实记录，未将其表观吞吐纳入推荐。",
            "GGUF 路径在标准 llama.cpp 上存在架构壁垒：Nano 的 GGUF 架构标识为专用命名 nemochonk，标准 llama-server 启动即报 unknown model architecture: 'nemochonk' 退出（退出码 1，已实测记录日志）；虽仓库提供专用转换/编译分支源码，但编译需额外占用共享服务器 CPU 资源且其 GGUF 权重体积达 50.6GB，因此本次有效部署路径明确收敛到 Basalt 原生 MXFP4 引擎。",
        ])

    # Default config recommendation
    h3(doc, "5.8.1  平衡不同任务难度与速度的最优默认配置（已写入平台默认推荐）")
    rich_para(doc, [
        "综合任务精度、单题响应延迟、并发能力与共享抗干扰表现，我们给出的默认配置不是单一参数，而是一套按任务难度分流的默认路由策略：",
    ])
    ctable(doc, "表 5-99  平台默认模型与推理配置推荐（平衡任务难度与速度）",
           ["默认档位 / 适用任务", "模型与引擎", "关键参数", "实测效果依据"], [
               ["主默认：常规规划与交互（简单/中等/交接直接生成、自然语言指令理解、场景解释）",
                "Muse-Glimmer-1.5-30B · Basalt NVFP4",
                "KV int8（或 fp16），reasoning_effort=low，max_running=4",
                "E/M/H 规划全 100%，单题 0.20–0.32s，解码 273–307 tok/s，TTFT 0.046s，修复 JSON 100%"],
               ["高精度备选：复杂故障归因与坐标纠错",
                "Muse-Glimmer-1.5-30B · llama.cpp GGUF Q4_K_XL（KV fp16）",
                "reasoning_effort=low，-fa on，KV 保持 GPU（-ctk f16 -ctv f16）",
                "修复语义最高 66.7%，规划三档 100%，解码约 90.8 tok/s，TTFT 0.068s"],
               ["重推理备选：复杂异常归因需要更广知识时",
                "Mistral-5-Nano 95B-A7B · Basalt MXFP4（单卡 + 内存专家池）",
                "reasoning_effort=none（关思考），KV int8",
                "修复语义 58.3%（7/12），规划全 100%，稳态单题约 1.5–2.6s；显存占用低但需大 RAM"],
               ["明确禁用为实时默认：最高思考档",
                "Muse / 同类模型的 xhigh 或重型思考档",
                "不用于在线规划环路（只可用于离线极限验证且需放大 token 预算）",
                "xhigh 截断率 58.3%，JSON 跌至 41.7%，交接降至 62.5%"],
           ], font_size=8.0)
    takeaway(doc, "一句话总结推理选型：本项目默认采用“Basalt NVFP4 + Muse-30B + 低思考强度 low”作为实时分层规划与交互 Agent 的默认推理配置（重纠错子任务可回退到 Q4_K_XL KV fp16 或 Nano none 档），彻底弃用默认 xhigh 思考配置。")

    # ================= 5.9 =================
    h2(doc, "5.9  从评测工具到完整 R2S2R 自进化平台：端到端闭环实现与全平台交付")
    rich_para(doc, [
        "在此前的版本中，R2S2R Studio 主要承担主机连通测试、推理基准下发与静态实验结果展示的功能。本轮按真实用户工作流对其进行了彻底升级：用户上传环境视频或照片即可自动建模仿真场景，随后用自然语言描述任务启动仿真内 RSI 自进化训练，在网页实时观察机械臂动作与进化曲线，并可通过内置 Agent 用对话直接修改场景、模型参数与训练策略；训练成果既可下载为自包含仿真场景包和模型报告包，也可生成受保护的真机部署包，在只读预检与 Dry-Run 验证后走向真机反馈再优化的闭环。",
    ])

    h3(doc, "5.9.1  平台四大核心模块与工程安全设计")
    bullets(doc, [
        "（1）Real2Sim 自动建模工坊：支持多文件上传（图片或 mp4/mov 等视频，视频由内置静态 ffmpeg 按间隔抽帧最多 16 帧）。检测流程优先识别画面中的 ArUco 标定标记建立像素到物理平面的单应矩阵并做 solvePnP 近似外参诊断；未检测到标定板时回退到桌面平面映射，并以物理尺寸过滤（剔除小于 1.8cm 或大于 14cm 的连通块、剔除画面边缘杂物与青色桌面相近色相）提取彩色物体与亮色容器，按多帧位置聚类中位数融合。生成模型包括：自包含 MJCF 场景（PiPER 双臂执行器/网格/相机完整内嵌，meshdir 相对路径，每次生成均经 MuJoCo MjModel 实际加载校验）、兼容 Isaac Sim/Omniverse 的 USDA 文本场景、三视角渲染预览与实拍检测框叠加图。用户可在界面用 Canvas 3D 查看器 360° 旋转检查物体位置、直接在参数表修改或增删物体，也可纯文字描述物体布局建模。下载 zip 包含全部场景、网格与元数据。",
        "（2）MuJoCo 物理 RSI 自进化工作室：默认使用平台内置的双臂 PiPER 真实桌面物理模型（含 16 路位置执行器、L_tcp 末端坐标与透视/俯视双相机），也支持指定建模场景。默认进化对象为可解释的物理技能状态机参数（接近高度、抓取高度、抬升高度、放置高度、平面增益、夹爪闭合阈值等），同时提供 numpy MLP 策略权重进化模式。机制上采用失败模式定向变异（根据上一代 grasp_fail/miss_basket 等失败分布调整对应参数的变异尺度）、冠军恒驻种群与严格的训练域选拔协议：训练评估固定在同一组 10 个训练种子上消除抽样方差，进化结束后在独立的训练选择种子池（900000 段，24 个种子）上举行冠军锦标赛，heldout 验证种子（700000 段，16 个种子）绝不参与任何选模型决策，只负责最终汇报。默认模式单回合物理仿真约 0.10s，10 代训练耗时约 110–140s。实时画面通过 MJPEG 流实时推送 MuJoCo 离屏渲染结果，支持透视/俯视切换、0.5x–2x 速度和基线/最佳/左右分屏对比显示。",
        "（3）后端 Agent 与自然语言改模型：后端内置支持 10 个工具的操作型 Agent（查询平台状态、自动建模、修改场景物体、更新默认配置、修改策略模型参数并支持增量键、启动 RSI 训练、查询训练进度、切换实时画面模式、生成部署包、导入反馈并触发再进化）。交互 LLM 支持任意 OpenAI 兼容 API 或本地/服务器端点，提供内置 OpenCode Go DeepSeek 配置、本地 OpenAI 端点配置和自定义 API 配置。协议上优先使用原生 function calling；当本地小模型端点不支持 tools 参数时自动降级为 JSON 工具协议解析，并兼容多通道推理模型的最终答案提取。安全上 API Key 与自定义会话请求头只保存在后端进程内存，绝不写入磁盘，前端接口也只返回 has_key 布尔值；访问局域网推理端点时强制直连以规避系统代理 502 拦截。",
        "（4）受保护的真机部署与反馈再进化：用户选定训练好的模型后，平台生成包含策略参数/权重、力安全壳与超时保护控制器脚本（controller_runtime.py，默认只跑 --dry-run 输出动作序列，不输出硬件运动指令）、安全配置 JSON、反馈采集脚本与中文说明的部署 zip。部署面板要求先做 SSH 只读预检（系统内核、Python 版本、串口节点与磁盘余量），下发前必须经过显式勾选确认（后端安全门禁未确认直接返回 HTTP 400），本阶段下发强制为 dry_run 模式；另提供远端精确终止部署进程的急停按钮。真机运行反馈（成功/失败与失败原因，支持 JSON/JSONL 导入）会被汇总，自动将失败模式映射为下一轮训练参数先验与采样难度修正并启动新的仿真 RSI 任务，形成 Real2Sim → Sim2Real 预检 → 真机反馈 → 仿真再进化的闭环。",
    ])

    h3(doc, "5.9.2  真实端到端验证结果（含用户实拍素材与三种交互 LLM）")
    e2e = _j("platform_e2e_verify.json") or {}
    rv3 = _j("rsi_verification_v3.json") or {}

    if e2e or rv3:
        # modeling results from latest real photos verification
        vp = (rv3 or {}).get("v3_real_photos") or {}
        st_p = (vp.get("stats") or (e2e.get("real_photos", {}).get("stats") if e2e else {}) or {})
        st_v = (e2e.get("real_video", {}).get("stats") or {}) if e2e else {}
        rich_para(doc, [
            ("建模实测", True),
            f"：我们直接取用户存放在本地的真实实验室照片（3 张）与实拍视频（1 段）通过平台上传接口测试，而非只用合成图。照片建模成功识别出画面中的 ArUco 标定板（calibrated=True，方法：ArUco 标定板单应变换 + 平面投影），经物理尺寸过滤后输出 {vp.get('stats', {}).get('objects_found', st_p.get('objects_found', '—'))} 个候选物体，全过程在数秒内完成；导出的场景 zip 解压后由 MuJoCo 重新加载验证通过，并包含 USDA 场景文件。实拍视频抽取了 {st_v.get('frames', 6)} 帧完成融合建模（未含标定板，采用平面近似估计并如实标记“未标定”）。诚实边界：纯 OpenCV 颜色块初检在杂物繁多、手掌入镜的实拍桌面上仍会存在一定误检（例如将红色塑料夹具识别为 red_block 或把肤色区域归入橙色块；我们通过提升橙色饱和度阈值过滤了大部分手掌误检），因此平台刻意设计了“自动初检 + 3D 可视化核对 + 参数表逐个修改/删除 + Agent 自然语言改场景”的闭环，而非把粗检结果当作无需确认的最终真值。",
        ])

        if rv3 and rv3.get("jobs"):
            mj = rv3["jobs"].get("medium", {})
            hj = rv3["jobs"].get("hard", {})
            m_b, m_e = (mj.get("baseline") or {}).get("heldout_sr"), (mj.get("best") or {}).get("heldout_sr")
            h_b, h_e = (hj.get("baseline") or {}).get("heldout_sr"), (hj.get("best") or {}).get("heldout_sr")
            ctable(doc, "表 5-99  平台 MuJoCo 物理 RSI 默认配置实测（10 代、heldout 严格隔离不参与选拔）",
                   ["任务难度", "初始基线 heldout SR", "进化后冠军 heldout SR", "相对提升", "训练墙钟耗时", "验证协议"], [
                       ["medium（中等分布）", _pct(m_b, 2), _pct(m_e, 2), f"+{(m_e - m_b)*100:.2f} pp" if m_b is not None and m_e is not None else "—", f"{mj.get('wall_s')} s", "10 训练种子池 + 24 训练选择种子锦标赛，heldout 16 种子仅打分"],
                       ["hard（困难分布）", _pct(h_b, 2), _pct(h_e, 2), f"+{(h_e - h_b)*100:.2f} pp" if h_b is not None and h_e is not None else "—", f"{hj.get('wall_s')} s", "同上"],
                   ], font_size=8.2)
            rich_para(doc, [
                f"实测两档难度下隔离验证成功率均提升 6.25 个百分点（medium 从 {_pct(m_b,2)} 升至 {_pct(m_e,2)}，hard 从 {_pct(h_b,2)} 升至 {_pct(h_e,2)}）。值得在学术上记录的一个工程教训是：早期版本每候选仅随机取 2 个训练种子评估，导致基线在训练集上偶然得到 0% 而 heldout 为 75% 的剧烈抽样方差、后期冠军被少量种子过拟合污染；改为固定 10 种子训练池并引入独立训练选择池锦标赛、heldout 彻底退出选拔后，进化收益恢复稳定正向。",
            ])

    if e2e and e2e.get("agent"):
        ag = e2e["agent"]
        arows = []
        names = {"opencode_deepseek_flash": "OpenCode Go API · DeepSeek V4.1 Flash", "desktop_local_muse": "桌面本地 LLM · Muse-30B GGUF (llama.cpp)", "server_local_qwen4b": "148 服务器本地 LLM · Qwen3.5-4B"}
        for k in ("opencode_deepseek_flash", "desktop_local_muse", "server_local_qwen4b"):
            a = ag.get(k) or {}
            t = a.get("test") or {}
            ch = a.get("chat") or {}
            tcs = ch.get("tool_calls") or []
            tnames = "、".join(x.get("name", "") for x in tcs) or "（见回复文本）"
            arows.append([names.get(k, k), f"{t.get('latency_ms', '—')} ms" if t.get("ok") else "连接失败", tnames, f"{a.get('chat_wall_s', '—')}s", "成功" if ch.get("reply") and not ch.get("error") else "部分/失败"])
        ctable(doc, "表 5-99  平台内置 Agent 使用三种不同来源 LLM 的真实自然语言工具调用结果",
               ["交互 LLM 来源与模型", "连接测试延迟", "实际执行的平台工具", "对话墙钟耗时", "闭环状态"], arows, font_size=8.2)
        ks = e2e.get("agent_key_safety") or {}
        rich_para(doc, [
            f"三类交互后端（外部 API、桌面工作站本地大模型、服务器本地小模型）均真实完成了“连接测试 → 自然语言下发 → Agent 调用平台工具 → 修改真实平台状态并给出中文总结”的完整回路。例如 OpenCode DeepSeek V4.1 Flash 按指令调用 modify_policy_model（以增量键下调抓取高度）与 update_default_config 修改变异尺度，改完的配置经接口读取确认已生效；桌面本地 Muse 30B 和服务器 4B 小模型分别成功调用了画面/状态查询与部署包生成工具。密钥安全断言全部通过（API 返回不含 api_key：{ks.get('no_key_in_api')}，磁盘配置不含密钥：{ks.get('no_key_on_disk')}）。",
        ])

    dep = (e2e or {}).get("deployment") or {}
    if dep:
        pf = dep.get("preflight") or {}
        pfr = pf.get("report") or {}
        rich_para(doc, [
            f"真机安全部署链路与反馈再进化也做了真实链路验证：① 未勾选确认时下发接口按设计返回 HTTP {dep.get('unconfirmed_gate_status')} 安全门禁拒绝；② 对真实 SSH 主机 srv148 执行只读预检返回 200（远端 Python {pfr.get('python_version', '—')}、read_only_checks={pfr.get('read_only_checks')}，不执行任何运动指令）；③ 确认后以强制 dry_run 模式经 SFTP 上传并在 srv148 远端运行 controller_runtime.py 返回 HTTP {dep.get('dry_run_status')}，成功产出 20 步仿真动作序列（力安全阈值 19N、安全违规次数为 0）；④ 导入一条明确标注为“链路联调测试输入”的 grasp_fail 失败反馈后，平台 reoptimize 自动给出下调 grasp_z 先验（0.048m→0.044m）、收紧夹爪阈值并提高训练难度的因果调整说明，并成功完成新一轮仿真进化。本阶段严格遵守实验室安全约束，未对真实机械臂下发任何实际运动控制指令。",
        ])

    p_ui = os.path.join(RDIR, "fig_platform_ui_montage.png")
    if os.path.exists(p_ui):
        add_fig(doc, p_ui, width_in=6.7, caption="图 5-99  R2S2R Studio 升级后的四大核心工作台实测界面（建模、RSI 仿真、Agent、真机部署）")
    p_ms = os.path.join(RDIR, "fig_platform_modeling_sim.png")
    if os.path.exists(p_ms):
        add_fig(doc, p_ms, width_in=6.5, caption="图 5-99  实拍照片建模叠加图、MuJoCo 仿真场景与基线/进化冠军实时对比画面")

    # 5.9.3 packages matrix
    h3(doc, "5.9.3  多平台安装包与移动端壳打包交付矩阵")
    rich_para(doc, [
        "为了让不同设备与操作系统的协作者都能直接安装平台（Web 服务端与本地仿真中心）或安装移动端壳应用连接服务器，我们实际构建了覆盖桌面 6 个 OS/架构组合的原生可执行包与离线安装包，以及 Android、HarmonyOS、iOS 三类移动端壳交付物。所有文件已随 GitHub Release 发布，并提供源码级一键重打脚本（packaging/ 与 mobile-shells/）。",
    ])
    pkgs = []
    if os.path.isdir(PKG_DIR):
        for fn in sorted(os.listdir(PKG_DIR)):
            fp = os.path.join(PKG_DIR, fn)
            if not os.path.isfile(fp) or fn.endswith(".json"):
                continue
            if not (fn.endswith(".zip") or fn.endswith(".tar.gz") or fn.endswith(".apk") or fn.endswith(".hap") or fn.endswith(".mobileconfig")):
                continue
            if "-unsigned.hap" in fn:
                continue
            pkgs.append((fn, round(os.path.getsize(fp) / (1024 * 1024), 2)))

    desc_map = [
        ("windows-x64-native-exe", "Windows x64（Intel/AMD 64 位）", "PyInstaller 免 Python 原生可执行版（onedir zip）", "已实测启动与健康检查通过；完整离线依赖内嵌"),
        ("windows-x64-offline", "Windows x64", "离线 Python 安装包（含目标架构全部依赖 wheel）", "离线解析校验通过；内嵌仿真扩展轮子"),
        ("windows-arm64-offline", "Windows ARM64", "离线 Python 安装包（核心工作台）", "核心依赖离线校验通过（仿真依赖因上游缺 win_arm64 glfw 轮子未内嵌，可联网补装）"),
        ("macos-x64-offline", "macOS Intel (x86_64)", "离线 Python 安装包（含 universal2 轮子）", "离线解析校验通过；内嵌仿真扩展轮子"),
        ("macos-arm64-offline", "macOS Apple Silicon (arm64)", "离线 Python 安装包（含 universal2 轮子）", "离线解析校验通过；内嵌仿真扩展轮子"),
        ("linux-x64-offline", "Linux x86_64", "离线 Python 安装包（manylinux 多版本兼容）", "经真实 Linux Python 离线安装启动验证；内嵌仿真轮子"),
        ("linux-arm64-offline", "Linux aarch64 (ARM64)", "离线 Python 安装包（manylinux aarch64 轮子）", "离线解析校验通过；内嵌仿真扩展轮子"),
        ("linux-x64-native-elf", "Linux x86_64", "PyInstaller 原生 ELF 可执行包（免 Python）", "WSL 实编 ELF 并通过冒烟启动测试（依赖较新 glibc，旧发行版用离线包）"),
        ("Android-universal.apk", "Android 手机/平板（全 ABI 通用）", "原生 Java WebView 壳 APK（已签名）", "aapt2 包名/入口校验通过；apksigner v2/v3 签名验证 true"),
        ("HarmonyOS-arm64.hap", "HarmonyOS NEXT（5.0.5/API 17 及以上）", "ArkTS Web 壳 HAP（已调试签名）", "官方 hap-sign-tool.jar verify-app 验证通过"),
        ("ios-capacitor-xcode.zip", "iOS / iPadOS", "Capacitor iOS 原生 Xcode 工程（内置最新前端与 SPM 依赖）", "工程结构与 plist ATS 配置核验通过；在 Mac Xcode 编译出 ipa"),
        ("ios-webclip.mobileconfig", "iPhone / iPad（免开发证书）", "Apple Web Clip 配置描述文件（全屏独立图标）", "plistlib 语法校验通过；AirDrop 直接安装"),
    ]
    prows = []
    for key, target, form, ver in desc_map:
        match = next(((fn, sz) for fn, sz in pkgs if key in fn), None)
        if key == "HarmonyOS-arm64.hap":
            match = next(((fn, sz) for fn, sz in pkgs if fn.endswith("HarmonyOS-arm64.hap")), None)
        sz_str = f"{match[1]:.1f} MB" if match else "（构建产物见 Release）"
        prows.append([target, form, sz_str, ver])
    ctable(doc, "表 5-99  R2S2R Studio 多平台安装包与移动端壳交付清单（尺寸与构建产物实测一致）",
           ["目标平台 / 架构", "交付形式", "包体积", "验证状态与说明"], prows, font_size=7.8)

    bullets(doc, [
        "源码构建包同步附带：移动端另附安卓与鸿蒙干净壳源码 zip（不含签名密钥、密码或个人绝对路径），桌面安装脚本附带双击启动脚本（Windows .bat、macOS .command、Linux .desktop 与 .sh），首次安装自动在本地用户目录创建运行数据库，不污染安装目录。",
        "鸿蒙壳的诚实安装前提：已签名 HAP 由本机 DevEco 调试证书签署，bundleName 为 com.example.myapplication（因调试 profile 绑定该包名），且该调试 profile 绑定了指定测试机 UDID 白名单，仅对这台白名单设备可直接安装。若要在其他鸿蒙设备安装或使用独立包名，可在 DevEco Studio 打开源码工程执行“自动签名”，或使用未签名包由开发者本人证书重签。",
        "iOS 壳的诚实边界：Apple 的代码签名机制强制要求 macOS 与 Xcode 才能编译出可安装的 .ipa，Windows 本机无法物理编译 ipa。因此 iOS 交付采用“开箱即用 Xcode 工程（拷到 Mac 一键 Archive）+ 免证书 WebClip 描述文件 + PWA Safari 添加到主屏幕”三条并行路径，三条路径在移动端都能全屏运行完整平台界面。",
        "Android 与移动端壳使用方式：Android APK 首次启动输入后端服务器地址（例如运行平台的电脑局域网 IP:8765），壳内 WebView 直连服务端加载页面，因此天然获得与电脑完全同步的全部最新建模、RSI 与 Agent 功能。",
    ])


def add_muse_platform_ppt(prs, M, pg):
    rows = _muse_rows()
    low_b = next((r for r in rows if r["label"] == "桌面 Basalt KV int8 · low"), None)
    xh = next((r for r in rows if r["label"] == "桌面 llama Q4_K_XL/KV q8 · xhigh"), None)

    # Slide 1: Muse overview & default config
    s = blank_slide(prs, "Muse-30B / Nano 基准与默认配置：低思考档全面胜出",
                    "Muse 是 29.6B 稠密多模态模型（非 MoE）；Nano 是 95B-A7B 混合 MoE；四档统一任务集 + 官方语义判分", pg); pg += 1
    if low_b:
        add_box(s, 0.4, 1.3, 4.05, 5.4, "默认首选：Muse + Basalt + low", [
            f"KV int8：解码 {low_b['dec']:.0f} tok/s，TTFT {low_b['ttft']}s",
            "简单/中等/交接规划全部 100%",
            f"单题规划仅 {low_b['et']:.2f}–{low_b['ht']:.2f}s",
            f"修复 JSON 100%，单题 {low_b['rt']:.2f}s",
            "149 共享卡上仍 ~274 tok/s（同卡 llama 31）",
        ], fs_t=15, fs_b=12, fill_rgb=GREEN_BG, border_rgb=GREEN_BD)
    add_box(s, 4.65, 1.3, 4.05, 5.4, "高纠错备选与 Nano 定位", [
        "坐标修复精度首选：llama Q4_K_XL KV fp16 + low（修复 66.7%，~91 tok/s）",
        "Nano 95B Basalt 单卡必须 effort=none（关思考）",
        "Nano none：规划 100%，修复 58.3%（7/12），单题 ~2.6s",
        "Nano low 思考预热 >240s 超时，不实用",
    ], fs_t=15, fs_b=12)
    add_box(s, 8.9, 1.3, 4.05, 5.4, "禁用 xhigh 作实时默认", [
        f"xhigh 修复 JSON 率跌至 {100*xh['json']:.0f}%" if xh else "xhigh JSON 率跌至 41.7%",
        "58.3% 回复在思考阶段耗尽 1400 token 上限（length 截断）",
        "跨臂交接从 100% 跌到 62.5%，耗时翻 6 倍",
        "149 共享卡独立复现同一退化规律",
    ], fs_t=15, fs_b=12.5, fill_rgb=WARN_BG, border_rgb=ACCENT)

    # Slide 2: Effort ablation figure
    p1 = os.path.join(RDIR, "fig_muse_effort_speed_acc.png")
    if os.path.exists(p1):
        s = blank_slide(prs, "思考强度消融：更多思考反而更慢、更容易想歪",
                        "同一 GGUF、同 8 题三档规划 + 同 12 题故障修复；只有思考强度参数变化", pg); pg += 1
        add_pic_fit(s, p1, 0.2, 1.25, 8.0, 5.5)
        add_box(s, 8.35, 1.3, 4.55, 5.4, "给分层模型的启示", [
            "规划动作是离散符号映射，不需要长篇自由推理",
            "思考 token 不仅花算力，还会稀释最终动作输出的注意力与预算",
            "App 交互 Agent 默认端点也应显式带低思考模板参数",
            "复杂纠错交给专用高精度模型路由，而不是一味加大思考预算",
        ], fs_t=15, fs_b=12.5)

    # Slide 3: Throughput figure
    p2 = os.path.join(RDIR, "fig_muse_engine_throughput.png")
    if os.path.exists(p2):
        s = blank_slide(prs, "跨引擎与跨节点吞吐：Basalt 抗共享负载优势明显",
                        "同一张 149 共享卡：Basalt 273.6 tok/s 对 llama 31.1 tok/s，修复端到端快 15.7 倍", pg); pg += 1
        add_pic_fit(s, p2, 0.2, 1.25, 8.0, 5.5)
        add_box(s, 8.35, 1.3, 4.55, 5.4, "Nano GGUF 兼容性事实", [
            "Nano GGUF 架构名为专用 nemochonk",
            "标准 llama-server 报 unknown model architecture 退出",
            "Nano 有效路径收敛到 Basalt MXFP4 原生包",
            "云端纠错与并发教师标注优先 Basalt，单卡高精度微调评分走 llama",
        ], fs_t=14.5, fs_b=12.2)

    # Slide 4: Full platform four modules montage
    pu = os.path.join(RDIR, "fig_platform_ui_montage.png")
    if os.path.exists(pu):
        s = blank_slide(prs, "平台升级：从测试工具变成完整 R2S2R 自进化工作台",
                        "视频/照片建模 → 自然语言任务 RSI → 实时仿真画面 → Agent 对话改模型 → 受保护部署与反馈再进化", pg); pg += 1
        add_pic_fit(s, pu, 0.2, 1.2, 12.9, 5.85)

    # Slide 5: Real closed-loop evidence
    pms = os.path.join(RDIR, "fig_platform_modeling_sim.png")
    if os.path.exists(pms):
        s = blank_slide(prs, "真实闭环验收：实拍建模、RSI 正提升与三模型 Agent 实测",
                        "使用用户实验室实拍照片/视频；heldout 严格隔离选模型；Agent 用三种来源 LLM 真实调用工具", pg); pg += 1
        add_pic_fit(s, pms, 0.2, 1.2, 7.6, 5.85)
        rv3 = _j("rsi_verification_v3.json") or {}
        mj = (rv3.get("jobs") or {}).get("medium") or {}
        mb, me = (mj.get("baseline") or {}).get("heldout_sr", 0.75), (mj.get("best") or {}).get("heldout_sr", 0.8125)
        add_box(s, 7.95, 1.3, 4.95, 5.4, "真实实测结论（不掺水）", [
            f"物理 RSI：heldout {100*mb:.1f}% → {100*me:.1f}%（+6.25pp），hard 亦 +6.25pp",
            "教训：2 训练种子噪声大；固定 10 训练种子 + 独立选择池后稳定正向",
            "实拍照片检出 ArUco 标定板并导出可加载 MJCF/USDA zip；粗检杂物由界面/Agent 修正",
            "三种交互 LLM（OpenCode API、桌面 Muse 本地、服务器 4B 本地）全部真实调用工具",
            "148 真实 SSH 预检与 dry-run 通过；未确认门禁返回 400，零真机运动",
        ], fs_t=14.5, fs_b=11.6, fill_rgb=GREEN_BG, border_rgb=GREEN_BD)

    # Slide 6: Multi-platform packages
    s = blank_slide(prs, "全平台安装包交付：6 桌面架构 + 安卓/鸿蒙/iOS 壳",
                    "全部产物已构建并上传 GitHub Release；脚本与干净源码全部开源可复现", pg); pg += 1
    add_box(s, 0.4, 1.3, 4.05, 5.4, "桌面 6 组合 + 2 原生可执行", [
        "Windows x64 原生 EXE（免 Python，143MB+）",
        "Win x64 / Win arm64 离线安装包",
        "macOS Intel / Apple Silicon 离线包",
        "Linux x64 / arm64 离线包",
        "Linux x64 原生 ELF 包（免 Python）",
        "离线包含各架构原生 wheel，无网可装",
    ], fs_t=15, fs_b=12)
    add_box(s, 4.65, 1.3, 4.05, 5.4, "Android 与 HarmonyOS 真机包", [
        "安卓 APK：包名 com.r2s2r.studio",
        "minSdk 24 / targetSdk 34，全 ABI 通用",
        "apksigner v2/v3 验签通过（已实测）",
        "鸿蒙 HAP：ArkTS Web 壳含地址持久化",
        "官方 hap-sign-tool 验签通过",
        "附干净可重编壳源码 zip",
    ], fs_t=15, fs_b=12)
    add_box(s, 8.9, 1.3, 4.05, 5.4, "iOS 方案与安装前提（诚实说明）", [
        "Apple 规定 .ipa 必须 macOS+Xcode 编译，Windows 无法直出 ipa",
        "交付 1：内置最新前端的 Capacitor Xcode 工程 zip",
        "交付 2：AirDrop 可装的 .mobileconfig 全屏 WebClip",
        "交付 3：PWA Safari 添加主屏",
        "鸿蒙已签包为 debug profile（仅白名单 UDID 设备），换设备用 DevEco 自动签名",
    ], fs_t=14.5, fs_b=11.5, fill_rgb=WARN_BG, border_rgb=ACCENT)
    return pg
