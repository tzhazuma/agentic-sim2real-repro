# -*- coding: utf-8 -*-
import os, json
from docx_helpers import h1, h2, para, bullets, table, add_fig
from ppt_helpers import blank_slide, add_bullets, add_box, add_pic_fit, add_table
from ppt_slides_done import GREEN_BG, GREEN_BD, WARN_BG, ACCENT


def add_f2d_word(doc, M):
    figs = os.path.join(M, "figs")
    b = json.load(open(os.path.join(M, "f2d", "family_safety_bench_v1", "bench_v1_baseline_report.json"), encoding="utf-8"))
    m = json.load(open(os.path.join(M, "f2d", "family_safety_bench_v1", "manifest_v1.json"), encoding="utf-8"))
    subs = b["subbenchmarks"]

    h1(doc, "第 10 章 F2-D：家庭安全与延迟 Benchmark v1.0 冻结与外部基准接入（全部达标）")
    para(doc, "原验收目标：冻结 v1.0 测试集清单与评分脚本，支持一键评测任意策略并输出 SR / AT / 安全碰撞率三维雷达或帕累托图；至少完成 RoboTwin 3 个典型双臂任务的接入冒烟；计划中同时包含接入 LIBERO-plus 与双轨种子池（固定校准锚点永不动 + 自进化扩充池）。本轮三项全部完成：Benchmark v1.0 已冻结并通过哈希自校验实跑 416 个试验，产出雷达图与延迟曲线；RoboTwin 2.0 的 3 个典型双臂任务冒烟 3/3 通过；额外完成了 LIBERO-plus 两组官方未覆盖配置的评测。")

    h2(doc, "10.1 Benchmark v1.0 冻结机制：哈希防篡改 + 双轨种子 + 一键评分")
    bullets(doc, [
        f"冻结清单：manifest_v1.json 版本 {m['version']}（frozen=true），包含测试任务清单、物理扰动参数、延迟协议映射、精确评分公式、9 个依赖代码文件的 SHA256 哈希，以及清单自身内容哈希 manifest_content_sha256（前 16 位 {m['manifest_content_sha256'][:16]}…）。",
        f"防篡改校验：一键运行脚本 run_bench_v1.sh 调用 run_bench_v1.py，运行前先核对 manifest 内容哈希、生成脚本哈希（{m['generator_script_sha256'][:12]}…）和全部依赖代码哈希，任何改动都会拒绝运行。本轮实跑校验 all_ok / content_hash_ok = True，manifest 生成后未做任何修改。",
        "双轨种子注册表：seed_registry 同时冻结了 fixed_anchor（物理安全 810001–810016、延迟协议 820001–820012、故障注入 830001–830008，永不动，用于跨版本公平对比）与 evolution_pool（910001–910999 / 920001–920999 / 930001–930999，留给自进化场景扩充，不计入锚点评分）——直接对应“解决早期 RSI 边界震荡”的设计目标。",
        "统一评分口径：SR = 最终目标达成比例；连续严重碰撞定义为机械臂与立柱/杂物持续接触 ≥0.5s 且峰值法向力 ≥50N；AT_score = success × max(0, 1 − sim_time_s / 25.0)。延迟协议按 rtf（0 / 0.125 / 0.25 / 1.0）在推理思考 think_s 期间让仿真以 rtf×think_s 的仿真时长推进并重复上一动作（模拟大模型慢推理造成的动作滞后）。",
    ])

    h2(doc, "10.2 三个子基准的冻结锚点实测结果（共 416 trials，117.4s 跑完）")
    ps = subs["physics_safety"]["summary"]
    rows1 = []
    for rt, lbl in [("R_task_only", "任务基线 R_task_only"), ("R_safe_harness", "P6 安全路由 R_safe_harness")]:
        p = subs["physics_safety"]["pooled"][rt]
        rows1.append([lbl, f"{p['n']}", f"{100*p['SR']:.2f}%", f"{100*p['severe_collision_rate']:.2f}%", f"{p['force_max_median']:.2f}N", f"{p['force_max_p90']:.2f}N"])
    table(doc, ["物理安全子基准 (96 trials)", "n", "SR", "连续严重碰撞率", "峰值力中位", "峰值力 P90"], rows1, font_size=8.5)
    para(doc, "口径说明：该子基准冻结的是未经过滤的 raw_candidate 随机布局（比 P6-T2 原报告筛选过的 40 种子难，P6 原报告基线 SR 约 0.975）。在此更难锚点上，安全门把峰值接触力中位数从 331N 降到 67.7N（降约 80%），连续严重碰撞率从 100% 降到 31.25%，但 SR 从 75.0% 略降到 64.6%（-10.4pp），体现了基础规则策略在极端未筛选布局下的“精度–安全权衡”——这正是后续接入 F1-A v3 改进版安全壳去补齐的差距。")

    lp = subs["latency_protocol"]["summary"]
    rows2 = []
    for pol in ("P1_visual_servo", "P2_latency_guarded"):
        for prot, th in [("offline", "0.0"), ("rt_0.25", "0.2"), ("rt_0.25", "0.5"), ("rt_1.0", "0.2"), ("rt_1.0", "0.5")]:
            s = lp[pol][prot][th]
            rows2.append([pol if prot == "offline" and th == "0.0" else "", f"{prot} / think={th}s", f"{100*s['SR']:.1f}%", f"{s['AT_score']:.4f}", f"{s['sim_time_mean_s']:.2f}s"])
    table(doc, ["延迟策略", "协议 / 思考延迟", "SR", "AT_score", "平均仿真耗时"], rows2, font_size=8.5)
    para(doc, "延迟实验关键发现：在离线协议下 think_s 不推进仿真，两策略结果不变；一旦进入 rt_1.0 实时协议且思考延迟达 0.5s，普通视觉伺服 P1 的成功率从 100% 崩到 0%（12 回合全部超时失败）；带死区、补偿与抓取/释放前停顿保护的 P2 策略在同样条件下 12/12 达到最终放置目标（SR=100%）。但须如实指出 P2 的代价：P2 在该极端档 12 个回合里有 5 个仿真耗时达 30.08s 触及回合上限而被同时标记 timeout（因此 AT_score 为 0，离线 AT 也从 0.545 略降到 0.500）——P2 保住的是任务完成底线，牺牲的是速度得分。")

    fr = subs["fault_recovery"]["summary"]
    rows3 = [
        ["顶视相机黑屏 topcam_blackout", f"{100*fr['topcam_blackout']['StockClosedLoop']['SR']:.1f}%", f"{100*fr['topcam_blackout']['FaultTolerantStack']['SR']:.1f}%"],
        ["方块滑脱 block_slip", f"{100*fr['block_slip']['StockClosedLoop']['SR']:.1f}%", f"{100*fr['block_slip']['FaultTolerantStack']['SR']:.1f}%"],
    ]
    table(doc, ["故障注入子基准 (32 trials)", "普通闭环 StockClosedLoop SR", "FaultTolerantStack SR"], rows3, font_size=9)
    add_fig(doc, os.path.join(figs, "fig_f2d_bench_v1.png"), width_in=6.6, caption="图 10-1 Benchmark v1.0 雷达图、延迟敏感度曲线与故障自愈对比（固定锚点实测）")

    h2(doc, "10.3 LIBERO-plus 扩展与 RoboTwin 2.0 三任务冒烟")
    lib = json.load(open(os.path.join(M, "f2d", "p6_libero_plus_ext_results.json"), encoding="utf-8"))
    t_tb, t_l4 = lib["summary"]["tb_floor_textures"], lib["summary"]["level45_hard"]
    para(doc, f"LIBERO-plus 官方配置扩展（p6_libero_plus_ext.py，沿用 P6 相同 StateOracle 脚本策略以保证同口径对比，0 运行错误）：新增两组此前未测的官方 .bddl + 官方 .pruned_init 文件——地面/墙面/桌面混合纹理场景组 tb_floor_textures 成功 {t_tb['n_ok']}/{t_tb['n']}（SR={100*t_tb['SR']:.2f}%，成功平均仿真 {t_tb['sim_time_success_mean_s']:.2f}s）；官方难度等级 level45_hard 组成功 {t_l4['n_ok']}/{t_l4['n']}（SR={100*t_l4['SR']:.2f}%，成功平均仿真 {t_l4['sim_time_success_mean_s']:.2f}s）。")
    add_fig(doc, os.path.join(figs, "fig_f2d_external.png"), width_in=6.6, caption="图 10-2 左：LIBERO-plus 官方新配置 SR；右：RoboTwin 三个双臂任务第 30 步仿真渲染画面")

    rtj = json.load(open(os.path.join(M, "f2d", "robotwin", "smoke_results.json"), encoding="utf-8"))
    rrows = [[r["task"], "通过" if r["ok"] else "失败", f"{r['setup_s']:.1f}s", f"{r['wall_s']:.1f}s", f"{r['joint_delta_max']:.4f} rad", f"{r['sim_steps_s']:.2f}s"] for r in rtj]
    table(doc, ["RoboTwin 任务", "环境+30步+渲染", "环境加载耗时", "端到端 wall", "关节最大位移", "30步仿真耗时"], rrows, font_size=8.5)
    bullets(doc, [
        "环境移植难点与解决：RoboTwin 官方固定 torch 2.4.1+cu121，不支持 RTX 5090（sm_120）显卡；我们升级为 torch 2.7.1+cu128，并从源码重新编译了 CuRobo v0.7.8，warp-lang 严格保持官方 pin 1.12.0，安装并应用了官方 sapien 3.0.0b1 / mplib 0.2.1 补丁，资产经 hf-mirror 下载（embodiments.zip 220MB + objects.zip 3.74GB）。",
        "冒烟边界如实说明：本次完成的是“环境创建 + 资产加载 + 30 步物理推进 + head/腕部相机渲染”冒烟（CuRobo 初始化在环境 setup 中已通过），尚未做官方 play_once() 规划策略的闭环成功率评测。渲染时 SAPIEN 的 OIDN 去噪器报 unsupported device type: CUDA，因此上图是无去噪的 RT 噪点图（偏亮、有噪点，但场景物体清晰可辨），后续可切换 raster shader 或关闭 OIDN 获取干净渲染图。",
    ])


def add_f2d_ppt(prs, M, pg):
    figs = os.path.join(M, "figs")
    s = blank_slide(prs, "F2-D 家庭安全与延迟 Benchmark v1.0 冻结：全部达标", "哈希防篡改冻结 + 固定锚点/自进化池双轨种子 + 一键评分（416 trials 117s 跑完）+ 三维雷达图", pg)
    pg += 1
    add_pic_fit(s, os.path.join(figs, "fig_f2d_bench_v1.png"), 0.35, 1.25, 12.6, 4.0)
    add_box(s, 0.55, 5.3, 6.0, 1.7, "冻结机制与物理/延迟发现", [
        "manifest 自身 + 9 个代码文件 SHA256 自校验，all_ok=True；锚点种子永不动，扩充池独立",
        "延迟 rt_1.0 + think=0.5s：P1 普通伺服 SR 100%→0%，P2 延迟保护伺服保持 SR 100%（但 5/12 触及 30s 上限，AT=0）",
    ], fs_t=14.5, fs_b=11.5)
    add_box(s, 6.75, 5.3, 6.05, 1.7, "物理安全与故障自愈锚点", [
        "未过滤难布局下 P6 安全门峰值力中位 331N→68N、严重碰撞 100%→31%，但 SR 75%→64.6%（留给 F1-A v3 补齐）",
        "FaultTolerantStack 故障恢复：相机黑屏 25%→100%，块滑脱 0%→87.5%",
    ], fill_rgb=GREEN_BG, border_rgb=GREEN_BD, fs_t=14.5, fs_b=11.5)

    s = blank_slide(prs, "F2-D 外部基准扩展：LIBERO-plus 与 RoboTwin 2.0", "LIBERO-plus 官方两组新配置实跑；RoboTwin 2.0 三任务冒烟 3/3 通过（达标）", pg)
    pg += 1
    add_pic_fit(s, os.path.join(figs, "fig_f2d_external.png"), 0.35, 1.25, 12.6, 3.9)
    add_bullets(s, [
        "LIBERO-plus：tb_floor_textures 9/12 (75.0%)，level45_hard 11/12 (91.7%)，官方 bddl + 官方 init，0 运行错误（StateOracle 同口径脚本策略）。",
        "RoboTwin 2.0：beat_block_hammer / blocks_ranking_rgb / place_empty_cup 三任务环境创建、30 步物理推进与相机渲染全部通过；CuRobo 已在环境初始化阶段加载成功。",
        "技术移植与边界：RTX 5090 sm_120 需升 torch 2.7.1+cu128 并源码重编 CuRobo v0.7.8（warp-lang 保持官方 pin 1.12.0）；OIDN 去噪在 CUDA 设备报错故为原始 RT 噪点图，冒烟未跑 play_once 闭环策略评测。",
    ], x=0.55, y=5.15, w=12.2, h=1.85, font_size=12.5)
    return pg + 2
