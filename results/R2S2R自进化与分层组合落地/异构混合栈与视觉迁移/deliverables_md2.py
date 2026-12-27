# -*- coding: utf-8 -*-
"""Markdown report part 2: planners, hierarchical landing results, usage, next steps."""
import os, json
from build_deliverables import BR, E2_DIR, E1_DIR, pct


def build_md_part2(D, figs):
    L = []
    A = L.append
    A("## 五、分层组合落地实验")
    A("")
    A("### 5.1 顶层规划器真实推理对比")
    if D["lb"] and D["qw"]:
        lora_r = D["lb"]["lora"]["results"]; base_r = D["lb"]["base"]["results"]; qw_r = D["qw"]["results"]
        A("60 条统一任务集（prompt 格式与训练一致）的真实推理结果：")
        A("")
        A("| 规划器 | 语法合法率 | 语义正确率 | 精确匹配 | 平均 token / 延迟 |")
        A("|---|---|---|---|---|")
        A(f"| Llama-3.1-8B LoRA | {pct(sum(r['syntax_ok'] for r in lora_r)/60)} | {pct(sum(r['semantic_ok'] for r in lora_r)/60)} | {pct(sum(r['exact_ok'] for r in lora_r)/60)} | 23.5 token，批推理折算 {D['lb']['lora']['summary']['mean_gen_s_per_item']:.2f}s/条 |")
        A(f"| qwen3-vl-4b-instruct（零样本） | {pct(sum(r['syntax_ok'] for r in qw_r)/60)} | {pct(sum(r['semantic_ok'] for r in qw_r)/60)} | {pct(sum(r['exact_ok'] for r in qw_r)/60)} | 平均 HTTP 延迟 {D['qw'].get('mean_lat')}s（8 并发含排队） |")
        A(f"| Llama-3.1-8B 基座（未微调） | {pct(sum(r['syntax_ok'] for r in base_r)/60)} | {pct(sum(r['semantic_ok'] for r in base_r)/60)} | {pct(sum(r['exact_ok'] for r in base_r)/60)} | 29.2 token |")
        A("")
    A("在另一套 50 条双臂任务（含相对偏移、两步、跨臂交接）上：LoRA 语法/语义/精确匹配也是 **100%**（基座 28% / 14%），平均 32.0 token，148 GPU0 批推理 0.415 s/条、峰值显存 17.92 GB（跑完进程退出释放显存，不占用共享卡）。紧凑 DSL 相比让模型直接回归关节角或输出长 JSON，token 少一个数量级，且错误能被语法与规则引擎在物理执行前拦截。")
    A("")
    A("### 5.2 双臂全栈分层系统端到端结果")
    A("")
    A("| 条件 | B1 VLM+开环 | Oracle DSL+开环 | B2 Oracle DSL+闭环 | H_full 完整分层 |")
    A("|---|---|---|---|---|")
    A("| 干净（各 50 条） | 80% (40/50) | 80% (40/50) | **100% (50/50)** | **100% (50/50)** |")
    A("| 干扰（眩光+噪声+1.0–1.8cm 标定偏差） | 66% (33/50) | 66% (33/50) | **96% (48/50)** | **96% (48/50)** |")
    A("")
    A("五类细分（每类 10 条）：干净开环前四类全对但跨臂交接 **0/10**，闭环五类全 **10/10**；干扰开环为 `9, 9, 8, 7, 0`，闭环为 `10, 10, 10, 9, 9`。所有执行坐标都来自渲染图像感知（真值只用于最终判分）。闭环代价为每条平均视觉观测 1.0 → 3.6 次，仿真时间 8.40s → 9.54s（干净）/ 9.69s（干扰）。")
    A("")
    A("跨臂交接是提升最大的环节（0/40 → 38/40）：开环固定交接位失败是因为 L 臂搬运中块相对夹爪下沉 2–3 cm，R 夹爪在固定高度只碰到盒顶。闭环用 L 臂本体感知（TCP FK + 工具偏移）估计块中心、R 腕相机交叉校验，再用指垫接触探测确认夹稳后 L 才松手。抓取与投放阶段的确认均以图像为主，交接因两夹爪遮挡镜头使用接触信号（真机对应力/触觉传感器）。")
    A("")
    A(f"![E2 总体成功率]({os.path.join(E2_DIR, 'figs', 'fig_success_overall.png')})")
    A("")
    A(f"![E2 分类成功率]({os.path.join(E2_DIR, 'figs', 'fig_success_by_category.png')})")
    A("")
    A(f"![干扰交接开环失败vs闭环成功]({os.path.join(E2_DIR, 'figs', 'compare_handoff_disturbed.png')})")
    A("")
    A("闭环剩余 2 条失败机理清晰：① `ht_32` 相对偏移的参照物白篮坐标仍取自带 1.0–1.8 cm 偏差的顶视估计，投放擦线误差 3.02 cm（阈值 3.00 cm）；② `ht_43` 交接闭合未夹稳（1/10）。对应改进很直接：容器上方也做腕部边界复观测（E3 已验证腕部拟合篮心误差不随全局偏差增长），以及给交接阶段加整段重试。")
    A("")
    A("### 5.3 异构底层混合栈：神经策略与规则伺服如何组合（60 任务）")
    if "bc_init" in D["hyb"]:
        hb = D["hyb"]["bc_init"]["summary"]
        A("在相同的 60 个任务（30 入篮 PLACE_IN 跨中等/宽分布，30 桌面放置 PLACE_AT 含 ABS 坐标与左区域）上对比不同底层组合：")
        A("")
        A("| 底层配置 | 干净成功率 | 偏差+眩光成功率 | 干净平均仿真时间 | 兜底与监控指标（干净） |")
        A("|---|---|---|---|---|")
        for ck, cn in [("B1_ik_openloop", "B1 纯开环 IK"), ("B2_ik_closedloop", "B2 闭环视觉伺服 IK"), ("P_policy_only", "纯神经策略（bc_init 纯视觉）"), ("H_router_hybrid", "混合栈：路由+策略优先+视觉监控+IK 兜底"), ("H_all_policy_first_hybrid", "混合栈：无路由全策略优先+IK 兜底")]:
            c0, c1 = hb[f"oracle|clean"][ck], hb[f"oracle|bias2cm_glare"][ck]
            extra = f"兜底 {c0['n_fallback']} 次，救回 {c0['n_rescued']} 次" if "n_fallback" in c0 else (f"监控精确率 {pct(c0['monitor_precision'])} / 召回 {pct(c0['monitor_recall'])}" if "monitor_precision" in c0 else "")
            A(f"| {cn} | {c0['n_ok']}/{c0['n']} ({pct(c0['success_rate'])}) | {c1['n_ok']}/{c1['n']} ({pct(c1['success_rate'])}) | {c0['sim_time_mean_s']:.2f}s | {extra} |")
        A("")
        bl = hb.get("base_llama|clean")
        if bl:
            A(f"同一底层换成基座 Llama 的真实规划输出（语法/结构不通过的指令直接拦截）后：闭环 IK 端到端从 88.3% 掉到 **{pct(bl['B2_ik_closedloop']['success_rate'])}**，混合栈从 88.3% 掉到 **{pct(bl['H_router_hybrid']['success_rate'])}**。这些失败来自把区域 `left_area` 错写成容器、乱加额外 `PLACE_IN` 等规划/格式错误——证明底层控制再强也救不了错计划，顶层必须用 LoRA 微调或足够强的 VLM 加规则校验。")
        A("")
        A("纯策略在 60 任务上只有 26.7%，主要因为它是为“入篮”训练的，没有学过桌面任意坐标/区域放置（`PLACE_AT` 30 条全失败），而且在宽分布下纯视觉估计误差让它漏抓；一旦用路由器把 `PLACE_AT` 交给闭环 IK、只把 `PLACE_IN` 交给策略，混合栈干净条件直接拉到 88.3%。而当监控器漏报（干扰下出现个别把擦边入篮判为到位的假阳性）时，少量失败不会被兜底救起，这也是后续要补的视觉复检改进点。")
    if "E_r3" in D["hyb"] or "U_r3" in D["hyb"] or "obsft" in D["hyb"]:
        A("")
        A("换入进化后或微调后的底层策略权重，在同一 60 任务混合栈上的表现（配对比较）：")
        A("")
        A("| 策略权重版本 | 纯策略成功率（干净） | 混合栈路由干净 | 混合栈偏差+眩光 | 混合栈平均仿真时间（干净） | 干净兜底次数 |")
        A("|---|---|---|---|---|---|")
        for pk, pn in (("bc_init", "初始策略 bc_init"), ("U_r3", "U 均匀进化 r3"), ("E_r3", "E 失败定向进化 r3"), ("obsft", "观测噪声微调策略")):
            if pk in D["hyb"]:
                s = D["hyb"][pk]["summary"]
                c0, c1 = s["oracle|clean"], s["oracle|bias2cm_glare"]
                A(f"| {pn} | {c0['P_policy_only']['n_ok']}/{c0['P_policy_only']['n']} ({pct(c0['P_policy_only']['success_rate'])}) | {c0['H_router_hybrid']['n_ok']}/{c0['H_router_hybrid']['n']} ({pct(c0['H_router_hybrid']['success_rate'])}) | {c1['H_router_hybrid']['n_ok']}/{c1['H_router_hybrid']['n']} ({pct(c1['H_router_hybrid']['success_rate'])}) | {c0['H_router_hybrid']['sim_time_mean_s']:.2f}s | {c0['H_router_hybrid'].get('n_fallback', '—')} |")
        A("")
        hps_p = os.path.join(BR, "hybrid_paired_stats.json")
        if os.path.exists(hps_p):
            hps = json.load(open(hps_p, encoding="utf-8"))
            e_s = hps["E_r3_vs_bc_init"]["clean|policy_only_PLACE_IN_30"]
            o_s = hps["obsft_vs_bc_init"]["clean|policy_only_PLACE_IN_30"]
            e_m = hps["E_r3_vs_bc_init"]["clean|hybrid_router_all60"]["other_only_ok_vs_bc_only_ok"]
            A(f"统计显著性（配对 McNemar 精确检验）：在 30 个入篮 PLACE_IN 任务上，纯策略技能的成功率提升是显著的——E_r3 相对初始 bc_init 为 **22/30 vs 16/30（{e_s['other_only_ok_vs_bc_only_ok']['first_only']} 胜 0 负，p={e_s['other_only_ok_vs_bc_only_ok']['p']}）**；E_r3+噪声微调为 **24/30 vs 16/30（8 胜 0 负，p={o_s['other_only_ok_vs_bc_only_ok']['p']}）**。整栈混合成功率提升幅度较小（p={e_m['p']}，不显著，因为底层闭环 IK 兜底已把成功率天花板抬到 88–90%），其明确收益体现在**兜底调用减半与执行时间缩短**。")
            A("")
            b_h = D["hyb"]["bc_init"]["summary"]["oracle|clean"]["H_router_hybrid"]
            parts = []
            for pk, pn in (("U_r3", "均匀进化 U_r3"), ("E_r3", "失败定向进化 E_r3"), ("obsft", "自进化+噪声微调")):
                if pk in D["hyb"]:
                    h = D["hyb"][pk]["summary"]["oracle|clean"]["H_router_hybrid"]
                    parts.append(f"{pn} 的 PLACE_IN 策略阶段成功率 **{pct(h['policy_stage_success_rate'])}**（初始 {pct(b_h['policy_stage_success_rate'])}），全栈干净成功率 {pct(h['success_rate'])}、兜底 {h['n_fallback']} 次（初始 {b_h['n_fallback']} 次）、平均仿真时间 {h['sim_time_mean_s']:.2f}s（初始 {b_h['sim_time_mean_s']:.2f}s）")
            A("关键对比：" + "；".join(parts) + "。可以看到自进化让神经策略在入篮技能上更可靠，从而减少对底层兜底的触发次数并缩短整链时间；干扰条件下不同权重因视觉监控误报/漏报差异略有波动，如实列在表中。")
            A("")
        if figs.get("hybrid_compare"):
            A(f"![混合栈不同策略权重对比]({figs['hybrid_compare']})")
            A("")
    A("## 六、论文思路如何被利用到我们的框架里")
    A("")
    A("- **紧凑 DSL + 规则引擎代替大 VLA 直接出关节角**：本轮实测证明让 VLM 输出 2–6 行紧凑语言、几何交给规则引擎解码，可以把规划准确率推到 100%、规划延迟压到亚秒。接下来可以把 DSL 进一步离散 token 化（技能 ID + 参数量化成几十个专用 token），接流式解码实现“边出 token 边做几何预计算/机械臂预对齐”，压缩首动作延迟。")
    A("- **眼在手上相对伺服支撑 Real2Sim2Real 闭环**：不要求用户在家/实验室做复杂全局标定，只要扫描环境在仿真里生成初始场景（我们前面已跑通从实验室照片/视频批量建模出 MuJoCo 场景），再用局部视觉伺服消掉建模/定位误差，让仿真评测与真机部署更一致。")
    A("- **场景与模型共同自进化**：失败地图指导的数据扩充已在 5 种子下验证能更快突破宽分布和 OOD 瓶颈；难度阶梯 D(s) 可以接成“评测任务池随模型通过率自动加难”的机制，形成模型—场景—评测的循环。")
    A("- **分层 Harness 的意义**：本轮对比直接显示“无脑让神经网络先试”与“按任务能力路由+视觉监控兜底”的差别——后者省 36% 仿真时间且成功率相当。真机安全场景里路由器还能充当安全护栏（超出工作空间/力矩包络的动作直接交给规则控制器或拒绝执行）。")
    A("- **LAM（潜在动作模型）的位置**：LAM 从视频学潜在动作表示，适合放在“视频输入 → 动作嵌入/规划”的位置：先用无标注视频预训练 LAM 编码器和解码器，再用少量真机演示或仿真轨迹把 latent action 对齐到我们的紧凑 DSL 或底层控制指令，缓解家庭场景真机标注稀缺。")
    A("")
    A("## 七、下一步实验计划")
    A("")
    A("**不需要去实验室就能做的（推荐按顺序推进）：**")
    A("1. **视觉在环 DAgger（把视觉前端直接放进训练闭环）**：本轮观测噪声微调只加了高斯噪声，未模拟夹持锁定的系统性偏移。下一步训练策略采集 rollout 时直接使用我们的视觉前端估计值生成观测，让策略在真实视觉误差分布下学习纠正，目标把纯视觉 `E_hard` 从当前 65% 提升到 90% 以上。")
    A("2. **补容器腕部复观测与交接整段重试**：把 E2 剩余两处失败机理对应的改进实现到 `hierarchical_agent.py` 里，在扰动条件重跑 400 条验证能否从 96% 升到 98–100%。")
    A("3. **更真实的物理扰动与外部 benchmark 接入**：在 MuJoCo 场景中加入真实 3D 遮挡物、摩擦与质量随机化（目前是像素级斑块+噪声），并接入 LIBERO-Plus / RoboTwin 的任务扰动维度做外部泛化评测；统一记录成功率、首次完成时间、监控漏报率、兜底率与控制周期延迟。")
    A("4. **DSL 离散 token 化与流式解码实验**：把现有 DSL 映射为 16–64 个专用 token，微调对比字符 BPE 的 token 数、首 token 延迟与端到端完成时间，并测试逐 token 触发规则引擎几何预计算。")
    A("")
    A("**回到实验室做真机时的最小动作清单：**")
    A("1. 离线一次性标定腕部相机相对法兰的安装外参（用已知尺寸的标准件即可，无需全场大标定）；")
    A("2. 扫描桌面生成初始 MuJoCo 场景（复用现有照片/视频自动建模管线），采集 20–30 条遥操作演示；")
    A("3. 真机跑分层闭环栈收集失败 → 回流仿真复现并扩充数据 → 后训练微调 → 真机再测，闭环验证自进化收敛。")
    A("")
    A("## 八、交付文件索引")
    A("")
    A("- `免实验室相对视觉伺服_E3/`：E3 报告、550 次试验 JSON、全套图与复现脚本。")
    A("- `分层组合落地_HierarchicalStack/`：E2 报告、`hierarchical_stack_results.json`（400 条）、`scripts/hierarchical_agent.py`、场景与对比图。")
    A("- `P2_自进化_DAgger低方差/`：E1 结果 JSON、`ckpts/` 内 10 个种子 r3 权重与 best 权重、训练与评测脚本、4 张图。")
    A("- 异构混合栈与多规划器对比代码在 `piper_hier_bridge/`（同步至 GitHub 仓库对应目录），包含 `hybrid_stack.py`、`ik_servo_skill.py`、`vision_policy_runner.py`、`run_hybrid_eval.py`、60 任务结果与观测噪声微调权重及脚本。")
    return L
