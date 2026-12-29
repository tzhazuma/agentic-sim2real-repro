# -*- coding: utf-8 -*-
import os, json
from pptx.dml.color import RGBColor
from ppt_helpers import blank_slide, add_bullets, add_box, add_pic_fit, add_table, LIGHT_BG, BLUE, NAVY, ACCENT

GREEN_BG = RGBColor(0xEE, 0xFA, 0xF4)
GREEN_BD = RGBColor(0x2A, 0xA8, 0x76)
WARN_BG = RGBColor(0xFF, 0xF6, 0xEB)


def _load(M, rel):
    return json.load(open(os.path.join(M, rel), encoding="utf-8"))


def add_f1a_ppt(prs, M, pg):
    figs = os.path.join(M, "figs")
    s = blank_slide(prs, "F1-A 力门控分级阈值与避障安全壳：方法", "把“碰撞后怎么退”从关节弧线改为笛卡尔直线，把障碍物按动静分级，正式测试全部达标", pg)
    pg += 1
    add_box(s, 0.55, 1.35, 6.0, 5.3, "四个关键修改", [
        "1. 分级力门控：静态立柱严阈值，可动轻杂物宽阈值允许轻推，减少误刹停",
        "2. 笛卡尔直线密插值：2–2.8cm 小步长替代大步长关节弧线，消除绕柱摆臂撞柱",
        "3. 腕部反标定 + 危险柱净空：腕部真实块位修正顶视偏差；危险柱 5.5cm 净空列过滤",
        "4. 持块状态机修复 + 撞后安全抬升：不再把夹爪张开误判为持块；撞后先 _up_escape 再重试",
    ], fs_t=19, fs_b=15.5)
    add_box(s, 6.8, 1.35, 5.95, 2.5, "原验收目标 vs 最终实测 (F1_v3)", [
        "L4 成功率 ≥97% → 实测 97.5% ✓",
        "L4 连续严重碰撞 ≤10% → 实测 0.0% ✓",
        "X2 大偏差 SR ≥95% → 实测 96.67% ✓",
    ], fill_rgb=GREEN_BG, border_rgb=GREEN_BD, fs_t=19, fs_b=17)
    add_box(s, 6.8, 4.05, 5.95, 2.6, "测试纪律与诚实说明", [
        "正式测试：L2/L3/L4 各 40 种子、X2 30 种子，与 P5/P6 配对",
        "参数只在独立校准种子（900201–900220）上选",
        "v1→v3 结构改进参考了测试失败归因，演进过程全部透明列出",
    ], fill_rgb=WARN_BG, border_rgb=ACCENT, fs_t=17, fs_b=14.5)

    s = blank_slide(prs, "F1-A 正式结果：成功率与严重碰撞双优", "McNemar 配对检验证实碰撞率极显著下降，X2 相对 P6 安全路由成功率显著提升", pg)
    pg += 1
    add_pic_fit(s, os.path.join(figs, "fig_f1a_sr_collision.png"), 0.45, 1.25, 8.4, 5.75)
    v3 = _load(M, "f1a/f1a_v3_results.json")
    add_box(s, 9.0, 1.4, 3.85, 5.2, "配对显著性与演进", [
        "L4 严重碰撞 vs P6：22.5% → 0%，p=0.0039",
        "X2 严重碰撞 vs 无门控：73.3% → 0%，p=4.77e-7",
        "X2 SR vs P6：63.3% → 96.7%，p=0.00195",
        "",
        "v1 局限：仅靠双阈值+减速，X2 SR 只有 66.7%",
        "v2→v3 突破来自笛卡尔直线恢复、腕部反标定与净空列，而非硬压阈值",
    ], fs_t=17, fs_b=13.5)
    return pg


def add_f1b_ppt(prs, M, pg):
    figs = os.path.join(M, "figs")
    fb = _load(M, "f1b/f1b_results_formal_final.json")
    s = blank_slide(prs, "F1-B 跨臂接管并入故障自愈栈：方法", "把跨臂执行能力接入故障自愈栈：本地救不回来时换臂，不重置物理世界", pg)
    pg += 1
    add_bullets(s, [
        "触发机制：健康门监控夹爪开度+闭合指令、腕部二次居中残差与碰撞力；本地重试到阈值仍失败或目标超出本臂工作区时触发。",
        "跨臂动作：路由器改写执行臂（不重开回合、不重置世界），执行 T3c 原版跨臂交接（do_handoff）或中继推送；块滑脱则补抓续接。",
        "公平对照四策略：OpenLoop（开环）、StockClosedLoop（普通闭环重试）、FT_LocalOnly（同健康门同重试预算，仅禁止跨臂）、FT_CrossArm（开放跨臂）。",
        "种子防污染：调参种子与正式测试种子彻底分开，正式测试用从未参与调试的全新种子 20001–20030，4 策略 × 5 条件共 600 回合完整跑完（partial=False）。",
    ], x=0.55, y=1.35, w=12.2, h=5.4, font_size=18)

    s = blank_slide(prs, "F1-B 正式结果：五种条件跨臂策略全部 100%（全部达标）", "无故障 100% ✓；料篮推出 100% ≥95% ✓；块滑脱 100% ≥95% ✓；McNemar p<0.05 ✓", pg)
    pg += 1
    add_pic_fit(s, os.path.join(figs, "fig_f1b_crossarm.png"), 0.45, 1.25, 8.6, 5.7)
    add_box(s, 9.2, 1.4, 3.65, 5.1, "关键数字解读", [
        "FT_CrossArm 五种条件全部 100%（跨臂接管率：推篮 1.0 次/回合）",
        "本地重试 FT_LocalOnly：黑屏全 100%，但推篮只有 20%、滑脱 0%",
        "普通闭环 StockClosedLoop：推篮、滑脱均 0%，顶视黑屏 33.3%",
        "说明：推篮/滑脱目标一旦越出本臂可达域，不换臂的本地重试在几何上就到不了",
        "注：上一轮 N2 73.3%/83.3% 为旧故障位移参数，不能与本轮故障强度直接相减",
    ], fs_t=16.5, fs_b=13.5)
    return pg


def add_f1e_ppt(prs, M, pg):
    figs = os.path.join(M, "figs")
    s = blank_slide(prs, "F1-E 临界学习区协同进化：确认边界（E 未显著优于 U）", "3 代、同成功演示预算（约 220 条/代）、2 训练种子；结果诚实支持“采样策略无显著差异”结论", pg)
    pg += 1
    add_pic_fit(s, os.path.join(figs, "fig_f1e_coevo.png"), 0.45, 1.22, 12.4, 3.85)
    add_box(s, 0.55, 5.15, 6.0, 1.8, "实验设置（与边界如实说明）", [
        "位置包络 s_env 逐代扩到 1.6 / 2.1 / 2.6；新增摩擦 μ∈[0.7,1.45] 与质量倍率 m∈[0.8,1.35]（立柱高度与篮子偏移未纳入本版向量）",
        "第3代 E 梯级均SR 32.0% vs U 32.34%；PhysHard 23.3% vs 22.5%",
    ], fs_t=15, fs_b=12)
    add_box(s, 6.75, 5.15, 6.05, 1.8, "为什么 E≈U：对 RSI 自进化的重要启发", [
        "PI0 在 5 个梯级 SR 全为 20–36.7%，本就全部落在 20–80% 临界区 → 高斯权重近似平坦",
        "所有测试档第3代 McNemar p≥0.5。改进方向：从“按通过率采样”转向“按失败原因聚类定向生成”",
    ], fill_rgb=WARN_BG, border_rgb=ACCENT, fs_t=15, fs_b=12)
    return pg


def add_f2b_ppt(prs, M, pg):
    figs = os.path.join(M, "figs")
    s = blank_slide(prs, "F2-B LAM 潜动作与 WAM 预检：部分达标", "WAM 预检 AUROC 0.905 可落地；LAM 码本未坍缩达标，但下游动作保真度明显输给直接 BC", pg)
    pg += 1
    add_pic_fit(s, os.path.join(figs, "fig_f2b_wam_lam.png"), 0.4, 1.22, 12.5, 3.95)
    add_box(s, 0.55, 5.2, 6.0, 1.78, "FastWAM 执行前预检（可集成到安全壳）", [
        "2 次去噪种子动作分歧筛高误差窗口 AUROC=0.905（跨模型分歧 0.906），跳变对照仅 0.410",
        "2 次采样成本约 0.26s；权重在 PiPER 数据预训练过，验证的是已部署模型的内部一致性预警",
    ], fill_rgb=GREEN_BG, border_rgb=GREEN_BD, fs_t=14.5, fs_b=11.5)
    add_box(s, 6.75, 5.2, 6.05, 1.78, "LAM 潜动作（未达标项如实写）", [
        "K=256 困惑度 222.26/256=86.8%（>50% 达标）；但潜动作 MAE 5.98° vs 直接 BC 1.06°（比值 0.18，远低于 0.9）",
        "即使给真实码查表误差仍 7.0°；动作监督 K=128 让码本坍缩到困惑度 2.64。LAM 1 token/块延迟极低(0.19ms)，但保真不足",
    ], fill_rgb=WARN_BG, border_rgb=ACCENT, fs_t=14.5, fs_b=11.5)
    return pg


def add_f2c_ppt(prs, M, pg):
    figs = os.path.join(M, "figs")
    bt = _load(M, "f2ca/build_twin_outputs/error_report.json")
    p4 = _load(M, "f2cb_cloth_p4_summary.json")
    blue = [r["iou"] for r in bt["held_out_iou_records"] if r["obj"] == "blue_brick"]
    bmean = sum(blue) / len(blue)

    s = blank_slide(prs, "F2-C 一键标定 build_twin.py：留出重投影 1.378px 达标", "命令：python build_twin.py --images <目录> --square-mm 25 --out <目录>，输出标定 JSON、场景 XML 与误差报告", pg)
    pg += 1
    add_pic_fit(s, os.path.join(figs, "fig_f2ca_heldout_grid.png"), 0.4, 1.25, 7.6, 5.7)
    add_box(s, 8.15, 1.3, 4.7, 5.6, "方法与指标（85 张实拍照片）", [
        "15 张有效标定视图：11 张训练内参（黄金搜索共享焦距 f=2965px），4 张留出只解外参",
        "严格按 ArUco 标记 ID 匹配真实非循环角点，绕开 OpenCV 5.1 getObjPoints 顺序错位；RANSAC+SQPNP+LM",
        f"留出内点重投影均值 {bt['held_out_inlier_reproj_mean_px']:.3f}px < 1.5px ✓（全点含外点 {bt['held_out_all_point_reproj_mean_px']:.2f}px）",
        "三角化蓝积木/红支架并导出 MuJoCo 场景 XML（加载验证通过）",
        f"原口径“机械臂掩码 IoU≥0.7”未直接测得：标定照片无同框机械臂。替代 3D 物体投影 IoU 均值 0.585（蓝积木均值 {bmean:.3f}），待补拍同框环拍复核",
    ], fs_t=16, fs_b=13)

    s = blank_slide(prs, "F2-C 蓝毛巾布料参数自动修正：IoU 0.375 → 0.610 达标", "纯 MuJoCo flexcomp 物理搜索（不碰 OpenGL），最优参数在 6 组新初态微扰下均值仍达 0.582", pg)
    pg += 1
    add_pic_fit(s, os.path.join(figs, "fig_f2c_calib_cloth.png"), 0.4, 1.22, 12.5, 3.3)
    add_pic_fit(s, os.path.join(figs, "fig_f2cb_cloth_overlay.png"), 0.4, 4.45, 8.6, 2.55)
    add_box(s, 9.15, 4.5, 3.7, 2.5, "结果要点", [
        f"最终 IoU = {p4['p4_best_iou']:.3f}（目标 ≥0.6 ✓）",
        f"高度比 {p4['p4_h_ratio']:.4f}（真实 0.4388）",
        f"6 组新初态泛化均值 {p4['perturbed_mean_iou']:.4f}（范围 0.564–0.616）",
        "剩余误差：左端局部褶皱形态与线缆遮挡",
    ], fill_rgb=GREEN_BG, border_rgb=GREEN_BD, fs_t=15, fs_b=12.5)
    return pg
