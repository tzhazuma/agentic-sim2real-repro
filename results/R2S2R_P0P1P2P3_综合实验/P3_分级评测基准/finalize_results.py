# -*- coding: utf-8 -*-
"""把外部基准探测结果 (external_benchmark_probe.json) 合并进 p3_benchmark_results.json，
并生成派生结论（临界值、跨档保留、外部基准可行性评估）。"""
from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "p3_benchmark_results.json")
PROBE = os.path.join(HERE, "external_benchmark_probe.json")


def build_external():
    probe = json.load(open(PROBE, encoding="utf-8")) if os.path.exists(PROBE) else {}
    hosts = probe.get("hosts", {})
    fup = probe.get("followup_depth2_probe", {})

    def pkgs_of(host):
        found = {}
        for py, rec in fup.get(host, {}).get("pythons", {}).items():
            for k, v in (rec.get("found") or {}).items():
                if v:
                    found.setdefault(k, []).append({"python": py, "version": rec.get("ver")})
        return found

    found_148 = pkgs_of("10.19.138.148")
    found_149 = pkgs_of("10.19.138.149")

    assessment = {
        "summary": (
            "只做单层 ls + 顶层 venv 的 find_spec 轻量探测（无递归 find、无下载/安装、无仿真启动）。"
            "10.19.138.149 上已具备 LIBERO-PRO、LIBERO-Plus（robosuite 1.4.1 / MuJoCo 3.x，独立 venv）"
            "以及 IsaacLab/RUABench（/data/tangzh/ruabench/venv-isaac，isaaclab+gymnasium）；"
            "未发现 SAPIEN/ManiSkill、RoboTwin、RoboDreamer、robocasa、metaworld、rlbench、pybullet、dm_control。"
            "10.19.138.148 无任何机器人仿真/基准环境（顶层均为 kedaya/模型服务 venv），且根盘仅余 ~9.5G。"
            "149 根盘仅余 ~5.2G（100% 使用）、/data 余 ~139G，新装大资产只能放 /data/tangzh。"
        ),
        "hosts": {
            "10.19.138.148": {
                "connected": hosts.get("10.19.138.148", {}).get("connected"),
                "gpus": hosts.get("10.19.138.148", {}).get("gpus"),
                "disk": hosts.get("10.19.138.148", {}).get("disk"),
                "packages_found": found_148,
                "top_dirs": {d: rec.get("entries", [])[:40] for d, rec in hosts.get("10.19.138.148", {}).get("dirs", {}).items()},
                "note": "无 /data 分区；/home/tangzh 顶层为 kedaya 业务、模型与各 venv（exp23/venv312、kdy-h3/venv、specdec/vllm_env 等），候选机器人包全部未安装。",
            },
            "10.19.138.149": {
                "connected": hosts.get("10.19.138.149", {}).get("connected"),
                "gpus": hosts.get("10.19.138.149", {}).get("gpus"),
                "disk": hosts.get("10.19.138.149", {}).get("disk"),
                "packages_found": found_149,
                "top_dirs": {d: rec.get("entries", [])[:50] for d, rec in hosts.get("10.19.138.149", {}).get("dirs", {}).items()},
                "note": "/data/tangzh 顶层有 IsaacLab、LIBERO-plus-main、liberoplus_venv、roma_libero_pro、ruabench、r2s2r、r2s2r_bench、skydive_lab 等既有工程。",
            },
        },
        "benchmarks": [
            {
                "name": "LIBERO-PRO", "status": "已安装可用", "host": "10.19.138.149",
                "paths": ["/data/tangzh/roma_libero_pro/sim_env (Python 3.11.18)"],
                "detected": ["robosuite", "libero", "mujoco", "gym", "bddl"],
                "required_resources": ["1×RTX 5090（EGL 渲染）", "已有资产与配置，无需下载"],
                "cost": "低",
                "note": "robosuite/MuJoCo 系，与 RUABench 实时延迟协议已有适配经验（r2s2r_bench 目录可见 liberoplus_cfg 与 sim_server 日志）。",
            },
            {
                "name": "LIBERO-Plus", "status": "已安装可用", "host": "10.19.138.149",
                "paths": ["/data/tangzh/liberoplus_venv (Python 3.11.18)", "/data/tangzh/LIBERO-plus-main", "/data/tangzh/liberoplus_dl"],
                "detected": ["robosuite", "mujoco", "gym"],
                "required_resources": ["1×RTX 5090", "资产已解压约 9.5 GB"],
                "cost": "低",
                "note": "同属 robosuite/MuJoCo 系；与 LIBERO-PRO 独立 venv，不能混用。",
            },
            {
                "name": "IsaacLab / RUABench", "status": "已安装但运行时重", "host": "10.19.138.149",
                "paths": ["/data/tangzh/ruabench/venv-isaac (Python 3.11.18)", "/data/tangzh/IsaacLab", "/data/tangzh/ruabench"],
                "detected": ["isaaclab", "gymnasium"],
                "required_resources": ["RTX 5090（RTX 光追）", "Isaac Sim 启动/着色器编译需数分钟", "仅 /data 余 ~139 GB"],
                "cost": "高",
                "note": "跨引擎（Isaac）泛化验证可行，但仅适合少量任务、独占 GPU；不适合高频/批量评测。",
            },
            {
                "name": "ManiSkill (SAPIEN)", "status": "未安装", "host": "建议 10.19.138.149 /data",
                "paths": [],
                "detected": [],
                "required_resources": ["pip install mani_skill + sapien 及资产（数 GB）", "Vulkan/EGL + GPU", "写入 /data（~139 GB 余量）"],
                "cost": "中",
                "note": "两台服务器顶层 venv 均未发现 sapien/mani_skill；148 根盘余 ~9.5 GB，不宜安装。",
            },
            {
                "name": "RoboTwin", "status": "未安装", "host": "建议 10.19.138.149 /data",
                "paths": [],
                "detected": [],
                "required_resources": ["SAPIEN + 大量场景/资产（通常 10+ GB）", "GPU 渲染"],
                "cost": "中–高",
                "note": "未发现任何 RoboTwin 目录或包；资产体量与磁盘余量需先评估。",
            },
            {
                "name": "RoboDreamer / 视频生成规划类", "status": "未安装", "host": "不建议在本轮接入",
                "paths": [],
                "detected": [],
                "required_resources": ["需下载视频扩散模型权重（数十 GB 级）", "推理 GPU 显存/时间开销大"],
                "cost": "高",
                "note": "服务器上未发现 robodreamer 相关目录或包；磁盘余量不足，暂不建议。",
            },
        ],
        "probe_raw_file": "external_benchmark_probe.json",
    }
    return {"probe": probe, "assessment": assessment}


def failure_modes(trials):
    fails = [t for t in trials if not t["success"]]
    return {
        "n_fail": len(fails),
        "orange_not_lifted": int(sum(1 for t in fails if not t["lifted"]["orange_block"])),
        "yellow_not_lifted": int(sum(1 for t in fails if not t["lifted"]["yellow_block"])),
        "basket_knocked_gt15mm": int(sum(1 for t in fails if (t.get("basket_disp_m") or 0) > 0.015)),
        "dropped_after_lift": int(sum(1 for t in fails if t["dropped"])),
    }


def main():
    res = json.load(open(RESULTS, encoding="utf-8"))
    if "levels" in res:
        res["levels"]["failure_modes"] = {
            L: {pk: failure_modes(res["levels"]["by_level"][L][pk]["trials"]) for pk in res["levels"]["by_level"][L]}
            for L in res["levels"]["by_level"]
        }
    if "bias_sweep" in res:
        bs = res["bias_sweep"]
        res["bias_sweep"]["failure_modes"] = {
            pk: [failure_modes(e["trials"]) for e in bs["curves"][pk]] for pk in bs["curves"]
        }
    res["external_benchmarks"] = build_external()
    # 关键派生结论汇总
    key = {}
    if "levels" in res:
        key["levels"] = {
            "dual_success": {pk: res["levels"]["derived"][pk]["dual_success_curve"] for pk in res["levels"]["derived"]},
            "auc": {pk: res["levels"]["derived"][pk]["normalized_auc_trapezoid"] for pk in res["levels"]["derived"]},
            "mean_retention_vs_L0": {pk: res["levels"]["derived"][pk]["mean_retention_vs_L0"] for pk in res["levels"]["derived"]},
            "delta_hover_minus_openloop": res["levels"]["delta_hover_minus_openloop"],
        }
    if "bias_sweep" in res:
        bs = res["bias_sweep"]
        key["bias_critical_50pct_cm"] = {
            "main_mixed": {k: v["critical_cm"] for k, v in bs["critical_bias_vs_50pct"].items()},
            "pure_systematic_openloop": bs["aux_pure_systematic"]["critical_bias_vs_50pct"]["critical_cm"],
            "closing_axis_x_openloop": bs["aux_closing_axis"]["critical_bias_vs_50pct"]["critical_cm"],
        }
        key["bias_curves_dual_success"] = {
            "main_mixed": {pk: [e["dual_success_rate"] for e in bs["curves"][pk]] for pk in bs["curves"]},
            "pure_systematic_openloop": [e["dual_success_rate"] for e in bs["aux_pure_systematic"]["curve"]],
            "closing_axis_x_openloop": [e["dual_success_rate"] for e in bs["aux_closing_axis"]["curve"]],
            "bias_cm": [e["bias_cm"] for e in bs["curves"]["expert_openloop"]],
        }
    if "latency_dynamic" in res:
        lat = res["latency_dynamic"]
        key["latency_dynamic"] = {
            "T_grid_s": lat["T_grid_s"],
            "success": {a: [e["success_rate"] for e in lat["architectures"][a]] for a in lat["architectures"]},
            "grasp": {a: [e["grasp_rate"] for e in lat["architectures"][a]] for a in lat["architectures"]},
            "clipped_frac_fastservo": [e["mean_clipped_frac"] for e in lat["architectures"]["slowplan_fastservo"]],
            "critical_T_50pct_s": {a: lat["critical_T_vs_50pct"][a]["critical_m"] for a in lat["critical_T_vs_50pct"]},
            "theory": "架构b 区域半径 R=0.12m、滑速 v≈0.06m/s：漂移上限 2vT ≤ R ⇒ T* ≈ R/(2v) = 1.0 s；架构a 抓取容差 tol_x≈0.018m ⇒ T* ≈ tol_x/v ≈ 0.30 s",
        }
    res["derived_key_numbers"] = key
    res["figures"] = ["fig1_levels_robustness.png", "fig2_bias_latency.png"]
    res["report"] = "P3分级评测报告.md"
    tmp = RESULTS + ".tmp"
    json.dump(res, open(tmp, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    os.replace(tmp, RESULTS)
    print(json.dumps(key, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
