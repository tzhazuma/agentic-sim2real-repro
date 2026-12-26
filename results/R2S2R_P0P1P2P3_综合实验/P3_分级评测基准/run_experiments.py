# -*- coding: utf-8 -*-
"""P3 分级评测基准全量实验驱动。

用法:
    python run_experiments.py all            # 顺序跑全部（约 15–20 分钟，单进程）
    python run_experiments.py levels         # 只跑 L0–L3 两策略
    python run_experiments.py bias           # 系统标定偏差曲线
    python run_experiments.py latency        # 动态移动目标延迟敏感性
结果增量写入 p3_benchmark_results.json（各 section 独立覆盖）。
"""
from __future__ import annotations

import json
import os
import platform
import sys
import time
from datetime import datetime

import mujoco
import numpy as np

import r2s2r_bench as B

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_JSON = os.path.join(OUT_DIR, "p3_benchmark_results.json")

T_GRID = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
BIAS_GRID = [0.0, 0.005, 0.01, 0.02, 0.03, 0.05]


def _load() -> dict:
    if os.path.exists(RESULTS_JSON):
        with open(RESULTS_JSON, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def _save(results: dict):
    tmp = RESULTS_JSON + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    os.replace(tmp, RESULTS_JSON)


def _compact(trials):
    keys = ["seed", "success", "single_block_in_basket_rate", "in_basket", "lifted", "disp_m",
            "basket_disp_m", "dropped", "disturbance", "sim_time_s", "wall_time_s",
            "final_bias_xy_m", "policy_info", "block_final_xy"]
    return [{k: t.get(k) for k in keys} for t in trials]


def _log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------- #
# 1) L0–L3 分级评测
# --------------------------------------------------------------------------- #
def section_levels(env: B.R2S2RBenchEnv, n_trials: int = 30) -> dict:
    _log("== levels: L0–L3 × 2 policies × %d seeds ==" % n_trials)
    policies = [B.policy_expert_openloop, B.policy_expert_hover_reobserve]
    out = {
        "configs": {lv: B.LEVELS[lv].to_dict() for lv in ("L0", "L1", "L2", "L3")},
        "seeds": list(range(n_trials)),
        "task": "dual",
        "by_level": {},
    }
    for lv in ("L0", "L1", "L2", "L3"):
        cfg = B.LEVELS[lv]
        out["by_level"][lv] = {}
        for pol in policies:
            t0 = time.time()
            trials = [B.run_trial(env, cfg, s, pol) for s in range(n_trials)]
            summ = B.summarize(trials)
            summ["trials"] = _compact(trials)
            out["by_level"][lv][pol.name] = summ
            _log(f"  {lv} {pol.name:24s}: dual={summ['dual_success_rate']:.3f} "
                 f"single={summ['single_block_in_basket_rate']:.3f} drop={summ['dropped_rate']:.3f} "
                 f"dist={summ['disturbance_rate']:.3f} wall={time.time()-t0:.1f}s")

    # --- 鲁棒性曲线与 AUC / 平均保留率 ---
    levels = ["L0", "L1", "L2", "L3"]
    xs = np.arange(len(levels), dtype=float)
    deriv = {}
    for pol in policies:
        y = np.array([out["by_level"][lv][pol.name]["dual_success_rate"] for lv in levels])
        ys = np.array([out["by_level"][lv][pol.name]["single_block_in_basket_rate"] for lv in levels])
        auc_trap = float(getattr(np, "trapezoid", None)(y, xs) / (len(levels) - 1)) if hasattr(np, "trapezoid") \
            else float(np.trapz(y, xs) / (len(levels) - 1))
        auc_mean = float(np.mean(y))
        auc_single = float(np.mean(ys))
        retention = float(np.mean(y[1:] / max(1e-9, y[0]))) if y[0] > 0 else 0.0
        deriv[pol.name] = {
            "dual_success_curve": [round(float(v), 4) for v in y],
            "single_in_basket_curve": [round(float(v), 4) for v in ys],
            "normalized_auc_trapezoid": round(auc_trap, 4),
            "mean_success_auc": round(auc_mean, 4),
            "mean_single_in_basket_auc": round(auc_single, 4),
            "mean_retention_vs_L0": round(retention, 4),
        }
    out["derived"] = deriv
    out["delta_hover_minus_openloop"] = {
        lv: round(out["by_level"][lv]["expert_hover_reobserve"]["dual_success_rate"]
                  - out["by_level"][lv]["expert_openloop"]["dual_success_rate"], 4)
        for lv in levels
    }
    return out


# --------------------------------------------------------------------------- #
# 2) 系统几何偏差（手眼标定误差）分级曲线
# --------------------------------------------------------------------------- #
def _critical(mags, rates, threshold: float = 0.5) -> dict:
    """线性插值找出成功率首次跌破 threshold 的偏差幅值。"""
    mags = [float(m) for m in mags]; rates = [float(r) for r in rates]
    for i in range(1, len(mags)):
        if rates[i - 1] >= threshold > rates[i]:
            r0, r1 = rates[i - 1], rates[i]
            t = (r0 - threshold) / max(1e-9, r0 - r1)
            return {"critical_m": round(mags[i - 1] + t * (mags[i] - mags[i - 1]), 5),
                    "critical_cm": round(100.0 * (mags[i - 1] + t * (mags[i] - mags[i - 1])), 3),
                    "bracket_m": [mags[i - 1], mags[i]], "threshold": threshold}
    return {"critical_m": None, "critical_cm": None, "bracket_m": None, "threshold": threshold}


def section_bias(env: B.R2S2RBenchEnv, n_main: int = 20, n_aux: int = 12) -> dict:
    _log("== bias sweep: %s m × 2 policies × %d seeds ==" % (BIAS_GRID, n_main))
    policies = [B.policy_expert_openloop, B.policy_expert_hover_reobserve]
    out = {"magnitudes_m": BIAS_GRID, "task": "dual", "seeds_main": list(range(n_main)),
           "curves": {}, "aux_pure_systematic": {}, "aux_closing_axis": {}}

    def mk(name, B_mag, noise_px, jitter, cont, geo=0.0, bias_xy=(0.0, 0.0)):
        return B.BenchConfig(name=name, perception_noise_px=noise_px, init_jitter_m=jitter,
                             geometry_error_ratio=geo, bias_magnitude_m=B_mag, bias_xy_m=bias_xy,
                             target_container_offset_m=cont, latency_ms=0.0, task="dual")

    # 主曲线: 小随机感知噪声(4px≈4.8mm) + 小幅摆放抖动, 纯系统偏差方向每 trial 随机
    out["config_template"] = mk("bias_main", 0.02, 4.0, 0.005, 0.005).to_dict()
    base_tpl = dict(noise_px=4.0, jitter=0.005, cont=0.005)
    for pol in policies:
        curve = []
        for bm in BIAS_GRID:
            cfg = mk(f"bias_{bm*100:.1f}cm", bm, **base_tpl)
            t0 = time.time()
            trials = [B.run_trial(env, cfg, s, pol) for s in range(n_main)]
            summ = B.summarize(trials)
            entry = {"bias_m": bm, "bias_cm": round(bm * 100, 2),
                     "dual_success_rate": round(summ["dual_success_rate"], 4),
                     "single_block_in_basket_rate": round(summ["single_block_in_basket_rate"], 4),
                     "dropped_rate": round(summ["dropped_rate"], 4),
                     "disturbance_rate": round(summ["disturbance_rate"], 4),
                     "mean_wall_time_s": summ["mean_wall_time_s"],
                     "success": summ["success"], "trials": _compact(trials)}
            curve.append(entry)
            _log(f"  main {pol.name:24s} B={bm*100:4.1f}cm: dual={entry['dual_success_rate']:.3f} "
                 f"single={entry['single_block_in_basket_rate']:.3f} ({time.time()-t0:.1f}s)")
        out["curves"][pol.name] = curve
    out["critical_bias_vs_50pct"] = {
        pol.name: _critical([e["bias_m"] for e in out["curves"][pol.name]],
                            [e["dual_success_rate"] for e in out["curves"][pol.name]], 0.5)
        for pol in policies
    }

    # 辅助 A: 纯系统偏差 (σ=0, 无抖动). 此时两次观测完全相同 -> 悬停复观测与开环理论等价, 只跑开环
    _log("== bias aux_pure_systematic (σ=0) × %d seeds ==" % n_aux)
    pure = []
    for bm in BIAS_GRID:
        cfg = mk(f"bias_pure_{bm*100:.1f}cm", bm, 0.0, 0.0, 0.0)
        trials = [B.run_trial(env, cfg, s, B.policy_expert_openloop) for s in range(n_aux)]
        summ = B.summarize(trials)
        pure.append({"bias_m": bm, "bias_cm": round(bm * 100, 2),
                     "dual_success_rate": round(summ["dual_success_rate"], 4),
                     "single_block_in_basket_rate": round(summ["single_block_in_basket_rate"], 4),
                     "success": summ["success"]})
        _log(f"  pure openloop B={bm*100:4.1f}cm: dual={pure[-1]['dual_success_rate']:.3f}")
    out["aux_pure_systematic"] = {
        "note": "σ=0 时两次观测相同，悬停复观测不能带来任何修正，因此只评测开环（两策略等价）",
        "curve": pure,
        "critical_bias_vs_50pct": _critical([e["bias_m"] for e in pure], [e["dual_success_rate"] for e in pure], 0.5),
    }

    # 辅助 B: 偏差方向固定在夹爪开合轴(x)的最坏情形 -> 直接量化抓取容差临界值
    _log("== bias aux_closing_axis (x 方向固定) × %d seeds ==" % n_aux)
    axis = []
    for bm in BIAS_GRID:
        cfg = mk(f"bias_x_{bm*100:.1f}cm", 0.0, 0.0, 0.0, 0.0, bias_xy=(bm, 0.0))
        trials = [B.run_trial(env, cfg, s, B.policy_expert_openloop) for s in range(n_aux)]
        summ = B.summarize(trials)
        axis.append({"bias_m": bm, "bias_cm": round(bm * 100, 2),
                     "dual_success_rate": round(summ["dual_success_rate"], 4),
                     "single_block_in_basket_rate": round(summ["single_block_in_basket_rate"], 4),
                     "success": summ["success"]})
        _log(f"  axis-x openloop B={bm*100:4.1f}cm: dual={axis[-1]['dual_success_rate']:.3f}")
    out["aux_closing_axis"] = {
        "note": "偏差沿夹爪开合轴(x)固定，无噪声无抖动；seed 仅改变局部微小扰动，主要反映确定性容差",
        "curve": axis,
        "critical_bias_vs_50pct": _critical([e["bias_m"] for e in axis], [e["dual_success_rate"] for e in axis], 0.5),
    }
    return out


# --------------------------------------------------------------------------- #
# 3) 动态移动目标延迟敏感性 (慢上层 × 快底层)
# --------------------------------------------------------------------------- #
def section_latency(env: B.R2S2RBenchEnv, n_trials: int = 20) -> dict:
    _log("== latency dynamic: %s s × 2 archs × %d seeds ==" % (T_GRID, n_trials))
    dyn_cfg = B.BenchConfig(
        name="dynamic_slide_slow_fast", perception_noise_px=3.0, init_jitter_m=0.015,
        geometry_error_ratio=0.0, bias_magnitude_m=0.0, target_container_offset_m=0.0,
        latency_ms=0.0, task="dynamic", dynamic={},
    )
    archs = {
        "openloop_slow": B.DynamicOpenLoopSlowPlanner,
        "slowplan_fastservo": B.DynamicSlowPlanFastServo,
    }
    out = {
        "task": "dynamic_slide_catch_and_place",
        "scenario": B.DYNAMIC_DEFAULT,
        "config": dyn_cfg.to_dict(),
        "T_grid_s": T_GRID,
        "seeds": list(range(n_trials)),
        "architectures": {k: [] for k in archs},
        "definitions": {
            "openloop_slow": "架构a: 上层每 T 秒规划一次, 观测延迟 T; 两次规划之间臂按旧目标盲走; 阶段切换也在规划时刻发生",
            "slowplan_fastservo": "架构b: 上层每 T 秒给出目标区域中心(观测延迟 T); 底层 33Hz 以 33ms 延迟新鲜观测在区域半径 R 内做局部视觉伺服; 阶段切换由底层规则完成",
        },
    }
    for arch, Pol in archs.items():
        for T in T_GRID:
            t0 = time.time()
            trials = []
            for s in range(n_trials):
                pol = Pol(T)
                trials.append(B.run_trial(env, dyn_cfg, s, pol, task="dynamic"))
            summ = B.summarize(trials)
            entry = {
                "T_plan_s": T, "T_plan_hz": round(1.0 / T, 2),
                "success_rate": round(summ["dual_success_rate"], 4),
                "grasp_rate": round(float(np.mean([t["lifted"]["yellow_block"] for t in trials])), 4),
                "in_basket_rate": round(float(np.mean([t["in_basket"]["yellow_block"] for t in trials])), 4),
                "mean_clipped_frac": round(float(np.mean([t["policy_info"].get("clipped_frac", 0.0) for t in trials])), 4),
                "mean_sim_time_s": summ["mean_sim_time_s"],
                "mean_wall_time_s": summ["mean_wall_time_s"],
                "success": summ["success"],
                "trials": _compact(trials),
            }
            out["architectures"][arch].append(entry)
            _log(f"  {arch:20s} T={T:4.2f}s: succ={entry['success_rate']:.2f} "
                 f"grasp={entry['grasp_rate']:.2f} clip={entry['mean_clipped_frac']:.2f} ({time.time()-t0:.1f}s)")
    out["critical_T_vs_50pct"] = {
        arch: _critical([e["T_plan_s"] for e in out["architectures"][arch]],
                        [e["success_rate"] for e in out["architectures"][arch]], 0.5)
        for arch in archs
    }
    # 额外: 下界 T=5s 的超慢上层在快伺服下 (超出 T_grid 的探针, 可选)
    return out


# --------------------------------------------------------------------------- #
def main():
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    results = _load()
    results["meta"] = {
        "title": "P3 R2S2R 分级评测基准 · 延迟敏感性 · 外部基准可行性",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "numpy": np.__version__, "mujoco": mujoco.__version__,
        "platform": platform.platform(),
        "scene_xml": B.XML_PATH,
        "scene": "07_put_block_inside_basket (白篮 0.33×0.39×0.10 m, 黄块/橙块, 双臂 PiPER)",
        "px_to_m": B.PX_TO_M, "tick_dt_s": B.TICK_DT, "tick_hz": round(1.0 / B.TICK_DT, 2),
        "baseline_note": "已知专家基线: 07 场景双块入篮率 σ=0≈90%, σ=9.7px≈70%, σ=20px≈20%（本评测为观测闭环+随机噪声重采样实现）",
    }
    env = B.R2S2RBenchEnv()
    t_all = time.time()
    if what in ("all", "levels"):
        results["levels"] = section_levels(env, 30); _save(results)
    if what in ("all", "bias"):
        results["bias_sweep"] = section_bias(env, 20, 12); _save(results)
    if what in ("all", "latency"):
        results["latency_dynamic"] = section_latency(env, 20); _save(results)
    _log(f"done in {time.time()-t_all:.1f}s -> {RESULTS_JSON}")


if __name__ == "__main__":
    main()
