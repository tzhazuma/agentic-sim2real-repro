# -*- coding: utf-8 -*-
import json, os, sys, platform, socket, time, subprocess
import numpy as np
import torch, mujoco

LOGS = "/tmp/r2s2r_t1_148/logs"
sys.path.insert(0, "/tmp/r2s2r_t1_148")


def load(name):
    p = os.path.join(LOGS, name)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def slim_ppo(log):
    if log is None:
        return None
    it = log.get("iters", [])
    keys = ["iter", "env_steps", "rollout_success_rate", "recent_ep_return_mean", "recent_ep_len_mean",
            "recent_success_rate_last50", "policy_loss", "value_loss", "approx_kl", "clip_frac", "entropy",
            "log_std_mean", "rollout_wall_s", "update_wall_s", "peak_cuda_mem_mb"]
    return {
        "config": log.get("config"),
        "init": log.get("init"),
        "gpu": log.get("gpu"), "torch": log.get("torch"), "peak_cuda_mem_mb": log.get("peak_cuda_mem_mb"),
        "total_env_steps": log.get("total_env_steps"), "wall_s": log.get("wall_s"),
        "iters": [{k: r.get(k) for k in keys} for r in it],
        "eval": log.get("eval"),
        "final_eval": {k: v for k, v in (log.get("final_eval") or {}).items() if not k.endswith("_fails")},
    }


def slim_bc(log):
    if log is None:
        return None
    return {
        "n_samples": log.get("n_samples"), "n_train": log.get("n_train"), "n_val": log.get("n_val"),
        "epochs": [{k: r.get(k) for k in ("epoch", "train_mse", "val_mse", "transitions_seen", "eval_train", "eval_hard")} for r in log.get("epochs", [])],
        "eval": log.get("eval", {}),
        "final_eval": {k: v for k, v in (log.get("final_eval") or {}).items() if not k.endswith("_fails")},
        "residual_std5": log.get("residual_std5"), "wall_s": log.get("wall_s"),
        "gpu": log.get("gpu"), "torch": log.get("torch"), "peak_cuda_mem_mb": log.get("peak_cuda_mem_mb"),
    }


def main():
    demo_meta = load("demos_base_meta.json")
    if demo_meta is None:
        p = "/tmp/r2s2r_t1_148/data/demos_base_meta.json"
        if os.path.exists(p):
            demo_meta = json.load(open(p))
    bc = load("bc.json")
    ppo_pure = load("ppo_pure.json")
    ppo_bc = load("ppo_bc.json")
    ppo_bc_g = load("ppo_bc_gentle.json")
    evo_hard = load("evolve_hard.json")
    evo_stress = load("evolve_stress.json")
    bc_stress_eval = load("bc_stress_eval.json")

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    smi = ""
    try:
        smi = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version", "--format=csv,noheader"],
            text=True).strip()
    except Exception as e:
        smi = str(e)
    host = socket.gethostname()
    summary = {
        "meta": {
            "title": "P2: BC / PPO / BC+PPO / failure-targeted self-evolution on RTX 5090 (GPU2) at 10.19.138.148",
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "hostname": host, "platform": platform.platform(), "python": sys.version.split()[0],
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "torch": torch.__version__, "torch_cuda": torch.version.cuda,
            "cuda_available": bool(torch.cuda.is_available()), "gpu_name_seen_by_torch": gpu_name,
            "nvidia_smi": smi,
            "mujoco": mujoco.__version__, "numpy": np.__version__,
            "peak_cuda_mem_MB": {
                "bc": (bc or {}).get("peak_cuda_mem_mb"),
                "ppo_pure": (ppo_pure or {}).get("peak_cuda_mem_mb"),
                "ppo_bc": (ppo_bc or {}).get("peak_cuda_mem_mb"),
                "ppo_bc_gentle": (ppo_bc_g or {}).get("peak_cuda_mem_mb"),
            },
            "wall_s": {
                "bc": (bc or {}).get("wall_s"),
                "ppo_pure": (ppo_pure or {}).get("wall_s"),
                "ppo_bc": (ppo_bc or {}).get("wall_s"),
                "ppo_bc_gentle": (ppo_bc_g or {}).get("wall_s"),
                "evolve_hard": (evo_hard or {}).get("wall_s"),
                "evolve_stress": (evo_stress or {}).get("wall_s"),
            },
        },
        "environment": {
            "scene_xml": "/tmp/r2s2r_t1_148/assets/07_scene.xml (PiPER dual-arm, left arm controlled; single yellow_block -> white_basket)",
            "decision_step_sim_s": 0.08, "physics_dt_s": 0.002, "substeps_per_decision": 40,
            "max_decision_steps_per_episode": 150, "max_sim_time_s": 12.0,
            "obs_dim": 27, "action_dim": 6,
            "obs": ["L joint qpos(6)", "L joint qvel*0.1(6)", "L_tcp xyz(3)", "gripper open frac(1)",
                    "block - tcp xyz(3)", "basket - tcp xy(2)", "basket xy(2)", "block z(1)",
                    "block yaw(1)", "prev gripper cmd(1)", "jaw yaw ref(1)"],
            "action": ["dx dy dz = a*0.015 m added to EE reference (clipped x[-0.42,0.26], y[-0.22,0.22], z[0.035,0.30])",
                       "gripper cmd = 0.5+0.5*a4 (0 closed .. 1 open)",
                       "jaw yaw target = a5*45 deg", "a6 reserved"],
            "low_level": "warm-started damped-least-squares IK (mj_kinematics + mj_jacSite, 22 iters, w_rot=0.05) -> position servo ctrl",
            "reward": "per step: -1.2*dist(tcp, block) - 0.01; once +2 when block lifted >6cm while gripper closed; while holding: delta of (-1.5*dist(block, basket drop point (bx,by,0.125))); +10 on success; -2 if block leaves table; success = block center inside basket inner cavity (|dx|<0.135, |dy|<0.155), 0<z<0.085, basket upright, released, low speed",
            "randomization_train": {"block_x": [-0.25, -0.13], "block_y": [-0.07, 0.09], "block_yaw_deg": [-20, 20],
                                    "basket_x": [0.03, 0.09], "basket_y": [-0.03, 0.04],
                                    "note": "basket_x lower bound additionally raised to max(0.03, block_x+0.205) to avoid initial overlap with the 0.33m-wide basket"},
            "randomization_hard": {"block_x": [-0.27, -0.12], "block_y": [-0.09, 0.11], "block_yaw_deg": [-20, 20],
                                   "basket_x": [0.03, 0.09], "basket_y": [-0.03, 0.04],
                                   "note": "basket_x >= max(0.03, block_x+0.205)"},
            "randomization_stress": {"block_x": [-0.30, -0.11], "block_y": [-0.14, 0.15], "block_yaw_deg": [-30, 30],
                                     "basket_x": [0.01, 0.11], "basket_y": [-0.06, 0.07],
                                     "note": "basket_x >= max(0.01, block_x+0.205); supplementary wider range where BC is not saturated"},
            "fixed_test_sets": {"train_100": "seed 20241226, n=100, train dist", "hard_held_300": "seed 888, n=300, hard dist",
                                "hard_pool_500": "seed 777, n=500, hard dist", "stress_held_300": "seed 888, n=300, stress dist",
                                "stress_pool_600": "seed 777, n=600, stress dist"},
            "expert": "scripted state machine on the SAME obs/action interface (approach -> descend -> close 10 steps -> lift -> transfer -> lower into basket -> open 10 steps -> retreat)",
            "expert_closed_loop_eval": {"train_dist_300": 0.993, "hard_dist_300": 0.977, "stress_dist_600": 0.990},
        },
        "demos": demo_meta,
        "bc": slim_bc(bc),
        "bc_stress_eval": bc_stress_eval,
        "ppo_pure": slim_ppo(ppo_pure),
        "ppo_bc_init": slim_ppo(ppo_bc),
        "ppo_bc_gentle": slim_ppo(ppo_bc_g),
        "self_evolution_specified_hard": evo_hard,
        "self_evolution_broader_stress": evo_stress,
    }
    out = os.path.join(LOGS, "summary.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1, ensure_ascii=False, default=str)
    print("summary written", out, os.path.getsize(out))
    # compact print
    print("GPU:", gpu_name, "| torch", torch.__version__, "| CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES"))
    for nm, lg in [("BC", bc), ("pure PPO", ppo_pure), ("BC+PPO", ppo_bc), ("BC+PPO gentle", ppo_bc_g)]:
        if lg and lg.get("final_eval"):
            fe = lg["final_eval"]
            print(nm, "final:", {k: round(v["success_rate"], 4) for k, v in fe.items() if isinstance(v, dict) and "success_rate" in v},
                  "peak_mem_MB", lg.get("peak_cuda_mem_mb"), "wall_s", round(lg.get("wall_s", 0), 1))
    if bc_stress_eval:
        print("BC stress-300 eval:", bc_stress_eval.get("stress_held", {}).get("success_rate"))
    for nm, ev in [("evolve_hard", evo_hard), ("evolve_stress", evo_stress)]:
        if ev:
            print(nm, "base", {k: round(v, 4) for k, v in ev.get("base_agg", {}).items() if k.endswith("_mean")})
            for r in ("1", "2"):
                rr = ev.get("rounds", {}).get(r, {})
                if "A_agg" in rr:
                    print("  round", r, "A", {k: round(v, 4) for k, v in rr["A_agg"].items() if k.endswith("_mean")},
                          "B", {k: round(v, 4) for k, v in rr["B_agg"].items() if k.endswith("_mean")}, "n_new", rr.get("n_new"))


if __name__ == "__main__":
    main()
