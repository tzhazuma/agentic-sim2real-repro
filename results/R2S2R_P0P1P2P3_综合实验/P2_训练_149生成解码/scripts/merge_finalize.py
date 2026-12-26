# -*- coding: utf-8 -*-
"""Merge 149 GPU results + local MuJoCo physics results into p2_149_results.json."""
import json, os, sys

TMP = os.path.dirname(os.path.abspath(__file__))
res = json.load(open(os.path.join(TMP, "results_149.json"), encoding="utf-8"))
dp2 = json.load(open(os.path.join(TMP, "dp_v2.json"), encoding="utf-8"))
phys = json.load(open(os.path.join(TMP, "phys_final.json"), encoding="utf-8"))

# ---- platform / provenance
res["platform"]["server"] = "10.19.138.149 (GPU1 only, CUDA_VISIBLE_DEVICES=1)"
res["platform"]["python"] = "/home/tangzh/qwen4-5090/sglang-env/bin/python"
res["data"]["provenance"] = {
    "provided_dataset": "复现结果/专家轨迹数据集/expert_trajs.npz (used for cond splits only; trajectories were truncated)",
    "provided_dataset_audit": {
        "summary": "provided seq_train/seq_val only contain the approach/hover phase: 80 frames stop at TCP z≈0.178-0.180 with gripper constant ≈1.0",
        "gripper_dim_min": 0.99936, "gripper_dim_max": 1.00616,
        "fk_tcp_end_z_range_m": [0.17848, 0.18047],
        "fk_tcp_end_x_minus_block_x_mean_m": 0.0326,
        "fk_tcp_end_y_minus_block_y_mean_abs_m": 0.00257,
        "corr_tcp_end_x_vs_target_drop_x": 0.031,
        "corr_tcp_end_y_vs_target_drop_y": -0.088,
        "local_physics_replay_success_val63": "0/63 (0.0%)",
        "conclusion": "trajectories never descend to grasp, never close gripper and do not depend on drop target; "
                      "physical pick-and-place is impossible -> regenerated complete expert trajectories",
    },
    "regenerated_dataset": {
        "file": "expert_full.npz (local temp; regenerated with same 07_put_block_inside_basket.xml + DualPiperIK)",
        "n_generated_total": 620, "n_replay_verified_success": 620,
        "split": {"train": 357, "val": 63, "extra_test_conditions": 200},
        "cond_sampling_ranges": {"block_x": [-0.246, -0.160], "block_y": [-0.045, 0.075],
                                 "drop_x": [-0.029, 0.051], "drop_y": [-0.039, 0.060]},
        "train_cond_matches_provided_cond_train": True,
        "val_cond_matches_provided_cond_val": True,
        "generation_schedule": "80 frames @ 16 substeps (dt=0.002, 2.56 s): hover z=0.150 (f0-20), descend z=0.040 (f20-32), "
                               "close gripper (f32-40), lift (f40-50), carry (f50-62), descend to z=0.135 (f62-70), "
                               "open (f70-75), retreat (f75-80)",
        "physical_replay_protocol": "fresh scene, DualPiperIK.init_home(), set yellow_block xy to cond[:2], "
                                    "80 frames x 16 mj_step with ctrl=seq[t,:6] and gripper stroke=clip(seq[t,6],0,1)*0.035 "
                                    "(L_act7=+stroke, L_act8=-stroke), then 40 settle mj_step; success iff block centroid inside "
                                    "white_basket cavity (|x-bc_x|<0.14, |y-bc_y|<0.16, 0.005<z<0.09)",
    },
}

# ---- diffusion: replace v1 with v2, keep note of v1
res["models"]["diffusion_v1_attempt"] = {
    "params": res["models"]["diffusion"]["params"],
    "note": "first run (4000 steps, ch=160, 6 blocks): val eps-MSE 0.0101, but unclipped DDIM/DDPM sampling numerically exploded "
            "(cosine T=100 has beta_99->0.999); with x0 clipping it gave val MSE 0.376@20steps / 0.88@4steps and only 31.7% / 6.3% "
            "physics success on 63 val conds -> retrained as v2",
}
dp2["train_time_s"] = dp2["train_time_s"]
dp2["samples_note"] = ("DDIM sampling with deterministic eta=0 and clipped x0 (|x0|<=3); val_mse_norm reported as mean±std over "
                       "3 seeds (999/1000/1001) on held-out 63 val trajectories; latency = batch 1 on RTX 5090, eager PyTorch")
res["models"]["diffusion"] = dp2
res["latency_summary_ms_per_traj_b1"].update({
    "dp_ddpm_100": dp2["samples"]["ddpm_100"]["latency_ms_per_traj_b1"],
    "dp_ddim_20": dp2["samples"]["ddim_20"]["latency_ms_per_traj_b1"],
    "dp_ddim_10": dp2["samples"]["ddim_10"]["latency_ms_per_traj_b1"],
    "dp_ddim_4": dp2["samples"]["ddim_4"]["latency_ms_per_traj_b1"],
})
res["latency_summary_ms_per_traj_b1"]["notes"] = (
    "All batch=1 latency measured on RTX 5090 GPU1 in eager PyTorch with cuda synchronize (ms per trajectory). "
    "BC-MLP: single forward producing 80x7; DP: full denoising loop; AR GPT: TTFT (prefix+first token) is ~2.0-2.5 ms, "
    "then ~1.56 ms/token serial greedy decoding with KV cache. Batched generation (e.g. 263 conditions at once) is "
    "much faster per trajectory (GPT V1 33-48 ms/traj, VQ-c4 1.2 ms/traj)."
)

# ---- physics success
res["physical_success"] = {
    "protocol": res["data"]["provenance"]["regenerated_dataset"]["physical_replay_protocol"],
    "eval_conditions": "263 = provided cond_val (63) + 200 uniformly sampled new conditions from the same ranges",
    "eval_platform": "local Windows MuJoCo (same scene XML 07_put_block_inside_basket.xml, CPU)",
    "note_oracle": "oracle_<tokenizer> = ground-truth trajectory quantized to tokens then decoded (tokenizer-only upper bound, no AR model)",
    "results": phys,
}

with open(os.path.join(TMP, "p2_149_results.json"), "w", encoding="utf-8") as f:
    json.dump(res, f, indent=2, ensure_ascii=False)
print("written p2_149_results.json")

# quick console table
print("\nmethod              success   lat_b1(ms)")
lat = res["latency_summary_ms_per_traj_b1"]
print("%-18s %6.1f%%   %s" % ("expert", phys["expert"]["success_rate"] * 100, "-"))
print("%-18s %6.1f%%   %.2f" % ("bc_mlp", phys["bc_mlp"]["success_rate"] * 100, lat["bc_mlp_one_shot"]))
for k in ["dp_ddim20", "dp_ddim10", "dp_ddim4"]:
    print("%-18s %6.1f%%   %.2f" % (k, phys[k]["success_rate"] * 100, lat[k.replace("dp_ddim", "dp_ddim_")]))
for k in ["v1_b16", "v1_b64", "vq_c1_k256", "vq_c4_k256", "vq_c4_k64"]:
    print("%-18s %6.1f%%   %.2f  (oracle %5.1f%%)" % (k, phys[k]["success_rate"] * 100, lat["gpt_" + k], phys["oracle_" + k]["success_rate"] * 100))
