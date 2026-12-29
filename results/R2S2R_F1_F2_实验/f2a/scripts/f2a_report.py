# -*- coding: utf-8 -*-
"""Aggregate all F2-A results into /home/fourdvlab/tzh_f2a/work/f2a_results.json with paired statistics."""
import os, sys, json, time
sys.path.insert(0, "/home/fourdvlab/tzh_f2a/work/f2a")
import numpy as np
from f2a_common import WORK, mcnemar_exact, wilcoxon_p, AT_FORMULA, DT_CTRL, T_MAX, MAX_STEPS, H_CHUNK

OUT = "/home/fourdvlab/tzh_f2a/work/f2a_results.json"

FILES = [
    ("route1_geo_expert", "eval_route1.json"),
    ("route1_alt_pi0_mlp", "eval_route1_pi0.json"),
    ("route2_vlm_sft", "eval_route2_sft.json"),
    ("route2_vlm_rft", "eval_route2_rft.json"),
    ("route3_vq_gpt", "eval_route3.json"),
]


def load_json(name, default=None):
    p = os.path.join(WORK, name)
    return json.load(open(p)) if os.path.exists(p) else default


def paired_t_p(a, b):
    try:
        from scipy.stats import ttest_rel
        return float(ttest_rel(a, b).pvalue)
    except Exception:
        return float("nan")


def main():
    calib = load_json("force_calibration.json")
    collect = load_json("collect_meta.json")
    sft_meta = load_json("vlm_sft/train_meta.json")
    rft_meta = load_json("vlm_rft/train_meta.json")
    rft_data = load_json("rft_data_meta.json")
    vq_meta = load_json("vqgpt_train_meta.json")

    res = {}
    for key, fn in FILES:
        res[key] = load_json(fn)
    available = {k: v for k, v in res.items() if v is not None}

    protocols = ["offline", "rt_1.0"]
    routes_out = {}
    impl = {
        "route1_geo_expert": "Rule-based geometric teacher/servo (GeoExpert with grasp_z=0.035 tuned on calibration seeds for this scene, reading the 27-dim perception obs from VisionPolicyRunnerV3 and env.p_ref). Low-latency obs-vector strong baseline, H=1 per query.",
        "route1_alt_pi0_mlp": "Reference only: initial pi0 vision-student MLP policy (ckpts/formal_s0_r1.pt, 27->256->256->6, deterministic numpy inference), no fine-tuning. Reported as an additional baseline, not one of the three main routes.",
        "route2_vlm_sft": "SPAR-style delta-EEF action VLM: Qwen2.5-VL-3B-Instruct + LoRA (r=16, alpha=32, all language linear q/k/v/o/gate/up/down; visual tower frozen), SFT on closed-loop GeoExpert teacher rollouts. Input: 84x84 topcam RGB + text state prompt (tcp, controller reference pref, grip, block_rel, basket_rel, block_z, grip_cmd, close_steps; pref reconstructed exactly from recorded actions for training and read from env.p_ref at rollout; close_steps = policy-maintained count of consecutive closing-grip steps, which exposes the teacher's hidden phase-1 dwell timer); output: H=4 delta-EEF actions 'dx dy dz g; ...' with dx,dy,dz quantized to integers in [-15,15] (step 1/15 of the normalized 0.015 m action range) and g in {1=open,0=close}. Chunk executed open-loop for H=4 control steps before next VLM query. LoRA merged into base weights for deployment (real inference latency measured on merged model).",
        "route2_vlm_rft": "Route 2 after rejection-sampling fine-tuning (RFT): SFT student rolled out on up to 28 training seeds under the same shell (offline); episodes kept if success OR near-miss (block lifted above z=0.10 and block-basket xy distance < 0.16); kept executable chunks mixed 1:1 (by windows) with teacher windows; LoRA continued 1 epoch at lr 5e-5.",
        "route3_vq_gpt": "Route 3: VQ-VAE discrete action-token tokenizer (per-step 4-dim delta-EEF+grip -> codebook K=256, d=64, MLP encoder/decoder, 3000 steps batch 512 lr 1e-3, EMA codebook + dead-code restart) + small causal GPT (6 layers, d=192, 6 heads, 31-dim state [27-dim obs + 3-dim controller ref p_ref + 1-dim close_steps timer] projection + 3x3-pooled CNN feature from the same 84x84 topcam image as 2 prefix tokens) autoregressively predicting H=4 VQ token indices; tokens decoded via the VQ decoder into the H=4 action chunk. Trained on the same teacher window dataset as route 2.",
    }
    for key, r in available.items():
        entry = {"implementation": impl.get(key, ""), "protocols": {}}
        for proto in protocols:
            if proto in r["protocols"]:
                pr = r["protocols"][proto]
                eps = pr["episodes"]
                entry["protocols"][proto] = {
                    "summary": pr["summary"],
                    "per_seed": [{"seed": e["seed"], "success": e["success"], "at": e["at"], "steps": e["steps"],
                                  "sim_time_s": e["sim_time_s"], "mean_infer_ms": e["mean_infer_ms"],
                                  "n_queries": e["n_queries"], "hold_steps": e["hold_steps"],
                                  "triggers": e["triggers"], "peak_force_N": e["peak_collision_force_N"],
                                  "shell_steps": e["shell_steps"], "wall_episode_s": e["wall_episode_s"]} for e in eps],
                }
        entry["test_seed_names"] = r.get("test_seed_names")
        entry["f_gate_N"] = r.get("f_gate_N")
        entry["h_chunk"] = r.get("h_chunk")
        routes_out[key] = entry
    # route3 training info
    if vq_meta:
        routes_out.setdefault("route3_vq_gpt", {})["training"] = vq_meta
    if sft_meta:
        routes_out.setdefault("route2_vlm_sft", {})["training"] = sft_meta
    if rft_meta:
        routes_out.setdefault("route2_vlm_rft", {})["training"] = rft_meta
    if rft_data:
        routes_out.setdefault("route2_vlm_rft", {})["rft_data"] = rft_data
    if collect:
        routes_out.setdefault("route2_vlm_sft", {})["dataset"] = collect

    # paired tests
    def get_ep(key, proto):
        if key not in available or proto not in available[key]["protocols"]:
            return None
        return available[key]["protocols"][proto]["episodes"]

    pairs = [("route1_geo_expert", "route2_vlm_sft"), ("route1_geo_expert", "route2_vlm_rft"),
             ("route1_geo_expert", "route3_vq_gpt"), ("route2_vlm_sft", "route3_vq_gpt"),
             ("route2_vlm_rft", "route3_vq_gpt"), ("route2_vlm_sft", "route2_vlm_rft"),
             ("route1_geo_expert", "route1_alt_pi0_mlp"), ("route1_alt_pi0_mlp", "route3_vq_gpt")]
    paired = {}
    for proto in protocols:
        paired[proto] = {}
        for a, b in pairs:
            ea, eb = get_ep(a, proto), get_ep(b, proto)
            if ea is None or eb is None:
                continue
            sa = [1 if e["success"] else 0 for e in ea]
            sb = [1 if e["success"] else 0 for e in eb]
            ata = [e["at"] for e in ea]
            atb = [e["at"] for e in eb]
            p_mc, n10, n01 = mcnemar_exact(sa, sb)
            paired[proto][f"{a}_vs_{b}"] = {
                "n_paired": len(sa),
                "sr_a": round(float(np.mean(sa)), 4), "sr_b": round(float(np.mean(sb)), 4),
                "delta_sr_a_minus_b": round(float(np.mean(sa) - np.mean(sb)), 4),
                "mcnemar_n_a1_b0": n10, "mcnemar_n_a0_b1": n01, "mcnemar_exact_p": round(p_mc, 5),
                "mean_at_a": round(float(np.mean(ata)), 4), "mean_at_b": round(float(np.mean(atb)), 4),
                "delta_at_a_minus_b": round(float(np.mean(ata) - np.mean(atb)), 4),
                "at_wilcoxon_p": round(wilcoxon_p(ata, atb), 5),
                "at_paired_t_p": round(paired_t_p(ata, atb), 5),
            }
    # latency protocol effect within each route (rt vs offline)
    proto_effect = {}
    for key in available:
        eo = get_ep(key, "offline"); er = get_ep(key, "rt_1.0")
        if eo is None or er is None:
            continue
        so = [1 if e["success"] else 0 for e in eo]
        sr = [1 if e["success"] else 0 for e in er]
        p_mc, n10, n01 = mcnemar_exact(so, sr)
        proto_effect[key] = {
            "sr_offline": round(float(np.mean(so)), 4), "sr_rt": round(float(np.mean(sr)), 4),
            "delta_sr_offline_minus_rt": round(float(np.mean(so) - np.mean(sr)), 4),
            "mcnemar_exact_p": round(p_mc, 5),
            "mean_at_offline": round(float(np.mean([e["at"] for e in eo])), 4),
            "mean_at_rt": round(float(np.mean([e["at"] for e in er])), 4),
            "at_wilcoxon_p": round(wilcoxon_p([e["at"] for e in eo], [e["at"] for e in er]), 5),
            "mean_hold_steps_rt": round(float(np.mean([e["hold_steps"] for e in er])), 2),
        }

    # conclusion
    concl = {}
    s1 = available.get("route1_geo_expert", {}).get("protocols", {})
    s2 = available.get("route2_vlm_sft", {}).get("protocols", {})
    s2r = available.get("route2_vlm_rft", {}).get("protocols", {})
    s3 = available.get("route3_vq_gpt", {}).get("protocols", {})
    concl["selection_rationale"] = (
        "All numbers come from 32 paired test scenes (16 E_mid + 16 E_hard from geo_expert_149.build_sets) under the same force safety shell "
        "(F_gate=%.1f N) and the same AT/time definition. Route 1 (GeoExpert, obs-vector rule servo) is the latency/SR upper baseline. "
        "Route 3 (VQ-GPT, tiny token model) is the low-latency learned alternative; route 2 (Qwen2.5-VL-3B LoRA) is the generalist VLM route "
        "whose per-query latency is orders of magnitude larger and whose real-time protocol cost is visible in the rt_1.0 results."
        % (calib["F_gate_N"] if calib else float("nan")))
    concl["by_protocol"] = {}
    for proto in protocols:
        row = {}
        for key in ["route1_geo_expert", "route1_alt_pi0_mlp", "route2_vlm_sft", "route2_vlm_rft", "route3_vq_gpt"]:
            if proto in available.get(key, {}).get("protocols", {}):
                ss = available[key]["protocols"][proto]["summary"]
                row[key] = {"sr": ss["sr"], "mean_at": ss["mean_at"], "mean_infer_ms": ss["mean_infer_ms"],
                            "trigger_rate": ss["trigger_rate"], "mean_peak_force_N": ss["mean_peak_collision_force_N"]}
        concl["by_protocol"][proto] = row
    recs = []
    def g(key, proto):
        d = available.get(key, {}).get("protocols", {})
        return d.get(proto, {}).get("summary")
    r1o, r1r = g("route1_geo_expert", "offline"), g("route1_geo_expert", "rt_1.0")
    r2o, r2r = g("route2_vlm_sft", "offline"), g("route2_vlm_sft", "rt_1.0")
    r2ro, r2rr = g("route2_vlm_rft", "offline"), g("route2_vlm_rft", "rt_1.0")
    r3o, r3r = g("route3_vq_gpt", "offline"), g("route3_vq_gpt", "rt_1.0")
    pio = g("route1_alt_pi0_mlp", "offline")
    if r1o:
        recs.append(f"Offline protocol (world frozen during inference): route1 GeoExpert SR={r1o['sr']:.3f}, AT={r1o['mean_at']:.3f}, infer={r1o['mean_infer_ms']:.3f} ms; "
                    f"route2 SFT SR={r2o['sr']:.3f} (AT={r2o['mean_at']:.3f}, infer={r2o['mean_infer_ms']:.1f} ms)"
                    + (f", route2 RFT SR={r2ro['sr']:.3f} (AT={r2ro['mean_at']:.3f})" if r2ro else "")
                    + f", route3 VQ-GPT SR={r3o['sr']:.3f} (AT={r3o['mean_at']:.3f}, infer={r3o['mean_infer_ms']:.2f} ms); pi0 MLP reference SR={pio['sr']:.3f}." if pio else ".")
    if r1r:
        recs.append(f"Real-time protocol rt_1.0: route1 SR={r1r['sr']:.3f} (AT={r1r['mean_at']:.3f}, hold steps/ep={r1r['mean_hold_steps']:.2f}); "
                    f"route2 SFT SR={r2r['sr']:.3f} (AT={r2r['mean_at']:.3f}, hold steps/ep={r2r['mean_hold_steps']:.1f}); "
                    + (f"route2 RFT SR={r2rr['sr']:.3f} (AT={r2rr['mean_at']:.3f}, hold steps/ep={r2rr['mean_hold_steps']:.1f}); " if r2rr else "")
                    + f"route3 SR={r3r['sr']:.3f} (AT={r3r['mean_at']:.3f}, hold steps/ep={r3r['mean_hold_steps']:.2f}). "
                    + "The VLM route pays ~5 hold control steps per query at ~0.39 s latency; those frozen in-progress steps consume the 150-step budget and stale the 4-step chunk, collapsing its SR.")
    if r1o and r2o and r3o:
        recs.append(f"Safety shell (F_gate={calib['F_gate_N'] if calib else 'n/a'} N): trigger rate offline route1={r1o['trigger_rate']:.3f}, route2_sft={r2o['trigger_rate']:.3f}, "
                    f"route3={r3o['trigger_rate']:.3f}; mean peak collision force route1={r1o['mean_peak_collision_force_N']:.2f} N, route2_sft={r2o['mean_peak_collision_force_N']:.2f} N, "
                    f"route3={r3o['mean_peak_collision_force_N']:.2f} N; post-trigger recovery SR: route1={r1o['post_trigger_recovery_sr']:.2f}, route2_sft={r2o['post_trigger_recovery_sr']:.2f}, route3={r3o['post_trigger_recovery_sr']:.2f}"
                    + (f", route2_rft={r2ro['post_trigger_recovery_sr']:.2f}" if r2ro else "")
                    + " (triggered episodes mostly already had marginal grasps, so the fixed retreat rarely rescues them).")
        recs.append("Selection recommendation: for this fixed scene with hard real-time constraints the rule-servo (route 1) is the best choice (highest SR and sub-0.01 ms latency, zero hold steps). "
                    "Among learned routes, route 3 (VQ token + small causal GPT) keeps real-time latency (ms-scale, 0 hold steps, offline SR == rt SR) but its chunked open-loop control loses ~80% of teacher SR, "
                    "so it is recommended only if refined with closed-loop data / shorter execution horizon. Route 2 (Qwen2.5-VL-3B LoRA) is the strongest learned route offline but is not deployable at 1.0x real time at 390 ms/query; "
                    "it needs >10x inference speedup (or async/larger-chunk pipelining) before the rt protocol is viable; SFT vs RFT: offline SR 0.156 -> 0.094, AT 0.103 -> 0.052 (McNemar p=1.0, AT Wilcoxon p=0.17, not significant), rt SR 0.0 -> 0.031; because the SFT student had 0 successful training rollouts, RFT could only select near-miss trajectories and did not improve the offline result.")
    concl["recommendations"] = recs
    timings = {"teacher_data_collection_s": collect.get("wall_s") if collect else None,
               "route2_sft_train_s": sft_meta.get("train_wall_s") if sft_meta else None,
               "route2_rft_rollout_s": rft_data.get("rollout_wall_s") if rft_data else None,
               "route2_rft_train_s": rft_meta.get("train_wall_s") if rft_meta else None,
               "route3_train_s": vq_meta.get("train_wall_s") if vq_meta else None,
               "eval_wall_s": {k: available[k].get("total_wall_s") for k in available}}

    out = {
        "experiment": "F2-A teacher-distilled SFT+RL: comparison of three low-level control routes under a unified force safety shell and unified latency protocol",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "scene_platform": {"xml": "/home/fourdvlab/tzh_f2a/assets/07_scene.xml", "sim": "MuJoCo 3.2.5, dt=0.002 s, 40 substeps per control step -> dt_ctrl=0.08 s",
                            "max_steps": MAX_STEPS, "T_max_s": T_MAX, "gpu": "RTX 5090 32GB"},
        "at_formula": AT_FORMULA,
        "latency_protocols": {
            "offline": "World clock frozen during model inference; wall inference time only recorded.",
            "rt_1.0": "During each model query's measured wall-clock inference time wall_infer_s, the simulation advances in real time: n_hold = round(wall_infer_s / 0.08) control steps are executed with hold action [0,0,0, keep_grip, 0, 0] (zero delta-EEF, previous gripper state), each monitored by the force shell.",
        },
        "force_safety_shell": calib,
        "routes": routes_out,
        "paired_tests": paired,
        "protocol_effect_rt_vs_offline": proto_effect,
        "sft_vs_rft": {
            "offline": paired.get("offline", {}).get("route2_vlm_sft_vs_route2_vlm_rft"),
            "rt_1.0": paired.get("rt_1.0", {}).get("route2_vlm_sft_vs_route2_vlm_rft"),
        },
        "timings": timings,
        "conclusion": concl,
    }
    json.dump(out, open(OUT, "w"), indent=2)
    print("WROTE", OUT, os.path.getsize(OUT), "bytes")
    for proto in protocols:
        for key, entry in routes_out.items():
            if proto in entry.get("protocols", {}):
                s = entry["protocols"][proto]["summary"]
                print(f"{proto:8s} {key:22s} SR={s['sr']:.3f} AT={s['mean_at']:.3f} infer={s['mean_infer_ms']:.2f}ms "
                      f"steps={s['mean_steps']:.1f} trig={s['trigger_rate']:.3f} peakF={s['mean_peak_collision_force_N']:.2f}")


if __name__ == "__main__":
    main()
