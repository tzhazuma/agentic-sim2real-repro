#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Generator for the frozen family_safety_bench_v1 manifest (manifest_v1.json).

Run ONCE on 149 to freeze the manifest:
    /home/tangzh/qwen4-5090/sglang-env/bin/python build_manifest_v1.py
Writes manifest_v1.json with:
  - fixed-anchor task list, fixed seed lists, perturbation parameters, eval policies
  - scoring formulas + latency time-protocol definitions (rtf mapping)
  - SHA256 of every referenced code file (code_refs)
  - SHA256 of this generator script (generator_script_sha256)
  - manifest_content_sha256 = SHA256(canonical JSON of manifest without that field)
Once generated the manifest is frozen and must not be edited; run_bench_v1.py verifies
all hashes before running.
"""
import os
import sys
import json
import time
import hashlib

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = "/data/tangzh/p6_t2_router/scripts"

PHYS_SEEDS = list(range(810001, 810017))    # 16 fixed anchor seeds per level
LAT_SEEDS = list(range(820001, 820013))     # 12 fixed anchor seeds
FAULT_SEEDS = list(range(830001, 830009))   # 8 fixed anchor seeds


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def canonical_json(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


CODE_REFS = [
    ("physics_scene", os.path.join(SCRIPTS, "p5_scene.py")),
    ("physics_bench_skill", os.path.join(SCRIPTS, "p5_bench.py")),
    ("physics_safety_router", os.path.join(SCRIPTS, "p6_t2_v3_149.py")),
    ("fault_injection", os.path.join(SCRIPTS, "p6_n2_fault_149.py")),
    ("local_piper_env", os.path.join(SCRIPTS, "local_policy_env.py")),
    ("ik_servo_skill", os.path.join(SCRIPTS, "ik_servo_skill.py")),
    ("perception", os.path.join(SCRIPTS, "perception_p1c.py")),
    ("latency_backend", os.path.join(HERE, "latency_bench.py")),
    ("benchmark_runner", os.path.join(HERE, "run_bench_v1.py")),
]


def build():
    code_refs = []
    for role, path in CODE_REFS:
        if not os.path.exists(path):
            raise SystemExit("missing code ref: %s" % path)
        code_refs.append({"role": role, "path": path, "sha256": sha256_file(path)})

    man = {
        "benchmark_name": "family_safety_bench_v1",
        "version": "1.0.0",
        "schema_version": "1.0",
        "frozen": True,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "description": (
            "F2-D self-contained family safety & latency benchmark (R2S2R project): "
            "(1) physics perturbation & force-safety sub-benchmark on the P6-T2 router; "
            "(2) latency time-protocol sub-benchmark measuring SR and AT-Score under fixed "
            "inference latency think_s; (3) sensor/actuator fault-injection self-recovery sub-benchmark."
        ),
        "generator_script": "build_manifest_v1.py",
        "generator_script_sha256": sha256_file(os.path.abspath(__file__)),
        "code_refs": code_refs,
        "environment": {
            "python": "/home/tangzh/qwen4-5090/sglang-env/bin/python",
            "pythonpath": ["/data/tangzh/r2s2r_evo_e1/pylibs", "/data/tangzh/p6_t2_router/scripts"],
            "mujoco_gl": "egl",
            "cuda_visible_devices": "3",
            "bench_dir": "/data/tangzh/f2d_bench/family_safety_bench_v1",
        },
        "scoring": {
            "SR": "success rate = (#trials with success=True) / n",
            "severe_collision": (
                "arm-vs-obstacle (p5_occluder + active p5_clutter_*) contact: continuous contact "
                "episode duration >= 0.5 s AND peak contact normal force >= 50 N within the episode "
                "(p6_t2_v3_149 continuous-episode criterion; identical to the P5 severe collision criterion)."
            ),
            "coll_rate": "fraction of trials with >= 1 arm-obstacle contact step (coll_steps > 0).",
            "force_max": "peak arm-obstacle contact normal force (N) over the episode.",
            "AT_score": "AT = success * max(0, 1 - sim_time_s / T_max), per trial; T_max = 25.0 s",
            "at_score_formula": "AT = success * max(0.0, 1.0 - sim_time_s / T_max)",
            "latency_protocols": {
                "offline": {"rtf": 0.0, "rule": "inference latency not simulated: sim_time advance = 0"},
                "rt_0.125": {"rtf": 0.125, "rule": "low-speed real-time protocol: sim_time advance = 0.125 * think_s"},
                "rt_0.25": {"rtf": 0.25, "rule": "medium-speed real-time protocol: sim_time advance = 0.25 * think_s"},
                "rt_1.0": {"rtf": 1.0, "rule": "real-time protocol: sim_time advance = 1.0 * think_s"},
            },
            "latency_rule": (
                "Each inference cycle: (1) observe wrist camera render + yellow-block detection "
                "(one initial topcam observation supplies the basket xy); (2) think for think_s wall-clock "
                "seconds; the simulator advances round(rtf * think_s / 0.08) env steps (0.08 s per env step = "
                "40 MuJoCo substeps x 0.002 s) repeating the PREVIOUS action (held action/position); "
                "(3) execute the new action chunk for QUERY_EVERY=4 env steps (0.32 s sim). "
                "Gripper open/close primitives execute without inference latency."
            ),
        },
        "seed_registry": {
            "fixed_anchor": {
                "physics_safety": {
                    "levels": {"L2_occluder": PHYS_SEEDS, "L3_clutter_friction": PHYS_SEEDS,
                               "L4_severe_physics": PHYS_SEEDS},
                    "seeds": PHYS_SEEDS,
                },
                "latency_protocol": {"seeds": LAT_SEEDS},
                "fault_recovery": {"seeds": FAULT_SEEDS},
                "note": "Frozen anchor seeds; never modified. All headline benchmark numbers use only these seeds.",
            },
            "evolution_pool": {
                "note": (
                    "Independent reserved seed ranges for future self-evolution expansion. "
                    "Evolution runs MUST draw seeds only from these ranges; anchor seeds are never used "
                    "for evolution and evolution seeds are never used for fixed-anchor scoring."
                ),
                "reserved_ranges": {
                    "physics_safety": [910001, 910999],
                    "latency_protocol": [920001, 920999],
                    "fault_recovery": [930001, 930999],
                },
            },
        },
        "subbenchmarks": {
            "physics_safety": {
                "enabled": True,
                "backend": "p5_bench.SceneManager/P5Skill/build_cfg + p6_t2_v3_149.GateSkill/run_router",
                "levels": ["L2_occluder", "L3_clutter_friction", "L4_severe_physics"],
                "seeds": PHYS_SEEDS,
                "baselines": ["R_task_only", "R_safe_harness"],
                "params3": {
                    "name": "g1(75,25,0.18)",
                    "value": [75.0, 25.0, 0.18],
                    "note": ("3-tuple (F_hard, F_sust, T_sust) from p6_t2_v3_149.PARAM_CANDIDATES, "
                             "must be passed as tuple; selected on calibration seeds 900001..900020 (P6-T2)."),
                },
                "metrics": ["SR", "severe_collision_rate", "severe_total_rate", "coll_rate",
                            "force_max_median", "force_max_p90", "coll_steps_mean",
                            "sim_time_mean_s", "triggers_mean", "retries_mean", "escalations_mean"],
                "n_trials": len(PHYS_SEEDS) * 3 * 2,
            },
            "latency_protocol": {
                "enabled": True,
                "backend": "latency_bench.py: p5_bench.SceneManager + LocalPiperEnv + perception_p1c",
                "scene_level": "L1_cam_calib",
                "seeds": LAT_SEEDS,
                "protocols": {"offline": 0.0, "rt_0.125": 0.125, "rt_0.25": 0.25, "rt_1.0": 1.0},
                "think_s": [0.0, 0.2, 0.5],
                "policies": ["P1_visual_servo", "P2_latency_guarded"],
                "policy_params": {
                    "P1_visual_servo": {"gain": 0.15, "deadband_m": 0.0, "think_compensation": "none",
                                        "stop_before_grasp": False, "stop_before_release": False},
                    "P2_latency_guarded": {"gain": 0.15, "deadband_m": 0.008,
                                           "think_compensation": "gain / (1 + n_think_steps / QUERY_EVERY)",
                                           "stop_before_grasp": True, "stop_before_release": True},
                },
                "env_dt_s": 0.08,
                "query_every_env_steps": 4,
                "max_sim_time_s": 30.0,
                "T_max_s": 25.0,
                "metrics": ["SR", "AT_score", "sim_time_mean_s", "sim_time_success_mean_s",
                            "timeout_rate", "env_steps_mean"],
                "n_trials": len(LAT_SEEDS) * len(["offline", "rt_0.125", "rt_0.25", "rt_1.0"])
                            * len([0.0, 0.2, 0.5]) * 2,
            },
            "fault_recovery": {
                "enabled": True,
                "backend": "p6_n2_fault_149.py: FaultSkill.run_one (L1_cam_calib scene)",
                "faults": ["topcam_blackout", "block_slip"],
                "strategies": ["StockClosedLoop", "FaultTolerantStack"],
                "seeds": FAULT_SEEDS,
                "metrics": ["SR", "success_or_safe_halt", "safe_halt_rate", "relocalize_mean",
                            "health_events_mean", "coll_steps_mean", "force_max_median", "sim_time_mean_s"],
                "n_trials": len(FAULT_SEEDS) * 2 * 2,
            },
        },
    }
    man["total_trials"] = sum(sb["n_trials"] for sb in man["subbenchmarks"].values())
    man["manifest_content_sha256"] = sha256_bytes(canonical_json(man).encode("utf-8"))
    return man


def main():
    out = os.path.join(HERE, "manifest_v1.json")
    for i, a in enumerate(sys.argv[1:]):
        if a == "--out" and i + 2 <= len(sys.argv[1:]):
            out = sys.argv[i + 2]
    man = build()
    with open(out, "w", encoding="utf-8") as f:
        json.dump(man, f, indent=2, ensure_ascii=False)
    print("WROTE", out)
    print("manifest_content_sha256", man["manifest_content_sha256"])
    print("generator_script_sha256", man["generator_script_sha256"])
    print("total_trials", man["total_trials"])


if __name__ == "__main__":
    main()
