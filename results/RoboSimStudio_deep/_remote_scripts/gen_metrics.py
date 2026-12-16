import json
import os

ROOT = r"C:\Users\tzh03\Downloads\复现结果\RoboSimStudio_deep"
RAW = os.path.join(ROOT, "raw")

cpu = json.load(open(os.path.join(RAW, "deep_cpu_all.json")))
gpu = json.load(open(os.path.join(RAW, "deep_cuda_0_all.json")))
ex_cpu = json.load(open(os.path.join(RAW, "examples_cpu.json")))
ex_gpu = json.load(open(os.path.join(RAW, "examples_cuda.json")))

# targeted diagnostics (parsed from RESULT lines in logs)
diag = {}
for name, fn in {
    "gpu_n64_default": "diag_cuda_0_64_1_0_0.log",
    "gpu_n64_suppress_attempt": "diag_cuda_0_64_1_1_0.log",
    "gpu_n64_noyaw_default": "diag_cuda_0_64_0_1_0.log",
    "gpu_n32_default": "diag_cuda_0_32_1_1_0.log",
    "gpu_n64_flat_default": "diag_cuda_0_64_0_1_1.log",
    "gpu_n64_njmax2048": "diag_gpu_n64_nj2048.log",
    "cpu_n64_default": "diag_cpu_n64.log",
}.items():
    p = os.path.join(RAW, fn)
    rec = None
    warn = 0
    if os.path.exists(p):
        for line in open(p, errors="replace"):
            if line.startswith("RESULT "):
                rec = json.loads(line[len("RESULT "):])
            if "warning:" in line:
                warn += 1
    diag[name] = {"result": rec, "warning_lines": warn, "log": fn}

# official examples: merge successful re-runs
ex_gpu_map = {r["example"]: dict(r) for r in ex_gpu["rows"]}
for ex, elapsed in [
    ("examples/01_cloth/00_towel.py", None),
    ("examples/03_materials/00_rope.py", None),
]:
    if ex in ex_gpu_map:
        ex_gpu_map[ex]["first_run_timeout_s"] = 75
        ex_gpu_map[ex]["ok_after_warm_cache"] = True
        ex_gpu_map[ex]["note"] = "timed out at 75 s on cold kernel JIT/asset prep; passed (rc=0) on retry within 180 s with warm cache"
        ex_gpu_map[ex]["ok"] = True
        ex_gpu_map[ex]["rc"] = 0
ex_gpu_map["examples/08_demos/wipe_the_bar/wipe_the_bar.py"].update({
    "ok": True, "rc": 0, "ok_after_warm_cache": True,
    "first_run_timeout_s": 90,
    "note": "first run timed out at 90 s (cold JIT/CoACD); passed in 41 s on retry; also passed on CPU (rc=0, within 60 s timeout; runner fixed to add script dir to sys.path)",
})
ex_gpu_rows = list(ex_gpu_map.values())

metrics = {
    "tool": "RoboSimStudio deep GPU vs CPU reproduction",
    "date": "2026-12-16",
    "host": "148 (10.19.138.148), /dev/shm/tangzh_rss",
    "gpu": {
        "device": "cuda:0 (CUDA_VISIBLE_DEVICES=0, RTX 5090 physical GPU0, shared with another user service ~11-12 GB used)",
        "warp": "warp-lang 1.18.0+cu12 (CUDA Toolkit 12.9, Driver 12.8) via PYTHONPATH=/dev/shm/tangzh_rss/warp_cu12/site",
        "renderer": "tiled (ovrtx not installed)",
        "cuda_graphs": True,
    },
    "workloads": {
        "scaling": "single world, cell=void, MUJOCO_500HZ (50Hz control/10 substeps=500Hz physics), 1/4/16/64 50mm boxes with yaw+tumbling, no robot, 960x540 tiled camera",
        "batch": "replicated model num_worlds=1/4/16/64/256, 1 50mm cube per world, 100 control steps",
        "demos": "synthetic single 50mm cube drop, 100 control steps per demo; CPU serial independent builds vs GPU one replicated model; NOT the paper's 500-demo task/policy/GL pipeline",
        "param": "ramp: 50mm cube on fixed slab, cell=void, MUJOCO_500HZ, 100 steps=2.0s; restitution: sphere dropped onto slab via Ref.tunables contact writer",
    },
    "scaling": {
        "cpu": [{k: r.get(k) for k in ("n_boxes", "build_s", "run1_s", "run2_s", "ms_per_step_run2", "render_first_s", "render_warm_median_s", "render_warm_s", "warp_mempool_after_run_mib")} for r in cpu["scaling"]["scale"]],
        "cuda": [{k: r.get(k) for k in ("n_boxes", "build_s", "run1_s", "run2_s", "ms_per_step_run2", "render_first_s", "render_warm_median_s", "render_warm_s", "warp_mempool_after_run_mib", "smi_used_after_build_mib")} for r in gpu["scaling"]["scale"]],
        "speedup_render_warm_gpu_over_cpu": [round(c["render_warm_median_s"] / g["render_warm_median_s"], 1) for c, g in zip(cpu["scaling"]["scale"], gpu["scaling"]["scale"])],
        "speedup_physics_gpu_over_cpu_slower_if_gt1": [round(g["ms_per_step_run2"] / c["ms_per_step_run2"], 2) for c, g in zip(cpu["scaling"]["scale"], gpu["scaling"]["scale"])],
        "caveat_n64": "default MUJOCO_500HZ has njmax=512; 64 boxes on ground overflow nefc (1836 warning lines), inflating GPU time; raising njmax=2048 removes warnings and gives 30.9 ms/step, still 7.5x slower than CPU 4.14 ms/step",
    },
    "diag_scaling": diag,
    "batch_multiworld": {
        "gpu": [{k: r.get(k) for k in ("num_worlds", "build_s", "run_s", "run2_s", "ms_per_step_total", "ms_per_step_per_world", "world_steps_per_s", "world_steps_per_s_second", "warp_mempool_after_run_mib", "smi_used_after_build_mib")} for r in gpu["batch"]["batch"]],
        "cpu": [{k: r.get(k) for k in ("num_worlds", "build_s", "run_s", "run2_s", "ms_per_step_total", "ms_per_step_per_world", "world_steps_per_s_second", "error")} for r in cpu["batch"]["batch"]],
        "cpu_cannot_replicate_error": cpu["batch"]["errors"],
    },
    "demo_throughput_small_scale": {
        "note": gpu["demos"]["note"],
        "cpu": cpu["demos"]["demo_throughput"],
        "gpu": gpu["demos"]["demo_throughput"],
        "paper_claim": "500 demos in 4.2 min on one GPU (CPU physics + GL rendering) = 0.504 s/demo; not directly validated by synthetic workload",
    },
    "param_sweep": {
        "cpu": {"ramp": cpu["param"]["ramp_trials"], "drop": cpu["param"]["drop_trials"], "errors": cpu["param"]["errors"]},
        "gpu": {"ramp": gpu["param"]["ramp_trials"], "drop": gpu["param"]["drop_trials"], "errors": gpu["param"]["errors"]},
        "gpu_warning_lines_total": sum(1 for l in open(os.path.join(RAW, "gpu_all.log"), errors="replace") if "warning:" in l),
        "gpu_linesearch_warning_count": sum(1 for l in open(os.path.join(RAW, "gpu_all.log"), errors="replace") if "linesearch iterations limit" in l),
        "cpu_warning_lines_total": sum(1 for l in open(os.path.join(RAW, "cpu_all.log"), errors="replace") if "warning:" in l),
        "findings": [
            "friction 12deg: same static/slide split both CPU/GPU (mu<=0.20 slides, >=0.25 static); low-mu final dx differs up to 18.5%, static positions within ~1.3 mm",
            "slope at mu=0.30: same split (<=15deg static, >=20deg slides to ground); endpoint dx differs up to 23%",
            "mass 0.02..2kg at 12deg mu=0.20: CPU result mass-independent (dx=0.4247 m, v=0.4277 m/s all); GPU varies slightly (dx 0.4303-0.4333, v 0.4865-0.5150)",
            "restitution 0/0.3/0.6/0.9: tunable write returned True on slab+ball but trajectories identical on both CPU and GPU (no dynamic effect observed in MUJOCO_500HZ MuJoCo path); CPU vs GPU final z differ by 4.5e-8",
        ],
    },
    "official_examples": {
        "runner": "headless wrapper stubs rss.view; per-example subprocess timeout; CPU used CUDA_VISIBLE_DEVICES='' ; GPU used CUDA_VISIBLE_DEVICES=0 + ROBOSIMSTUDIO_DEVICE=cuda:0",
        "cpu": ex_cpu["rows"],
        "gpu": ex_gpu_rows,
        "gpu_retry_note": "towel/rope/wipe_the_bar GPU initially hit 75/90s timeout on cold JIT/asset prep, then all passed rc=0 on retry with warm cache (wipe GPU 41 s)",
    },
    "blockers_and_dependency_errors": [
        "paper/granular/liquid/dough on CPU: CompositionError (VBD/MPM CUDA-only)",
        "water on both CPU/GPU: genesis backend missing [genesis] extra / genesis-world wheel",
        "many_worlds example on CPU: CannotReplicate (MuJoCo C steps 1 world only); on GPU: ImportError graph-as-policy runtime missing [gap] extra",
        "ovrtx not installed -> tiled renderer instead of path-traced RTX",
        "first GPU runs of towel/rope/wipe exceeded 75-90 s due to kernel JIT/mesh decomposition; passed after warm cache",
        "GPU single-world 64-box scene hits default njmax=512 overflow; raising njmax=2048 fixes warnings but GPU still slower than CPU in that regime",
    ],
    "files": {
        "raw_dir": "raw/ (logs, JSONs, PNG renders, scripts)",
        "key_logs": ["raw/cpu_all.log", "raw/gpu_all.log", "raw/examples_cpu.json", "raw/examples_cuda.json", "raw/deep_cpu_all.json", "raw/deep_cuda_0_all.json", "raw/diag_gpu_n64_nj2048.log"],
    },
}

with open(os.path.join(ROOT, "metrics.json"), "w", encoding="utf-8") as f:
    json.dump(metrics, f, ensure_ascii=False, indent=2)

slides = {
    "status": "success",
    "headline": "GPU渲染快168-405倍，单场景物理CPU占优，多世界批处理GPU占优",
    "steps": [
        "16个官方示例：GPU 14通过/2缺依赖，CPU 10通过/6平台或依赖受限",
        "单场景1/4/16/64盒 + 多世界1至256基准",
        "22组摩擦/坡度/质量/恢复系数扫描",
        "合成50mm立方体demo小规模吞吐对比",
    ],
    "notes": "GPU用官方warp 1.18.0+cu12 wheel（RTX 5090，CUDA 12.9/驱动12.8）；渲染器为tiled（无ovrtx）；未验证论文500 demos流水线，仅合成物理吞吐。",
    "metrics": [
        "热渲染快168-405×（GPU vs CPU）",
        "单场景64盒默认GPU慢13×（njmax溢流）",
        "256世界批处理 8.94万步/秒",
        "50合成demo: GPU 0.0245s vs CPU 0.343s/个",
    ],
    "result_lines": [
        "单场景刚体物理：n=1/4/16/64 GPU单步1.9-3.5ms(默认njmax 64盒退化至84.7ms)，CPU 0.94-6.3ms，CPU均更快。",
        "64盒GPU默认MUJOCO_500HZ njmax=512触发nefc overflow(1836行警告)；njmax=2048后无警告但30.9ms/步仍慢于CPU 4.14ms/步。",
        "rendering：960x540 tiled热帧GPU 0.84-1.18ms vs CPU 192-389ms，快168-405倍；首帧0.065-0.094s vs 0.40-0.61s。",
        "多世界批处理：GPU W=4已优于CPU串行每世界成本，W=256达89399世界步/秒(2.92ms/总步，0.0114ms/世界步)，mempool约51MiB。",
        "合成demo(每demo 100控制步)：50个CPU独立构建串行0.343s/个，GPU单模型批处理0.0245s/个(约14×含构建)。",
        "参数扫描定性一致：摩擦/坡度静动分界一致；质量扫描CPU严格质量无关，GPU有1-2%离散；restitution写入成功但两后端均无动态效果。",
        "GPU数值警告：摩擦/坡度场景有linesearch超限警告(89行)；CPU无警告。",
        "官方示例16个：GPU 14通过、2个缺依赖(water缺genesis、many_worlds缺gap)；CPU 10通过、6受限(5个需GPU/缺后端 + many_worlds不支持CPU复制)；towel/rope/wipe首次冷JIT超时后均跑通。",
    ],
}
with open(os.path.join(ROOT, "slides_summary.json"), "w", encoding="utf-8") as f:
    json.dump(slides, f, ensure_ascii=False, indent=2)

print("wrote metrics.json and slides_summary.json")
print("headline len:", len(slides["headline"]))
