import json, glob, os, datetime
from PIL import Image, ImageDraw, ImageFont

base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
raw = os.path.join(base, "raw")
runs = {}
for f in sorted(glob.glob(os.path.join(raw, "*.json"))):
    name = os.path.splitext(os.path.basename(f))[0]
    runs[name] = json.load(open(f, encoding="utf-8"))

summary = {
    "task": "P3-2 公开标准基准 LIBERO (LIBERO-PRO / LIBERO-Plus) 真实基线评测",
    "date_local": datetime.datetime.now().isoformat(timespec="seconds"),
    "server": "149 (10.19.138.149), /data/tangzh/r2s2r_libero_eval/",
    "policy_checkpoint_search": {
        "found_vla_policy_checkpoint": False,
        "checked_locations": [
            "/data/tangzh/hf (only datasets--RLinf--RUABench)",
            "/data/tangzh/models-basalt (LLM .basalt weights only, no VLA policy)",
            "/data/tangzh/r2s2r_modelbench (LLM benchmark scaffolding)",
            "/data/tangzh/roma_libero_pro/runs (JSON eval logs only)",
            "/data/tangzh/skydive_lab/oss (skydive repos, not VLA)",
        ],
        "note": "未找到可在 LIBERO 上直接加载的 VLA 策略检查点(OpenVLA/pi0/RoboVLA/SPAR/RoMA checkpoint)；因此按任务要求走方案 B，真实运行 scripted oracle 与随机动作基线。",
    },
    "environment_setup": {
        "libero_pro": {
            "venv": "/data/tangzh/roma_libero_pro/sim_env",
            "root": "/data/tangzh/roma_libero_pro/3rdparty/libero_pro/src/libero/libero",
            "config": "LIBERO_CONFIG_PATH=/data/tangzh/roma_libero_pro/3rdparty/libero_pro/etc/libero",
            "render": "MUJOCO_GL=egl, CUDA_VISIBLE_DEVICES=3",
        },
        "liberoplus": {
            "venv": "/data/tangzh/liberoplus_venv",
            "root": "/data/tangzh/LIBERO-plus-main/libero/libero",
            "config": "LIBERO_CONFIG_PATH=/data/tangzh/r2s2r_libero_eval/liberoplus_cfg",
            "pythonpath": "/data/tangzh/liberoplus_dl/stubs:/data/tangzh/LIBERO-plus-main",
            "note": "需 PYTHONPATH 包含 LIBERO-plus-main(命名空间包 libero.libero) 与 wand stub(149 无 ImageMagick)",
            "render": "MUJOCO_GL=egl, CUDA_VISIBLE_DEVICES=3",
        },
        "stack": {"python": "3.11.18", "robosuite": "1.4.1", "mujoco": "3.2.7"},
        "camera_resolution": [256, 256],
        "control_dt_s": 0.05,
    },
    "runs": {},
    "notes": [
        "所有成功率来自本次真实仿真运行；scripted 策略为使用仿真真值物体位置的规则基线(非视觉 VLA 策略)。",
        "random 策略为 seed 化的 [-1,1] 均匀随机 7 维动作，固定跑满 400 步(20s 仿真)。",
        "未下载任何模型/资产，未安装新包。",
    ],
}
for name, d in runs.items():
    summary["runs"][name] = {
        "benchmark": d["benchmark"],
        "task": d["task"],
        "instruction": d["instruction"],
        "policy": d["policy"],
        "policy_type": d["policy_type"],
        "n_episodes": d["n_episodes"],
        "successes": d["successes"],
        "sr": d["sr"],
        "mean_success_sim_time_s": d["mean_success_sim_time_s"],
        "max_steps": d["max_steps"],
        "control_dt_s": d["control_dt_s"],
        "camera_resolution": d["camera_resolution"],
        "step_wall_ms_mean_of_eps": d["step_wall_ms_mean_of_eps"],
        "render_ms_mean": d["render_ms_mean"],
        "episode_steps": [e["steps"] for e in d["episodes"]],
        "episode_success": [e["success"] for e in d["episodes"]],
        "episode_wall_s": [e["wall_episode_s"] for e in d["episodes"]],
        "raw_file": f"raw/{name}.json",
    }
json.dump(summary, open(os.path.join(base, "libero_eval_results.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)

# contact sheet: 2 rows (PRO, LIBERO-Plus) x 4 cols (step 0, 60, 120, final)
cols = ["step000", "step060", "step120", "success_step148"]
rows = [("libero_pro", "LIBERO-PRO"), ("liberoplus", "LIBERO-Plus")]
tile = 256; pad = 22; label_h = 26
W = len(cols) * (tile + pad) + pad
H = len(rows) * (tile + pad + label_h) + pad + 30
sheet = Image.new("RGB", (W, H), (245, 245, 245))
dr = ImageDraw.Draw(sheet)
try:
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 15)
    fbig = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 17)
except Exception:
    font = ImageFont.load_default(); fbig = font
dr.text((pad, 6), "LIBERO real rollout (scripted oracle, agentview 256x256, episode 0)", fill=(20, 20, 20), font=fbig)
y = 30 + pad
for key, title in rows:
    x = pad
    for c in cols:
        fp = os.path.join(base, "frames", f"scripted_{key}_ep0_{c}.png")
        im = Image.open(fp).convert("RGB").resize((tile, tile))
        sheet.paste(im, (x, y + label_h))
        dr.text((x, y + 4), f"{title} | {c}", fill=(30, 30, 30), font=font)
        x += tile + pad
    y += tile + label_h + pad
sheet.save(os.path.join(base, "frames", "contact_sheet.png"))
print("WROTE libero_eval_results.json and frames/contact_sheet.png")
