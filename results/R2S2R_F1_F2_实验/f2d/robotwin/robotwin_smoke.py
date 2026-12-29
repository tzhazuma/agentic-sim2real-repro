# -*- coding: utf-8 -*-
"""F2-D RoboTwin 2.0 smoke test: env creation + asset loading + 20-50 random/zero action
steps (SAPIEN physics) + render head/wrist camera frame saved as PNG.

Tasks: beat_block_hammer, blocks_ranking_rgb, place_empty_cup (bimanual aloha-agilex).
Usage: python robotwin_smoke.py [--steps 30] [--mode random|zero] [--out /data/tangzh/f12_robotwin/smoke_out]
"""
import os, sys, json, time, argparse
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "3")
ROOT = "/data/tangzh/f12_robotwin/RoboTwin"
os.chdir(ROOT)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
import numpy as np
import yaml
import imageio

TASKS = ["beat_block_hammer", "blocks_ranking_rgb", "place_empty_cup"]


def build_args(task_name, out_dir):
    from envs import CONFIGS_PATH
    with open(os.path.join(CONFIGS_PATH, "demo_clean.yml"), "r", encoding="utf-8") as f:
        args = yaml.load(f.read(), Loader=yaml.FullLoader)
    args["task_name"] = task_name
    with open(os.path.join(CONFIGS_PATH, "_embodiment_config.yml"), "r", encoding="utf-8") as f:
        emb_types = yaml.load(f.read(), Loader=yaml.FullLoader)
    emb = args["embodiment"][0]
    rf = emb_types[emb]["file_path"]
    args["left_robot_file"] = rf
    args["right_robot_file"] = rf
    args["dual_arm_embodied"] = True
    with open(os.path.join(rf, "config.yml"), "r", encoding="utf-8") as f:
        ec = yaml.load(f.read(), Loader=yaml.FullLoader)
    args["left_embodiment_config"] = ec
    args["right_embodiment_config"] = ec
    args["embodiment_name"] = emb
    args["task_config"] = "demo_clean"
    args["save_path"] = out_dir
    args["save_data"] = False
    args["save_freq"] = None
    args["render_freq"] = 0
    args["need_plan"] = True
    args["data_type"] = dict(rgb=True, third_view=False, depth=False, pointcloud=False, observer=False,
                             endpose=True, qpos=True, mesh_segmentation=False, actor_segmentation=False)
    return args


def run_task(task_name, seed, n_steps, mode, out_dir):
    import importlib
    t0 = time.time()
    rec = {"task": task_name, "seed": seed, "n_steps": n_steps, "mode": mode, "ok": False}
    try:
        mod = importlib.import_module(f"envs.{task_name}")
        cls = getattr(mod, task_name)
        task = cls()
        args = build_args(task_name, out_dir)
        task.setup_demo(now_ep_num=0, seed=seed, is_test=True, **args)
        rec["setup_s"] = round(time.time() - t0, 2)
        obs = task.get_obs()
        cam_obs = obs["observation"]
        rec["cameras"] = list(cam_obs.keys())
        rgb0 = np.asarray(cam_obs["head_camera"]["rgb"])
        rec["rgb0_shape"] = list(rgb0.shape)
        p0 = os.path.join(out_dir, f"{task_name}_seed{seed}_step0.png")
        imageio.imwrite(p0, rgb0)
        rec["png_step0"] = p0

        lstate = np.array(task.robot.get_left_arm_jointState(), dtype=float)
        rstate = np.array(task.robot.get_right_arm_jointState(), dtype=float)
        rec["left_joint_dim"] = int(lstate.shape[0])
        rec["right_joint_dim"] = int(rstate.shape[0])
        ql0, qr0 = lstate[:-1].copy(), rstate[:-1].copy()
        rec["home_left_joints"] = [round(float(x), 4) for x in ql0]
        rng = np.random.RandomState(seed)

        t1 = time.time()
        for i in range(n_steps):
            if mode == "random":
                ql = ql0 + rng.normal(0.0, 0.03, size=ql0.shape)
                qr = qr0 + rng.normal(0.0, 0.03, size=qr0.shape)
            else:
                ql, qr = ql0.copy(), qr0.copy()
            task.robot.set_arm_joints(ql, np.zeros_like(ql), "left")
            task.robot.set_arm_joints(qr, np.zeros_like(qr), "right")
            task.robot.set_gripper(0.5, "left")
            task.robot.set_gripper(0.5, "right")
            task.scene.step()
        rec["sim_steps_s"] = round(time.time() - t1, 2)

        lstate2 = np.array(task.robot.get_left_arm_jointState(), dtype=float)
        rstate2 = np.array(task.robot.get_right_arm_jointState(), dtype=float)
        rec["joint_delta_max"] = float(max(np.max(np.abs(lstate2[:-1] - ql0)), np.max(np.abs(rstate2[:-1] - qr0))))
        obs2 = task.get_obs()
        rgb1 = np.asarray(obs2["observation"]["head_camera"]["rgb"])
        p1 = os.path.join(out_dir, f"{task_name}_seed{seed}_step{n_steps}.png")
        imageio.imwrite(p1, rgb1)
        rec["png_final"] = p1
        rec["rgb_final_mean"] = round(float(rgb1.mean()), 2)
        if "left_camera" in obs2["observation"] and "rgb" in obs2["observation"]["left_camera"]:
            wl = np.asarray(obs2["observation"]["left_camera"]["rgb"])
            pw = os.path.join(out_dir, f"{task_name}_seed{seed}_wristL_step{n_steps}.png")
            imageio.imwrite(pw, wl)
            rec["png_wristL"] = pw
        try:
            rec["check_success"] = bool(task.check_success())
        except Exception as ex:
            rec["check_success"] = "err: " + repr(ex)[:120]
        try:
            task.close_env()
        except Exception:
            pass
        rec["wall_s"] = round(time.time() - t0, 2)
        rec["ok"] = True
    except Exception as ex:
        import traceback
        rec["error"] = repr(ex)
        rec["traceback"] = traceback.format_exc()[-3000:]
        rec["wall_s"] = round(time.time() - t0, 2)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--mode", default="random", choices=["random", "zero"])
    ap.add_argument("--out", default="/data/tangzh/f12_robotwin/smoke_out")
    ap.add_argument("--tasks", default=",".join(TASKS))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    res = []
    for tname in args.tasks.split(","):
        r = run_task(tname.strip(), seed=0, n_steps=args.steps, mode=args.mode, out_dir=args.out)
        res.append(r)
        print(json.dumps({k: v for k, v in r.items() if k != "traceback"}), flush=True)
        if "traceback" in r:
            print(r["traceback"], flush=True)
        json.dump(res, open(os.path.join(args.out, "smoke_results.json"), "w"), indent=1)
    print("ALL_DONE n_ok=", sum(1 for r in res if r.get("ok")), "/", len(res), flush=True)


if __name__ == "__main__":
    main()
