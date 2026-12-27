# -*- coding: utf-8 -*-
import sys, json, time, numpy as np, mujoco
sys.path.insert(0, r"C:\Users\tzh03\piper_hier_bridge")
sys.path.insert(0, r"C:\Users\tzh03\Downloads\复现结果\P2_训练_148策略RL\scripts")
from skill_runner import GeneralSkillRunner
from local_policy_env import sample_params, yaw_quat
from nets import load_actor, actor_to_numpy, numpy_actor_det

xml_w = r"C:\Users\tzh03\Downloads\复现结果\P1C_图像感知在环\scenes\07_p1c_wristcam.xml"

def eval_ckpt(ckpt, n_ep=20, tag="bc_init"):
    actor, _, _ = load_actor(ckpt)
    w = actor_to_numpy(actor)
    out = {}
    # evaluate: yellow block -> white basket (clean / bias+glare), orange block at left -> white basket (clean / bias+glare)
    for name, kind, body, place_orange_left, bias, glare in [
        ("yellow_clean", "yellow", "yellow_block", False, (0,0), False),
        ("yellow_bias2cm_glare", "yellow", "yellow_block", False, (0.02,-0.015), True),
        ("orange_skill_clean", "orange", "orange_block", True, (0,0), False),
        ("orange_skill_bias2cm_glare", "orange", "orange_block", True, (0.02,-0.015), True),
    ]:
        runner = GeneralSkillRunner(xml_w, block_kind=kind, block_body_name=body)
        m, d = runner.env.m, runner.env.datas[0]
        obid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body)
        oq = m.jnt_qposadr[m.body_jntadr[obid]]
        ok = 0
        rng = np.random.default_rng(4242)  # paired seeds across ckpts
        for i in range(n_ep):
            bx, by, yaw, tx, ty = sample_params(rng, "train")
            runner.global_bias = np.array(bias, dtype=float)
            runner.topcam_glare = glare; runner.topcam_noise = 8.0 if glare else 0.0
            runner.env.perception_mode = "custom"
            _ = runner.reset((bx, by, yaw, tx, ty))
            if place_orange_left:
                ybid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "yellow_block")
                yq = m.jnt_qposadr[m.body_jntadr[ybid]]
                d.qpos[yq:yq+3] = [0.45, -0.15, 0.026]
                d.qpos[oq:oq+3] = [bx, by, 0.028]
                d.qpos[oq+3:oq+7] = yaw_quat(np.deg2rad(yaw))
                mujoco.mj_forward(m, d)
                for _ in range(20): mujoco.mj_step(m, d)
                runner.held_rel = None
                runner._top_obs_init()
            o = runner._current_obs()
            done = False
            for t in range(150):
                a = numpy_actor_det(w, o[None])[0]
                _, _, done, info = runner.env.step(a)
                runner._step_count += 1
                o = runner._current_obs()
                if done: break
            ok += int(info["success"])
        out[name] = {"success_rate": ok/n_ep, "n_ok": ok, "n": n_ep}
        print(f"[{tag}] {name}: {ok}/{n_ep} ({ok/n_ep*100:.1f}%)", flush=True)
    return out

if __name__ == "__main__":
    res = {"bc_init": eval_ckpt(r"C:\Users\tzh03\Downloads\复现结果\P2_训练_148策略RL\ckpt\bc.pt", 20, "bc_init")}
    json.dump(res, open(r"C:\Users\tzh03\piper_hier_bridge\general_skill_bc_init.json", "w"), indent=2)
