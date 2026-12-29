# -*- coding: utf-8 -*-
"""Rejection-sampling fine-tuning (RFT) data: rollout SFT student on training seeds under the same force shell,
keep student chunks from successful or high-reward near-miss episodes, then mix teacher windows -> rft_mix.npz.
Rollout records are cached in rft_rollout_cache.npz to allow re-running the mixing step without re-rolling out."""
import os, sys, time, json
sys.path.insert(0, "/home/fourdvlab/tzh_f2a/work/f2a")
import numpy as np
from f2a_common import (EnvRunner, get_train_seeds, load_f_gate, WORK, F_GATE, MAX_STEPS, H_CHUNK,
                        hold_action, retreat_action)
from f2a_vlm_policy import VLMPolicy

CACHE = os.path.join(WORK, "rft_rollout_cache.npz")


def rollout_record(runner, policy, params, f_gate, retreat_steps=6):
    r = runner.r; fm = runner.fm
    o = runner.reset(params); policy.reset()
    prev_a = np.array([0, 0, 0, 1.0, 0, 0], dtype=float)
    chunk = []; ci = 0
    shell_active = False; shell_left = 0
    recs = []
    steps = 0; done = False; info = {"success": False}
    max_blkz = 0.0; min_bb = 9.0
    while steps < MAX_STEPS and not done:
        if shell_active:
            a = retreat_action(prev_a)
        else:
            if ci >= len(chunk):
                o_before = np.asarray(o, dtype=np.float32).copy()
                chunk = policy.query(o, runner)
                img_before = policy.last_img.copy()
                recs.append((o_before, img_before, np.stack([np.asarray(x, dtype=np.float32) for x in chunk]),
                             float(getattr(policy, "last_cs", 0))))
                ci = 0
            a = chunk[ci]; ci += 1
        o, rw, done, info = r.step(a); steps += 1
        pk, pair = fm.step(runner.d)
        max_blkz = max(max_blkz, float(o[23]))
        bb = float(np.linalg.norm(o[16:18] - o[19:21]))
        min_bb = min(min_bb, bb)
        if pk > f_gate:
            shell_active = True; shell_left = retreat_steps; chunk = []; ci = 0
        elif shell_active:
            shell_left -= 1
            if shell_left <= 0: shell_active = False
        prev_a = a
    succ = bool(info.get("success", False))
    near = (max_blkz > 0.10 and min_bb < 0.16)
    return recs, succ, near, steps, max_blkz, min_bb


def collect_rollouts(runner, pol, seeds, f_gate):
    obs_s, img_s, act_s, cs_s, lens_s = [], [], [], [], []
    n_ok = 0; n_near = 0; n_try = 0; n_chunks = 0
    t0 = time.time()
    for i, params in enumerate(seeds):
        recs, succ, near, steps, maxblk, minbb = rollout_record(runner, pol, params, f_gate)
        n_try += 1
        if succ or near:
            n_ok += int(succ); n_near += int(near)
            for ob, im, ch, cs0 in recs:
                obs_s.append(np.repeat(ob[None, :], H_CHUNK, axis=0))
                img_s.append(np.repeat(im[None, :, :, :], H_CHUNK, axis=0))
                act_s.append(ch.astype(np.float32))
                cvals = []
                c = cs0
                for j in range(H_CHUNK):
                    cvals.append(c)
                    c = c + 1.0 if ch[j][3] < 0 else 0.0
                cs_s.append(np.asarray(cvals, dtype=np.float32))
                lens_s.append(H_CHUNK)
                n_chunks += 1
        print(f"[rft] seed{i} try={n_try} succ={succ} near={near} steps={steps} max_blkz={maxblk:.3f} min_bb={minbb:.3f} kept_chunks={n_chunks} wall={time.time()-t0:.0f}s", flush=True)
        if n_chunks >= 400:
            break
    meta = {"sft_train_rollout_try": n_try, "success": n_ok, "near_miss_kept": n_near, "student_chunks_kept": n_chunks,
            "keep_rule": "episode success OR (block lifted above z=0.10 and block-basket xy distance < 0.16)",
            "rollout_wall_s": round(time.time() - t0, 1)}
    return obs_s, img_s, act_s, cs_s, lens_s, meta


def main():
    f_gate = load_f_gate(F_GATE)
    if os.path.exists(CACHE):
        c = np.load(CACHE, allow_pickle=False)
        obs_s = [c["obs"][i] for i in range(len(c["lens_s"]))]
        img_s = [c["img"][i] for i in range(len(c["lens_s"]))]
        act_s = [c["act"][i] for i in range(len(c["lens_s"]))]
        cs_s = [c["cs"][i] for i in range(len(c["lens_s"]))]
        lens_s = [int(x) for x in c["lens_s"]]
        meta_r = json.loads(str(c["meta"]))
        print("[rft] loaded rollout cache", len(lens_s), flush=True)
    else:
        runner = EnvRunner()
        pol = VLMPolicy(adapter=os.path.join(WORK, "vlm_sft"))
        seeds = get_train_seeds(40, seed=20261229)[:16]
        obs_s, img_s, act_s, cs_s, lens_s, meta_r = collect_rollouts(runner, pol, seeds, f_gate)
        np.savez_compressed(CACHE,
                            obs=np.stack(obs_s) if obs_s else np.zeros((0, H_CHUNK, 27), np.float32),
                            img=np.stack(img_s) if img_s else np.zeros((0, H_CHUNK, 84, 84, 3), np.uint8),
                            act=np.stack(act_s) if act_s else np.zeros((0, H_CHUNK, 6), np.float32),
                            cs=np.stack(cs_s) if cs_s else np.zeros((0, H_CHUNK), np.float32),
                            lens_s=np.asarray(lens_s, dtype=np.int64), meta=np.asarray(json.dumps(meta_r)))
    print("[rft] student rollout meta", json.dumps(meta_r), flush=True)
    # assemble teacher subset
    td = np.load(os.path.join(WORK, "train_data.npz"))
    t_obs, t_act, t_img, t_lens = td["obs"], td["act"], td["img"], td["lens"]
    t_pref = td["pref"]
    t_cs = td["cs"]
    n_chunks = len(lens_s)
    target_teacher_steps = max(400, n_chunks * H_CHUNK)
    o_off, parts_obs, parts_act, parts_img, parts_pref, parts_cs, parts_lens = 0, [], [], [], [], [], []
    for L in t_lens:
        L = int(L)
        if o_off + L > target_teacher_steps and o_off > 0:
            break
        parts_obs.append(t_obs[o_off:o_off + L]); parts_act.append(t_act[o_off:o_off + L])
        parts_img.append(t_img[o_off:o_off + L]); parts_pref.append(t_pref[o_off:o_off + L])
        parts_cs.append(t_cs[o_off:o_off + L]); parts_lens.append(L); o_off += L
    POS_LOW = np.array([-0.42, -0.22, 0.035]); POS_HIGH = np.array([0.26, 0.22, 0.30]); STEP_POS = 0.015
    # teacher parts
    obs_list = [np.concatenate(parts_obs, 0).astype(np.float32)]
    act_list = [np.concatenate(parts_act, 0).astype(np.float32)]
    img_list = [np.concatenate(parts_img, 0)]
    pref_list = [np.concatenate(parts_pref, 0).astype(np.float32)]
    cs_list = [np.concatenate(parts_cs, 0).astype(np.float32)]
    lens_list = [int(x) for x in parts_lens]
    # student chunks: flatten each (H_CHUNK, ...) episode
    for ob, im, ac, cvals, L in zip(obs_s, img_s, act_s, cs_s, lens_s):
        obs_list.append(ob[:L].astype(np.float32))
        act_list.append(ac[:L].astype(np.float32))
        img_list.append(im[:L])
        # reconstruct pref for the chunk from obs[0,12:15] and chunk actions
        p = ob[0, 12:15].astype(np.float64)
        pf = np.zeros((L, 3), dtype=np.float32)
        for j in range(L):
            pf[j] = p
            a = np.clip(ac[j, :3].astype(np.float64), -1, 1)
            p = np.clip(p + a * STEP_POS, POS_LOW, POS_HIGH)
        pref_list.append(pf)
        cs_list.append(cvals[:L].astype(np.float32))
        lens_list.append(L)
    obs = np.concatenate(obs_list, 0)
    act = np.concatenate(act_list, 0)
    img = np.concatenate(img_list, 0)
    pref = np.concatenate(pref_list, 0)
    cs = np.concatenate(cs_list, 0)
    lens = np.asarray(lens_list, dtype=np.int64)
    assert len(obs) == len(act) == len(img) == len(pref) == len(cs) == int(lens.sum()), (len(obs), len(act), int(lens.sum()))
    np.savez_compressed(os.path.join(WORK, "rft_mix.npz"), obs=obs, act=act, img=img, lens=lens, pref=pref, cs=cs)
    meta = dict(meta_r)
    meta.update({"teacher_steps_mixed": int(o_off), "mixed_total_steps": int(len(obs))})
    json.dump(meta, open(os.path.join(WORK, "rft_data_meta.json"), "w"), indent=2)
    print("[rft] DONE", json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
