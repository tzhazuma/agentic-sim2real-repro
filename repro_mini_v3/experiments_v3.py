"""Mini 2.5D mechanism reproduction of SimEX (failure-driven scene revision +
sandbox verification) and Real2Worlds2Real (world quality/diversity scaling +
skill library).

Reuses sim.py / models.py from repro_mini_v2 unchanged.

Experiments:
  A. SimEX-style difference-driven scene revision with sandbox-guided repair.
     Fixed held-out 100 envs (5 relations x 20), baseline GeomPolicy on N_base
     verified balanced envs, failure-mode diagnosis on a separate diagnosis set,
     2 rounds of N_rev targeted/random candidates, sandbox = multi-scale verifier
     + scene-quality checks.  Conditions: base_only, simEX_rand_revision,
     simEX_diff_revision, simEX_diff_no_sandbox.  3 seeds.
  B1. World quality / diversity scaling: low_quality_unfiltered (bug_prob=0.4,
      no filtering), filtered (multi-scale verifier), filtered_diverse (filtered
      + perturbed training camera/visual), N in {50, 100, 200}, 3 seeds.
  B2. Skill library: 5 relations as skills, 16 envs per skill.  Conditions:
      single (each of 5 single-skill libraries), three (all 10 3-skill subsets),
      five_balanced, five_failure_weighted (diagnose weakest skill on a separate
      diagnosis set and add 16 envs of that skill).  Eval on fixed 5x20 held-out.
      3 seeds.

All numbers are produced by real training/eval runs; nothing is hard-coded.

Usage:
    python experiments_v3.py --out_dir ./results [--device cpu|cuda]
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sim
import models

RELATIONS = list(sim.RELATIONS)
SEEDS_DEFAULT = [0, 1, 2]
COND_ORDER_A = ["base_only", "simEX_rand_revision",
                "simEX_diff_revision", "simEX_diff_no_sandbox"]


# ----------------------------------------------------------------------------
# Small utilities
# ----------------------------------------------------------------------------
def mean_std(values):
    vals = [float(v) for v in values if v is not None]
    if not vals:
        return None, None
    a = np.asarray(vals, dtype=np.float64)
    return float(a.mean()), float(a.std(ddof=0))


def aggregate_scalar(rs, getter, prefix):
    v, s = mean_std([getter(r) for r in rs])
    return {prefix + "_mean": v, prefix + "_std": s}


# ----------------------------------------------------------------------------
# Environment pools (balanced across the 5 relations)
# ----------------------------------------------------------------------------
def balanced_pool(n, seed, verifier="multiscale", bug_prob=0.4, relation_list=None):
    """Generate n verified programs balanced across relation_list.

    verifier: "multiscale" (multi-scale verifier), "fixed" (original near-miss
    verifier), or "none" (no filtering at all; raw first n/len candidates).
    """
    rels = list(relation_list) if relation_list is not None else RELATIONS
    assert n % len(rels) == 0, "n must be divisible by number of relations"
    per_rel = n // len(rels)
    rng = np.random.default_rng(seed)
    out = []
    trials = 0
    idx = 0
    for rel in rels:
        got = 0
        while got < per_rel:
            p = sim.sample_raw_program(idx, rng, bug_prob=bug_prob, relation=rel)
            idx += 1
            trials += 1
            if verifier == "none":
                passed = True
            elif verifier == "fixed":
                passed = bool(p["verified"])
            elif verifier == "multiscale":
                passed = bool(sim.verify_env(p, mode="multiscale")["passed"])
            else:
                raise ValueError(verifier)
            if passed:
                p["verified"] = bool(sim.verify_env(p, mode="multiscale")["passed"])
                p["idx"] = len(out)
                out.append(p)
                got += 1
    info = {"n_requested": n, "candidates_tested": trials,
            "valid_rate": float(n / trials) if trials else None,
            "verifier": verifier, "bug_prob": bug_prob}
    return out, info


def build_heldout(n_per_rel=20, seed=900000, verifier="fixed", bug_prob=0.4):
    """Fixed held-out evaluation set: n_per_rel envs per relation + OOD camera."""
    rels = RELATIONS
    envs, info = balanced_pool(n_per_rel * len(rels), seed=seed,
                               verifier=verifier, bug_prob=bug_prob)
    rng2 = np.random.default_rng(seed + 17)
    for e in envs:
        e["eval_camera_ood"] = sim.sample_camera(rng2, "ood")
        e["eval_visual_ood"] = sim.sample_visual(rng2, "ood")
    return envs, info


# ----------------------------------------------------------------------------
# Failure-region definition and targeted scene sampling
# ----------------------------------------------------------------------------
def region_bins_for_relation(rel):
    if rel in ("stacking", "orientation"):
        return ["yawB_bin0", "yawB_bin1", "yawB_bin2"]
    if rel == "placement":
        return ["yawM_bin0", "yawM_bin1", "yawM_bin2"]
    return ["quad_LL", "quad_RL", "quad_LU", "quad_RU"]


def region_of_scene(scene, rel):
    if rel in ("stacking", "orientation"):
        b = int(np.clip(np.floor(scene["yaw"]["B"] / np.pi * 3), 0, 2))
        return f"yawB_bin{b}"
    if rel == "placement":
        b = int(np.clip(np.floor(scene["yaw"]["M"] / np.pi * 3), 0, 2))
        return f"yawM_bin{b}"
    tgt, _ = sim.base_target(scene, rel)
    b = (1 if tgt[0] >= 0 else 0) + (2 if tgt[1] >= 0 else 0)
    return ["quad_LL", "quad_RL", "quad_LU", "quad_RU"][b]


def sample_scene_targeted(rng, rel, region):
    for _ in range(30000):
        sc = sim.sample_scene(rng, rel)
        if region_of_scene(sc, rel) == region:
            return sc
    raise RuntimeError(f"could not sample targeted scene rel={rel} region={region}")


# ----------------------------------------------------------------------------
# Sandbox verification: multi-scale verifier + scene quality checks
# ----------------------------------------------------------------------------
def scene_quality_checks(program):
    scene = program["scene"]
    rel = program["relation"]
    tgt, _ = sim.base_target(scene, rel)
    in_bounds = bool(sim.BOUND_X[0] <= tgt[0] <= sim.BOUND_X[1] and
                     sim.BOUND_Y[0] <= tgt[1] <= sim.BOUND_Y[1])
    keys = ["A", "B", "M", "D"]
    min_d = min(float(np.linalg.norm(scene["pos"][keys[i]] - scene["pos"][keys[j]]))
                for i in range(4) for j in range(i + 1, 4))
    start = sim.make_state(scene["pos"]["A"], scene["yaw"]["A"])
    return {
        "target_in_bounds": in_bounds,
        "no_overlap": bool(min_d >= 0.10),
        "start_outside_true_tol": bool(not sim.true_check(start, scene, rel)),
        "min_object_distance": min_d,
    }


def sandbox_verify(program):
    v = sim.verify_env(program, mode="multiscale")
    q = scene_quality_checks(program)
    passed = bool(v["passed"] and q["target_in_bounds"] and
                  q["no_overlap"] and q["start_outside_true_tol"])
    return {"passed": passed, "verify": v, "quality": q}


# ----------------------------------------------------------------------------
# Candidate generation (random vs failure-driven)
# ----------------------------------------------------------------------------
def make_candidates(n, rng, mode, worst_rel, worst_region, bug_prob, start_idx):
    progs = []
    for i in range(n):
        if mode == "diff":
            rel = worst_rel
            scene = sample_scene_targeted(rng, rel, worst_region)
        elif mode == "rand":
            rel = RELATIONS[i % len(RELATIONS)]
            scene = sim.sample_scene(rng, rel)
        else:
            raise ValueError(mode)
        if rng.random() < bug_prob:
            bug = str(rng.choice(sim.available_bugs(rel)))
        else:
            bug = "none"
        prog = sim.make_program(start_idx + i, rel, scene, bug, rng)
        progs.append(prog)
    return progs


def label_error_fraction(programs, seed):
    if not programs:
        return None
    rng = np.random.default_rng(seed)
    bad = 0
    for p in programs:
        st = sim.expert_plan(p, rng)
        bad += int(sim.is_label_corrupted(st, p))
    return float(bad / len(programs))


# ----------------------------------------------------------------------------
# Training data builders
# ----------------------------------------------------------------------------
def build_diverse_training_data(programs, rng, cam_rng):
    """Same 1 demo per env, but training camera/visual are perturbed.

    Uses a separate RNG for camera/visual draws so expert-target labels and obs
    noise stream stay aligned with the non-diverse filtered condition.
    """
    samples = []
    for p in programs:
        cam = sim.sample_camera(cam_rng, "perturb")
        vis = sim.sample_visual(cam_rng, "perturb")
        samples.append(sim.demo_from_program(p, rng, camera=cam, visual=vis))
    return samples


def train_model(programs, seed, epochs, hidden, device, data_seed, diverse=False):
    rng_data = np.random.default_rng(data_seed)
    if diverse:
        cam_rng = np.random.default_rng(data_seed + 77777)
        samples = build_diverse_training_data(programs, rng_data, cam_rng)
    else:
        samples = sim.build_training_data(programs, rng_data, k=1)
    model, tt = models.train_policy(samples, "geom", seed=seed, device=device,
                                    epochs=epochs, hidden=hidden)
    return model, samples, float(tt)


# ----------------------------------------------------------------------------
# Detailed evaluation (per-env / per-region, same rendering as models.eval_policy)
# ----------------------------------------------------------------------------
@torch.no_grad()
def eval_detailed(model, envs, device="cpu", ood=False, eval_seed=777, batch_size=256):
    rng = np.random.default_rng(eval_seed)
    obs_list, cam_list, anchor_list = [], [], []
    for e in envs:
        if ood:
            obs, meta = sim.render_observation(
                e, rng, camera=e["eval_camera_ood"], visual=e["eval_visual_ood"],
                noise_scale=1.5)
        else:
            obs, meta = sim.render_observation(
                e, rng, camera=e["camera"], visual=e["visual"], noise_scale=1.0)
        obs_list.append(obs)
        cam_list.append(meta["cam_vec"])
        anchor_list.append(meta["anchor_slot"])
    obs_np = np.stack(obs_list).astype(np.float32)
    cams = np.stack(cam_list).astype(np.float32)
    model.eval()
    pred_xy, pred_yaw, pred_anchor = [], [], []
    for start in range(0, len(envs), batch_size):
        sl = slice(start, start + batch_size)
        ob = torch.tensor(obs_np[sl], device=device)
        det_uv = ob[:, sim.DET_START:sim.DET_START + sim.N_DET * sim.DET_DIM].reshape(
            -1, sim.N_DET, sim.DET_DIM)[:, :, :2]
        anchor_uv, delta, yaw_vec, logits = model(ob, det_uv)
        anchor_uv = anchor_uv.cpu().numpy()
        delta = delta.cpu().numpy()
        yaw_vec = yaw_vec.cpu().numpy()
        for j in range(anchor_uv.shape[0]):
            p0 = sim.unproject_from_vector(cams[start + j], float(anchor_uv[j, 0]),
                                           float(anchor_uv[j, 1]), z_plane=0.0)
            pred_xy.append(p0 + delta[j])
        pred_anchor.append(logits.argmax(dim=-1).cpu().numpy())
        pred_yaw.append(0.5 * np.arctan2(yaw_vec[:, 1], yaw_vec[:, 0]))
    pred_xy = np.stack(pred_xy).reshape(-1, 2)
    pred_yaw = np.concatenate(pred_yaw)
    pred_anchor = np.concatenate(pred_anchor)

    per_rel = {r: [0, 0] for r in RELATIONS}
    per_region = {r: {reg: [0, 0] for reg in region_bins_for_relation(r)}
                  for r in RELATIONS}
    events = []
    anchor_hits = 0
    pos_errs, yaw_errs = [], []
    for i, e in enumerate(envs):
        rel = e["relation"]
        reg = region_of_scene(e["scene"], rel)
        st = sim.make_state(pred_xy[i], pred_yaw[i])
        ok = bool(sim.true_check(st, e["scene"], rel))
        per_rel[rel][1] += 1
        per_rel[rel][0] += int(ok)
        per_region[rel][reg][1] += 1
        per_region[rel][reg][0] += int(ok)
        events.append({"idx": i, "relation": rel, "region": reg, "success": int(ok)})
        anchor_hits += int(pred_anchor[i] == anchor_list[i])
        tgt, yaw_ref = sim.base_target(e["scene"], rel)
        pos_errs.append(float(np.linalg.norm(pred_xy[i] - tgt)))
        if yaw_ref is not None:
            yaw_errs.append(float(sim.angle_diff_mod_pi(pred_yaw[i], yaw_ref)))
    n = len(envs)
    summary = {
        "success": float(sum(v[0] for v in per_rel.values()) / n),
        "n": n,
        "per_relation": {r: float(v[0] / v[1]) for r, v in per_rel.items()},
        "per_region": {
            r: {reg: {"n": v[1], "success": float(v[0] / v[1]) if v[1] else None}
                for reg, v in regs.items()}
            for r, regs in per_region.items()},
        "anchor_acc": float(anchor_hits / n),
        "mean_pos_err_m": float(np.mean(pos_errs)),
        "mean_yaw_err_deg": float(np.degrees(np.mean(yaw_errs))) if yaw_errs else None,
    }
    return summary, events


def diagnosis_from_events(sum_def, events_def, sum_ood, events_ood):
    rel_scores = {r: float(0.5 * (sum_def["per_relation"][r] +
                                  sum_ood["per_relation"][r])) for r in RELATIONS}
    worst_rel = min(RELATIONS, key=lambda r: (rel_scores[r], RELATIONS.index(r)))
    reg_names = region_bins_for_relation(worst_rel)
    counts = {reg: [0, 0] for reg in reg_names}
    for ev in list(events_def) + list(events_ood):
        if ev["relation"] == worst_rel:
            counts[ev["region"]][1] += 1
            counts[ev["region"]][0] += ev["success"]
    region_scores = {reg: float(counts[reg][0] / counts[reg][1]) if counts[reg][1] else 0.0
                     for reg in reg_names}
    worst_region = min(reg_names, key=lambda reg: (region_scores[reg], reg_names.index(reg)))
    return {
        "worst_relation": worst_rel,
        "worst_region": worst_region,
        "relation_scores": rel_scores,
        "region_scores": region_scores,
        "region_counts": {reg: int(counts[reg][1]) for reg in reg_names},
    }


def subset_success(events, rel, reg):
    sel = [e for e in events if e["relation"] == rel and e["region"] == reg]
    if not sel:
        return {"n": 0, "success": None}
    return {"n": len(sel), "success": float(np.mean([e["success"] for e in sel]))}


# ----------------------------------------------------------------------------
# Experiment A: SimEX-style failure-driven revision + sandbox verification
# ----------------------------------------------------------------------------
def run_A(seeds, epochs, hidden, device, n_base, n_rev, rounds,
          eval_envs, diag_envs, log):
    runs = []
    for seed in seeds:
        t0 = time.time()
        base_progs, base_info = balanced_pool(
            n_base, seed=100000 + n_base * 100 + seed, verifier="multiscale")
        data_seed = 300000 + n_base * 100 + seed
        model, samples, tt = train_model(base_progs, seed, epochs, hidden, device,
                                         data_seed, diverse=False)
        evd_sum, evd_ev = eval_detailed(model, eval_envs, device=device, ood=False)
        evo_sum, evo_ev = eval_detailed(model, eval_envs, device=device, ood=True)
        dgd_sum, dgd_ev = eval_detailed(model, diag_envs, device=device, ood=False)
        dgo_sum, dgo_ev = eval_detailed(model, diag_envs, device=device, ood=True)
        base_diag = diagnosis_from_events(dgd_sum, dgd_ev, dgo_sum, dgo_ev)
        target_rel = base_diag["worst_relation"]
        target_reg = base_diag["worst_region"]
        ts_def = subset_success(evd_ev, target_rel, target_reg)
        ts_ood = subset_success(evo_ev, target_rel, target_reg)
        rec = {
            "exp": "A", "condition": "base_only", "seed": seed, "round": 0,
            "n_programs": len(base_progs), "n_samples": len(samples),
            "label_error_rate": float(np.mean([s["corrupted"] for s in samples])),
            "candidate_stats": None,
            "pool_info": base_info,
            "train_time_s": tt,
            "eval_default": evd_sum, "eval_ood": evo_sum,
            "target_subset": {
                "relation": target_rel, "region": target_reg,
                "n_default": ts_def["n"], "n_ood": ts_ood["n"],
                "success_default": ts_def["success"],
                "success_ood": ts_ood["success"],
            },
            "diagnosis": base_diag,
            "round_time_s": float(time.time() - t0),
        }
        runs.append(rec)
        log(f"[A] seed={seed} base_only round=0 n={len(base_progs)} "
            f"corrupt={rec['label_error_rate']:.3f} train={tt:.1f}s "
            f"succ={evd_sum['success']:.3f} ood={evo_sum['success']:.3f} "
            f"diag={target_rel}/{target_reg} "
            f"target_region={ts_def['success']:.3f}/{ts_ood['success']}")

        conds = [
            ("simEX_rand_revision", "rand", True),
            ("simEX_diff_revision", "diff", True),
            ("simEX_diff_no_sandbox", "diff", False),
        ]
        for cond, mode, use_sandbox in conds:
            accum = list(base_progs)
            current_diag = base_diag
            next_idx = 1000000 + seed * 100000
            for r in range(1, rounds + 1):
                t_r = time.time()
                # Same RNG seed per (seed, round) across conditions -> comparable
                # candidate budgets; diff_sandbox and diff_no_sandbox see the
                # identical candidate sequence in round 1.
                cand_rng = np.random.default_rng(500000 + seed * 1000 + r * 17)
                cands = make_candidates(
                    n_rev, cand_rng, mode,
                    current_diag["worst_relation"], current_diag["worst_region"],
                    bug_prob=0.4, start_idx=next_idx)
                next_idx += n_rev
                sb = [sandbox_verify(p) for p in cands]
                n_pass = sum(int(s["passed"]) for s in sb)
                n_vfail = sum(int(not s["verify"]["passed"]) for s in sb)
                n_qfail = sum(int(not (s["quality"]["target_in_bounds"] and
                                       s["quality"]["no_overlap"] and
                                       s["quality"]["start_outside_true_tol"]))
                              for s in sb)
                if use_sandbox:
                    accepted = [p for p, s in zip(cands, sb) if s["passed"]]
                else:
                    accepted = list(cands)
                accum.extend(accepted)
                cand_le = label_error_fraction(cands, 600000 + seed * 100 + r)
                acc_le = label_error_fraction(accepted, 600100 + seed * 100 + r)
                model, samples, tt = train_model(
                    accum, seed, epochs, hidden, device, data_seed, diverse=False)
                evd_sum, evd_ev = eval_detailed(model, eval_envs, device=device, ood=False)
                evo_sum, evo_ev = eval_detailed(model, eval_envs, device=device, ood=True)
                dgd_sum, dgd_ev = eval_detailed(model, diag_envs, device=device, ood=False)
                dgo_sum, dgo_ev = eval_detailed(model, diag_envs, device=device, ood=True)
                diag_new = diagnosis_from_events(dgd_sum, dgd_ev, dgo_sum, dgo_ev)
                ts_def = subset_success(evd_ev, target_rel, target_reg)
                ts_ood = subset_success(evo_ev, target_rel, target_reg)
                rec = {
                    "exp": "A", "condition": cond, "seed": seed, "round": r,
                    "n_programs": len(accum), "n_samples": len(samples),
                    "label_error_rate": float(np.mean([s["corrupted"] for s in samples])),
                    "candidate_stats": {
                        "mode": mode, "use_sandbox": use_sandbox,
                        "n_candidates": len(cands),
                        "sandbox_passed": n_pass,
                        "sandbox_pass_rate": float(n_pass / len(cands)),
                        "verify_multiscale_failed": n_vfail,
                        "quality_failed": n_qfail,
                        "accepted": len(accepted),
                        "candidate_label_error_rate": cand_le,
                        "accepted_label_error_rate": acc_le,
                        "sampled_relation": current_diag["worst_relation"]
                        if mode == "diff" else "balanced_5",
                        "sampled_region": current_diag["worst_region"]
                        if mode == "diff" else "all",
                    },
                    "pool_info": None,
                    "train_time_s": tt,
                    "eval_default": evd_sum, "eval_ood": evo_sum,
                    "target_subset": {
                        "relation": target_rel, "region": target_reg,
                        "n_default": ts_def["n"], "n_ood": ts_ood["n"],
                        "success_default": ts_def["success"],
                        "success_ood": ts_ood["success"],
                    },
                    "diagnosis": diag_new,
                    "round_time_s": float(time.time() - t_r),
                }
                runs.append(rec)
                cs = rec["candidate_stats"]
                log(f"[A] seed={seed} {cond} round={r} n={len(accum)} "
                    f"cand={cs['n_candidates']} sandbox_pass={cs['sandbox_pass_rate']:.3f} "
                    f"label_err={rec['label_error_rate']:.3f} train={tt:.1f}s "
                    f"succ={evd_sum['success']:.3f} ood={evo_sum['success']:.3f} "
                    f"target_region={ts_def['success']:.3f}/{ts_ood['success']}")
                current_diag = diag_new
    return runs


def aggregate_A(runs):
    out = {}
    for cond in COND_ORDER_A:
        out[cond] = {}
        rds = sorted(set(r["round"] for r in runs if r["condition"] == cond))
        for rd in rds:
            rs = [r for r in runs if r["condition"] == cond and r["round"] == rd]
            a = {"round": rd, "n_runs": len(rs), "seeds": [r["seed"] for r in rs]}
            a.update(aggregate_scalar(rs, lambda r: r["n_programs"], "n_programs"))
            a.update(aggregate_scalar(rs, lambda r: r["n_samples"], "n_samples"))
            a.update(aggregate_scalar(rs, lambda r: r["label_error_rate"], "label_error_rate"))
            a.update(aggregate_scalar(rs, lambda r: r["train_time_s"], "train_time_s"))
            a.update(aggregate_scalar(rs, lambda r: r["eval_default"]["success"],
                                      "success_default"))
            a.update(aggregate_scalar(rs, lambda r: r["eval_ood"]["success"],
                                      "success_ood"))
            a.update(aggregate_scalar(rs, lambda r: r["eval_default"]["anchor_acc"],
                                      "anchor_acc_default"))
            a.update(aggregate_scalar(rs, lambda r: r["eval_ood"]["anchor_acc"],
                                      "anchor_acc_ood"))
            target_rels = [r["target_subset"]["relation"] for r in rs]
            target_regs = [r["target_subset"]["region"] for r in rs]
            a["target_relations"] = target_rels
            a["target_regions"] = target_regs
            a.update(aggregate_scalar(
                rs, lambda r: r["eval_default"]["per_relation"][r["target_subset"]["relation"]],
                "target_relation_success_default"))
            a.update(aggregate_scalar(
                rs, lambda r: r["eval_ood"]["per_relation"][r["target_subset"]["relation"]],
                "target_relation_success_ood"))
            a.update(aggregate_scalar(
                rs, lambda r: r["target_subset"]["success_default"],
                "target_region_success_default"))
            a.update(aggregate_scalar(
                rs, lambda r: r["target_subset"]["success_ood"],
                "target_region_success_ood"))
            a["per_relation_default"] = {}
            a["per_relation_ood"] = {}
            for rel in RELATIONS:
                m, s = mean_std([r["eval_default"]["per_relation"][rel] for r in rs])
                a["per_relation_default"][rel] = {"mean": m, "std": s}
                m, s = mean_std([r["eval_ood"]["per_relation"][rel] for r in rs])
                a["per_relation_ood"][rel] = {"mean": m, "std": s}
            cs_list = [r["candidate_stats"] for r in rs if r["candidate_stats"]]
            if cs_list:
                a["candidate_stats"] = {
                    "n_candidates_mean": float(np.mean([c["n_candidates"] for c in cs_list])),
                    "sandbox_pass_rate_mean": float(np.mean([c["sandbox_pass_rate"] for c in cs_list])),
                    "sandbox_pass_rate_std": float(np.std([c["sandbox_pass_rate"] for c in cs_list])),
                    "verify_multiscale_failed_mean": float(np.mean([c["verify_multiscale_failed"] for c in cs_list])),
                    "quality_failed_mean": float(np.mean([c["quality_failed"] for c in cs_list])),
                    "accepted_mean": float(np.mean([c["accepted"] for c in cs_list])),
                    "candidate_label_error_rate_mean": float(np.mean(
                        [c["candidate_label_error_rate"] for c in cs_list
                         if c["candidate_label_error_rate"] is not None])),
                    "accepted_label_error_rate_mean": float(np.mean(
                        [c["accepted_label_error_rate"] for c in cs_list
                         if c["accepted_label_error_rate"] is not None])),
                }
            out[cond][str(rd)] = a
    return out


# ----------------------------------------------------------------------------
# Experiment B1: world quality / diversity scaling
# ----------------------------------------------------------------------------
def world_quality_stats(programs, seed):
    if not programs:
        return {}
    ms = [bool(sim.verify_env(p, mode="multiscale")["passed"]) for p in programs]
    fx = [bool(sim.verify_env(p, mode="fixed")["passed"]) for p in programs]
    clean = [p["bug"] == "none" for p in programs]
    return {
        "multiscale_pass_rate": float(np.mean(ms)),
        "fixed_pass_rate": float(np.mean(fx)),
        "clean_checker_frac": float(np.mean(clean)),
        "fixed_false_positive_rate": float(np.mean([f and not m for f, m in zip(fx, ms)])),
    }


def run_B1(seeds, epochs, hidden, device, eval_envs, Ns, log):
    runs = []
    for N in Ns:
        for seed in seeds:
            t0 = time.time()
            pseed = 100000 + N * 100 + seed
            pool_f, info_f = balanced_pool(N, seed=pseed, verifier="multiscale")
            pool_u, info_u = balanced_pool(N, seed=pseed, verifier="none")
            stats_f = world_quality_stats(pool_f, seed)
            stats_u = world_quality_stats(pool_u, seed)
            data_seed = 300000 + N * 100 + seed
            for cond, pool, diverse, info, wstats in [
                ("low_quality_unfiltered", pool_u, False, info_u, stats_u),
                ("filtered", pool_f, False, info_f, stats_f),
                ("filtered_diverse", pool_f, True, info_f, stats_f),
            ]:
                model, samples, tt = train_model(
                    pool, seed, epochs, hidden, device, data_seed, diverse=diverse)
                evd_sum, _ = eval_detailed(model, eval_envs, device=device, ood=False)
                evo_sum, _ = eval_detailed(model, eval_envs, device=device, ood=True)
                rec = {
                    "exp": "B1", "condition": cond, "N": N, "seed": seed,
                    "n_programs": len(pool), "n_samples": len(samples),
                    "label_error_rate": float(np.mean([s["corrupted"] for s in samples])),
                    "pool_info": info,
                    "world_stats": wstats,
                    "train_time_s": tt,
                    "eval_default": evd_sum, "eval_ood": evo_sum,
                    "wall_time_s": float(time.time() - t0),
                }
                runs.append(rec)
                log(f"[B1] N={N} seed={seed} {cond} corrupt={rec['label_error_rate']:.3f} "
                    f"valid={info['valid_rate']:.3f} train={tt:.1f}s "
                    f"succ={evd_sum['success']:.3f} ood={evo_sum['success']:.3f} "
                    f"anchor={evd_sum['anchor_acc']:.3f}")
    return runs


def aggregate_B1(runs):
    out = {}
    for cond in ["low_quality_unfiltered", "filtered", "filtered_diverse"]:
        out[cond] = {}
        Ns = sorted(set(r["N"] for r in runs if r["condition"] == cond))
        for N in Ns:
            rs = [r for r in runs if r["condition"] == cond and r["N"] == N]
            a = {"N": N, "n_runs": len(rs), "seeds": [r["seed"] for r in rs]}
            a.update(aggregate_scalar(rs, lambda r: r["eval_default"]["success"],
                                      "success_default"))
            a.update(aggregate_scalar(rs, lambda r: r["eval_ood"]["success"],
                                      "success_ood"))
            a.update(aggregate_scalar(rs, lambda r: r["eval_default"]["anchor_acc"],
                                      "anchor_acc_default"))
            a.update(aggregate_scalar(rs, lambda r: r["eval_ood"]["anchor_acc"],
                                      "anchor_acc_ood"))
            a.update(aggregate_scalar(rs, lambda r: r["label_error_rate"],
                                      "label_error_rate"))
            a.update(aggregate_scalar(rs, lambda r: r["pool_info"]["valid_rate"],
                                      "valid_rate"))
            a.update(aggregate_scalar(rs, lambda r: r["world_stats"]["multiscale_pass_rate"],
                                      "multiscale_pass_rate"))
            a.update(aggregate_scalar(rs, lambda r: r["world_stats"]["fixed_pass_rate"],
                                      "fixed_pass_rate"))
            a.update(aggregate_scalar(rs, lambda r: r["train_time_s"], "train_time_s"))
            a["per_relation_default"] = {}
            a["per_relation_ood"] = {}
            for rel in RELATIONS:
                m, s = mean_std([r["eval_default"]["per_relation"][rel] for r in rs])
                a["per_relation_default"][rel] = {"mean": m, "std": s}
                m, s = mean_std([r["eval_ood"]["per_relation"][rel] for r in rs])
                a["per_relation_ood"][rel] = {"mean": m, "std": s}
            out[cond][str(N)] = a
    return out


# ----------------------------------------------------------------------------
# Experiment B2: skill library scaling / composition
# ----------------------------------------------------------------------------
def skill_run_record(run, summary_def, summary_ood, subset, extra=None):
    unseen = [r for r in RELATIONS if r not in subset]
    def mean_skills(summary, skills):
        if not skills:
            return None
        return float(np.mean([summary["per_relation"][r] for r in skills]))
    worst_def = min(subset, key=lambda r: (summary_def["per_relation"][r], RELATIONS.index(r)))
    worst_ood = min(subset, key=lambda r: (summary_ood["per_relation"][r], RELATIONS.index(r)))
    rec = {
        "exp": "B2", "condition": run["condition"], "seed": run["seed"],
        "subset": list(subset), "n_subset": len(subset),
        "n_programs": run["n_programs"], "n_samples": run["n_samples"],
        "label_error_rate": run["label_error_rate"],
        "train_time_s": run["train_time_s"],
        "eval_default": summary_def, "eval_ood": summary_ood,
        "unseen_skills": unseen,
        "unseen_success_default": mean_skills(summary_def, unseen),
        "unseen_success_ood": mean_skills(summary_ood, unseen),
        "worst_skill_default": worst_def,
        "worst_skill_success_default": summary_def["per_relation"][worst_def],
        "worst_skill_ood": worst_ood,
        "worst_skill_success_ood": summary_ood["per_relation"][worst_ood],
    }
    if extra:
        rec.update(extra)
    return rec


def run_B2(seeds, epochs, hidden, device, eval_envs, diag_envs, per_skill, log):
    runs = []
    for seed in seeds:
        pools = {}
        for si, rel in enumerate(RELATIONS):
            pool, info = balanced_pool(per_skill, seed=400000 + seed * 100 + si * 7,
                                       verifier="multiscale", relation_list=[rel])
            pools[rel] = pool
        data_seed = 450000 + seed

        def do_train_and_eval(progs, cond, subset, extra=None):
            model, samples, tt = train_model(progs, seed, epochs, hidden, device,
                                             data_seed, diverse=False)
            sd, _ = eval_detailed(model, eval_envs, device=device, ood=False)
            so, _ = eval_detailed(model, eval_envs, device=device, ood=True)
            run = {"condition": cond, "seed": seed, "n_programs": len(progs),
                   "n_samples": len(samples),
                   "label_error_rate": float(np.mean([s["corrupted"] for s in samples])),
                   "train_time_s": tt}
            rec = skill_run_record(run, sd, so, subset, extra=extra)
            runs.append(rec)
            log(f"[B2] seed={seed} {cond} subset={list(subset)} n={len(progs)} "
                f"train={tt:.1f}s succ={sd['success']:.3f} ood={so['success']:.3f} "
                f"unseen={rec['unseen_success_default']} "
                f"worst={rec['worst_skill_default']}:{rec['worst_skill_success_default']:.3f}")
            return model, sd, so, rec

        # single-skill libraries (all 5)
        for rel in RELATIONS:
            do_train_and_eval(pools[rel], "single", [rel])

        # three-skill libraries (all 10 subsets)
        for combo in itertools.combinations(RELATIONS, 3):
            progs = []
            for rel in combo:
                progs.extend(pools[rel])
            do_train_and_eval(progs, "three", list(combo))

        # five_balanced
        progs5 = []
        for rel in RELATIONS:
            progs5.extend(pools[rel])
        model5, sd5, so5, rec5 = do_train_and_eval(progs5, "five_balanced", RELATIONS)
        # diagnose weakest skill on separate diagnosis set (default + OOD)
        dgd_sum, _ = eval_detailed(model5, diag_envs, device=device, ood=False)
        dgo_sum, _ = eval_detailed(model5, diag_envs, device=device, ood=True)
        comb_scores = {rel: float(0.5 * (dgd_sum["per_relation"][rel] +
                                         dgo_sum["per_relation"][rel]))
                       for rel in RELATIONS}
        weak = min(RELATIONS, key=lambda r: (comb_scores[r], RELATIONS.index(r)))
        extra_pool, _ = balanced_pool(
            per_skill, seed=460000 + seed * 10 + RELATIONS.index(weak),
            verifier="multiscale", relation_list=[weak])
        progs_w = progs5 + extra_pool
        do_train_and_eval(
            progs_w, "five_failure_weighted", RELATIONS,
            extra={"diagnosed_weakest_skill": weak,
                   "diagnosis_scores": comb_scores,
                   "added_skill": weak,
                   "n_added_programs": len(extra_pool)})
    return runs


def aggregate_B2(runs):
    out = {}
    for cond in ["single", "three", "five_balanced", "five_failure_weighted"]:
        rs = [r for r in runs if r["condition"] == cond]
        a = {"n_runs": len(rs), "seeds": sorted(set(r["seed"] for r in rs))}
        a.update(aggregate_scalar(rs, lambda r: r["eval_default"]["success"],
                                  "success_default"))
        a.update(aggregate_scalar(rs, lambda r: r["eval_ood"]["success"],
                                  "success_ood"))
        a.update(aggregate_scalar(rs, lambda r: r["eval_default"]["anchor_acc"],
                                  "anchor_acc_default"))
        a.update(aggregate_scalar(rs, lambda r: r["eval_ood"]["anchor_acc"],
                                  "anchor_acc_ood"))
        a.update(aggregate_scalar(rs, lambda r: r["unseen_success_default"],
                                  "unseen_success_default"))
        a.update(aggregate_scalar(rs, lambda r: r["unseen_success_ood"],
                                  "unseen_success_ood"))
        a.update(aggregate_scalar(rs, lambda r: r["worst_skill_success_default"],
                                  "worst_skill_success_default"))
        a.update(aggregate_scalar(rs, lambda r: r["n_programs"], "n_programs"))
        a.update(aggregate_scalar(rs, lambda r: r["train_time_s"], "train_time_s"))
        a["per_skill_default"] = {}
        a["per_skill_ood"] = {}
        for rel in RELATIONS:
            m, s = mean_std([r["eval_default"]["per_relation"][rel] for r in rs])
            a["per_skill_default"][rel] = {"mean": m, "std": s}
            m, s = mean_std([r["eval_ood"]["per_relation"][rel] for r in rs])
            a["per_skill_ood"][rel] = {"mean": m, "std": s}
        if cond == "five_failure_weighted":
            weaks = [r.get("diagnosed_weakest_skill") for r in rs]
            a["diagnosed_weakest_skills"] = weaks
        out[cond] = a

    # single-skill 5x5 transfer matrix (library skill x eval skill), default & OOD
    matrix_def, matrix_ood = {}, {}
    for lib in RELATIONS:
        matrix_def[lib], matrix_ood[lib] = {}, {}
        for evrel in RELATIONS:
            rs = [r for r in runs if r["condition"] == "single" and
                  r["subset"] == [lib]]
            m, s = mean_std([r["eval_default"]["per_relation"][evrel] for r in rs])
            matrix_def[lib][evrel] = {"mean": m, "std": s}
            m, s = mean_std([r["eval_ood"]["per_relation"][evrel] for r in rs])
            matrix_ood[lib][evrel] = {"mean": m, "std": s}
    out["single_transfer_matrix_default"] = matrix_def
    out["single_transfer_matrix_ood"] = matrix_ood

    # three-skill per-subset summary
    subsets = sorted(set(tuple(r["subset"]) for r in runs if r["condition"] == "three"))
    three_by_subset = {}
    for sub in subsets:
        rs = [r for r in runs if r["condition"] == "three" and tuple(r["subset"]) == sub]
        m, s = mean_std([r["eval_default"]["success"] for r in rs])
        mo, so = mean_std([r["eval_ood"]["success"] for r in rs])
        mu, su = mean_std([r["unseen_success_default"] for r in rs])
        three_by_subset["+".join(sub)] = {
            "success_default_mean": m, "success_default_std": s,
            "success_ood_mean": mo, "success_ood_std": so,
            "unseen_success_default_mean": mu, "unseen_success_default_std": su,
        }
    out["three_by_subset"] = three_by_subset
    return out


# ----------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------
def plot_A(summary_A, plots_dir):
    labels = COND_ORDER_A
    nice = ["base_only", "rand_revision\n(sandbox)", "diff_revision\n(sandbox)",
            "diff_no_sandbox"]
    final_rounds = {}
    for c in labels:
        final_rounds[c] = max(int(k) for k in summary_A[c].keys())
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    x = np.arange(len(labels))
    w = 0.36
    vals_d = [summary_A[c][str(final_rounds[c])]["success_default_mean"] for c in labels]
    std_d = [summary_A[c][str(final_rounds[c])]["success_default_std"] for c in labels]
    vals_o = [summary_A[c][str(final_rounds[c])]["success_ood_mean"] for c in labels]
    std_o = [summary_A[c][str(final_rounds[c])]["success_ood_std"] for c in labels]
    axes[0].bar(x - w / 2, vals_d, w, yerr=std_d, capsize=3, label="default",
                color="#4f81bd")
    axes[0].bar(x + w / 2, vals_o, w, yerr=std_o, capsize=3, label="OOD",
                color="#c0504d")
    for xi, (a, b) in enumerate(zip(vals_d, vals_o)):
        axes[0].annotate(f"{a:.2f}", (xi - w / 2, a), ha="center", va="bottom",
                         fontsize=7, xytext=(0, 2), textcoords="offset points")
        axes[0].annotate(f"{b:.2f}", (xi + w / 2, b), ha="center", va="bottom",
                         fontsize=7, xytext=(0, 2), textcoords="offset points")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(nice, fontsize=8)
    axes[0].set_ylim(0, 1.0)
    axes[0].set_ylabel("held-out success rate")
    axes[0].set_title("SimEX-style revision: overall held-out success (3 seeds)")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    vals_tr = [summary_A[c][str(final_rounds[c])]["target_relation_success_default_mean"]
               for c in labels]
    std_tr = [summary_A[c][str(final_rounds[c])]["target_relation_success_default_std"]
              for c in labels]
    vals_tg = [summary_A[c][str(final_rounds[c])]["target_region_success_default_mean"]
               for c in labels]
    std_tg = [summary_A[c][str(final_rounds[c])]["target_region_success_default_std"]
              for c in labels]
    axes[1].bar(x - w / 2, vals_tr, w, yerr=std_tr, capsize=3,
                label="baseline worst relation", color="#8064a2")
    axes[1].bar(x + w / 2, vals_tg, w, yerr=std_tg, capsize=3,
                label="baseline worst region", color="#f79646")
    for xi, (a, b) in enumerate(zip(vals_tr, vals_tg)):
        axes[1].annotate(f"{a:.2f}", (xi - w / 2, a), ha="center", va="bottom",
                         fontsize=7, xytext=(0, 2), textcoords="offset points")
        axes[1].annotate(f"{b:.2f}", (xi + w / 2, b), ha="center", va="bottom",
                         fontsize=7, xytext=(0, 2), textcoords="offset points")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(nice, fontsize=8)
    axes[1].set_ylim(0, 1.0)
    axes[1].set_ylabel("default success rate")
    axes[1].set_title("Failure-subpopulation success (baseline diagnosis)")
    axes[1].legend(fontsize=7)
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    p = os.path.join(plots_dir, "A_simex_revision.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return "plots/A_simex_revision.png"


def plot_B1(summary_B1, plots_dir):
    conds = [("low_quality_unfiltered", "unfiltered (bug_prob=0.4)", "#c0504d", "s"),
             ("filtered", "filtered (multi-scale)", "#4f81bd", "o"),
             ("filtered_diverse", "filtered + camera/visual diversity", "#9bbb59", "^")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for key, label, color, marker in conds:
        Ns = sorted(int(k) for k in summary_B1[key].keys())
        for ax, field, title in [
            (axes[0], "success_default", "default held-out success"),
            (axes[1], "success_ood", "OOD held-out success"),
        ]:
            means = [summary_B1[key][str(n)][field + "_mean"] for n in Ns]
            stds = [summary_B1[key][str(n)][field + "_std"] for n in Ns]
            ax.errorbar(Ns, means, yerr=stds, marker=marker, capsize=4, color=color,
                        label=label)
            ax.set_xticks(Ns)
            ax.set_ylim(0, 1.0)
            ax.set_xlabel("training worlds N")
            ax.set_ylabel("success rate")
            ax.set_title(f"World quality/diversity: {title}")
            ax.grid(alpha=0.25)
            ax.legend(fontsize=6.5)
    ax = axes[2]
    Ns = sorted(int(k) for k in summary_B1["filtered"].keys())
    x = np.arange(len(Ns))
    w = 0.26
    for j, (key, label, color, _) in enumerate(conds):
        vals = [summary_B1[key][str(n)]["label_error_rate_mean"] for n in Ns]
        stds = [summary_B1[key][str(n)]["label_error_rate_std"] for n in Ns]
        ax.bar(x + (j - 1) * w, vals, w, yerr=stds, capsize=2, label=label, color=color)
    ax.set_xticks(x)
    ax.set_xticklabels([f"N={n}" for n in Ns])
    ax.set_ylabel("training label error rate")
    ax.set_title("Training-label corruption (3 seeds)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=6.5)
    fig.tight_layout()
    p = os.path.join(plots_dir, "B_world_quality_diversity.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return "plots/B_world_quality_diversity.png"


def plot_B2(summary_B2, plots_dir):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))
    mat = summary_B2["single_transfer_matrix_default"]
    arr = np.array([[mat[lib][ev]["mean"] if mat[lib][ev]["mean"] is not None else 0.0
                     for ev in RELATIONS] for lib in RELATIONS], dtype=np.float64)
    im = axes[0].imshow(arr, vmin=0, vmax=1, cmap="viridis")
    axes[0].set_xticks(range(len(RELATIONS)))
    axes[0].set_xticklabels(RELATIONS, rotation=25, ha="right", fontsize=8)
    axes[0].set_yticks(range(len(RELATIONS)))
    axes[0].set_yticklabels(RELATIONS, fontsize=8)
    axes[0].set_xlabel("eval skill")
    axes[0].set_ylabel("single-skill training library")
    axes[0].set_title("Single-skill library transfer (default, mean over seeds)")
    for i in range(len(RELATIONS)):
        for j in range(len(RELATIONS)):
            axes[0].text(j, i, f"{arr[i, j]:.2f}", ha="center", va="center",
                         fontsize=7, color="white" if arr[i, j] < 0.6 else "black")
    fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)

    ax = axes[1]
    x = np.arange(len(RELATIONS))
    w = 0.26
    series = [("single", "single (avg over 5 libraries)", "#9e9e9e"),
              ("five_balanced", "five_balanced", "#4f81bd"),
              ("five_failure_weighted", "five_failure_weighted", "#f79646")]
    for j, (cond, label, color) in enumerate(series):
        vals = [summary_B2[cond]["per_skill_default"][rel]["mean"] for rel in RELATIONS]
        ax.bar(x + (j - 1) * w, vals, w, label=label, color=color)
    ax.set_xticks(x)
    ax.set_xticklabels(RELATIONS, fontsize=8)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("default success rate")
    ax.set_title("Per-skill held-out success (3 seeds)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=6.5)
    fig.tight_layout()
    p = os.path.join(plots_dir, "B_skill_library.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return "plots/B_skill_library.png"


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--hidden", type=int, default=96)
    ap.add_argument("--n_base", type=int, default=100)
    ap.add_argument("--n_rev", type=int, default=60)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--ns", type=int, nargs="+", default=[50, 100, 200])
    ap.add_argument("--per_skill", type=int, default=16)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS_DEFAULT)
    ap.add_argument("--skip_b", action="store_true")
    args = ap.parse_args()

    out_dir = os.path.abspath(args.out_dir)
    plots_dir = os.path.join(out_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)
    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"

    log_path = os.path.join(out_dir, "logs", "run.log")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    log_file = open(log_path, "a", encoding="utf-8")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_file.write(line + "\n")
        log_file.flush()

    log(f"[config] device={device} torch={torch.__version__} numpy={np.__version__} "
        f"threads={torch.get_num_threads()} epochs={args.epochs} hidden={args.hidden} "
        f"seeds={args.seeds} n_base={args.n_base} n_rev={args.n_rev} rounds={args.rounds} "
        f"ns={args.ns} per_skill={args.per_skill}")
    if device.startswith("cuda"):
        log(f"[config] gpu={torch.cuda.get_device_name(0)}")
    t_start = time.time()

    # Fixed held-out evaluation set (5 relations x 20) and separate diagnosis set
    eval_envs, eval_info = build_heldout(n_per_rel=20, seed=900000,
                                         verifier="fixed", bug_prob=0.4)
    diag_envs, diag_info = build_heldout(n_per_rel=20, seed=910000,
                                         verifier="fixed", bug_prob=0.4)
    log(f"[data] held-out envs={len(eval_envs)} candidates={eval_info['candidates_tested']} "
        f"per_relation={ {r: sum(1 for e in eval_envs if e['relation']==r) for r in RELATIONS} }")
    log(f"[data] diagnosis envs={len(diag_envs)} candidates={diag_info['candidates_tested']}")

    # ---------------- A ----------------
    log("[A] start SimEX-style revision experiments")
    runs_A = run_A(args.seeds, args.epochs, args.hidden, device,
                   args.n_base, args.n_rev, args.rounds,
                   eval_envs, diag_envs, log)
    summary_A = aggregate_A(runs_A)
    t_A = time.time()

    summary_B1 = {}
    runs_B1 = []
    summary_B2 = {}
    runs_B2 = []
    if not args.skip_b:
        log("[B1] start world quality/diversity scaling experiments")
        runs_B1 = run_B1(args.seeds, args.epochs, args.hidden, device,
                         eval_envs, args.ns, log)
        summary_B1 = aggregate_B1(runs_B1)
        log("[B2] start skill library experiments")
        runs_B2 = run_B2(args.seeds, args.epochs, args.hidden, device,
                         eval_envs, diag_envs, args.per_skill, log)
        summary_B2 = aggregate_B2(runs_B2)
    t_end = time.time()

    plots = []
    try:
        plots.append(plot_A(summary_A, plots_dir))
        if summary_B1:
            plots.append(plot_B1(summary_B1, plots_dir))
        if summary_B2:
            plots.append(plot_B2(summary_B2, plots_dir))
    except Exception as exc:  # keep metrics even if plotting fails
        log(f"[plot] WARNING plotting failed: {repr(exc)}")

    metrics = {
        "meta": {
            "description": "v3 mini 2.5D mechanism reproduction of SimEX (failure-driven "
                           "scene revision + sandbox verification) and Real2Worlds2Real "
                           "(world quality/diversity scaling + skill library).",
            "device": device,
            "gpu": torch.cuda.get_device_name(0) if device.startswith("cuda") else None,
            "torch": torch.__version__, "numpy": np.__version__,
            "epochs": args.epochs, "hidden": args.hidden,
            "seeds": args.seeds,
            "n_base": args.n_base, "n_rev": args.n_rev, "rounds": args.rounds,
            "ns_b1": args.ns, "per_skill": args.per_skill,
            "eval_envs": len(eval_envs), "eval_envs_per_relation": 20,
            "diag_envs": len(diag_envs), "diag_envs_per_relation": 20,
            "eval_info": eval_info, "diag_info": diag_info,
            "wall_time_s_total": float(t_end - t_start),
            "wall_time_s_A": float(t_A - t_start),
            "wall_time_s_B": float(t_end - t_A),
            "sim_py_sha_note": "sim.py / models.py reused unchanged from repro_mini_v2",
        },
        "A_simex": {
            "summary": summary_A,
            "runs": runs_A,
        },
        "B_world_quality_diversity": {
            "summary": summary_B1,
            "runs": runs_B1,
        },
        "B_skill_library": {
            "summary": summary_B2,
            "runs": runs_B2,
        },
        "plots": plots,
    }
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    log(f"[done] wall_total={t_end - t_start:.1f}s plots={plots}")
    log_file.close()


if __name__ == "__main__":
    main()
