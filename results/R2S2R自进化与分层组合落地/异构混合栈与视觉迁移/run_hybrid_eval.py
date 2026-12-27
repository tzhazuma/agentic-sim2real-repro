# -*- coding: utf-8 -*-
"""Run unified hierarchical-stack low-level ablations on the 60-task suite (parallel across tasks)."""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import sys, json, time
import numpy as np
from concurrent.futures import ProcessPoolExecutor

BRIDGE = r"C:\Users\tzh03\piper_hier_bridge"
sys.path.insert(0, BRIDGE)
sys.path.insert(0, r"C:\Users\tzh03\Downloads\复现结果\P2_训练_148VLM蒸馏\scripts")

_SUITE = None
_W = None
_STACK = None
_CKPT = None


def _init_worker(ckpt_path):
    global _STACK, _W, _CKPT
    _CKPT = ckpt_path
    import hybrid_stack as hs
    from nets import load_actor, actor_to_numpy
    _W = actor_to_numpy(load_actor(ckpt_path)[0])
    _STACK = hs.HybridStack()


def _run_one(task_item):
    row, plans_by_planner = task_item
    hs_mod = sys.modules["hybrid_stack"]
    st = _STACK
    intended = hs_mod.resolve_intended_goal(row)
    params = row["params"]
    out = {}

    def get_plan(pname):
        return plans_by_planner[pname]

    # 1) Oracle (shared with lora / qwen3vl on identical DSL rows) low-level ablations
    oracle_dsl = row["teacher_dsl"]
    # B1 open-loop IK given oracle DSL
    st.set_disturbance((0.0, 0.0), False, 0.0)
    est_blk, est_bas = st.ik.obs_top() if False else (None, np.array([0.0708, 0.0104]))
    # reset first so obs_top sees this task's scene
    st.ik.reset_scene(params)
    st.set_disturbance((0.0, 0.0), False, 0.0)
    _, est_bas0 = st.ik.obs_top()
    dec = st.rule_decode(oracle_dsl, est_bas0 if est_bas0 is not None else np.array([0.07, 0.01]))

    # clean condition for main comparisons + disturbance condition (global_bias 2cm + glare + noise) for robustness
    for cond_tag, bias, glare, noise in [
        ("clean", (0.0, 0.0), False, 0.0),
        ("bias2cm_glare", (0.02, -0.015), True, 8.0),
    ]:
        st.set_disturbance(bias, glare, noise)
        # get topcam basket estimate with this condition's perception
        st.ik.reset_scene(params)
        st.set_disturbance(bias, glare, noise)
        _, eb = st.ik.obs_top()
        goal_xy = dec["goal_xy"] if dec["exec_mode"] == "PLACE_AT" else (eb.tolist() if eb is not None else dec["goal_xy"])
        # Note: for PLACE_AT ABS/AREA goal_xy from rule engine is exact; for PLACE_IN use perceived basket est_bas

        # B1: IK open-loop
        r_b1 = st.run_ik_skill(params=params, goal_xy_decoded=goal_xy, exec_mode=dec["exec_mode"], intended_goal=intended, open_loop=True, reset=True)
        # B2: IK closed-loop wrist servo
        r_b2 = st.run_ik_skill(params=params, goal_xy_decoded=goal_xy, exec_mode=dec["exec_mode"], intended_goal=intended, open_loop=False, reset=True)
        # P: policy-only (neural skill) - deterministic given params & condition, reused for H_all first stage
        rp = st.run_policy_skill(params, goal_xy, dec["exec_mode"], intended, _W)
        # H_router: PLACE_IN -> policy then fallback IK if monitor says fail; PLACE_AT -> IK directly
        if dec["exec_mode"] == "PLACE_IN":
            if rp["vis_ok"]:
                h_router = dict(final_phys=rp["phys_after_policy"], vis_ok_final=rp["vis_ok"],
                                sim_time_s=rp["sim_time_policy_s"], fallback=False, phys_after_policy=rp["phys_after_policy"])
            else:
                st.set_disturbance(bias, glare, noise)
                rf = st.run_ik_skill(params=None, goal_xy_decoded=goal_xy, exec_mode="PLACE_IN", intended_goal=intended, reset=False)
                h_router = dict(final_phys=rf["success"], vis_ok_final=rf["vis_ok_final"],
                                sim_time_s=round(rp["sim_time_policy_s"] + rf["sim_time_s"], 3), fallback=True,
                                phys_after_policy=rp["phys_after_policy"])
        else:
            h_router = dict(final_phys=r_b2["success"], vis_ok_final=r_b2["vis_ok_final"], sim_time_s=r_b2["sim_time_s"],
                            fallback=False, routed_to_ik=True, phys_after_policy=None)
        # H_all: policy-first on everything (identical first stage to P_policy_only by determinism)
        if rp["vis_ok"]:
            h_all = dict(final_phys=rp["phys_after_policy"], vis_ok_final=rp["vis_ok"],
                         sim_time_s=rp["sim_time_policy_s"], fallback=False, phys_after_policy=rp["phys_after_policy"])
        else:
            st.set_disturbance(bias, glare, noise)
            rf2 = st.run_ik_skill(params=None, goal_xy_decoded=goal_xy, exec_mode=dec["exec_mode"], intended_goal=intended, reset=False)
            h_all = dict(final_phys=rf2["success"], vis_ok_final=rf2["vis_ok_final"],
                         sim_time_s=round(rp["sim_time_policy_s"] + rf2["sim_time_s"], 3), fallback=True,
                         phys_after_policy=rp["phys_after_policy"])

        t_succ_pol = round(rp["first_phys_step"] * 0.08, 3) if rp["first_phys_step"] else None
        out[f"oracle|{cond_tag}"] = {
            "B1_ik_openloop": {"ok": r_b1["success"], "sim_time_s": r_b1["sim_time_s"]},
            "B2_ik_closedloop": {"ok": r_b2["success"], "sim_time_s": r_b2["sim_time_s"]},
            "P_policy_only": {"ok": rp["phys_after_policy"], "vis_ok": rp["vis_ok"], "sim_time_s": rp["sim_time_policy_s"],
                              "time_to_success_s": t_succ_pol, "infer_ms_mean": rp["infer_ms_mean"], "first_phys_step": rp["first_phys_step"]},
            "H_router_hybrid": h_router,
            "H_all_policy_first_hybrid": h_all,
        }

    # 2) Base Llama plans (non-oracle DSL) on closed-loop IK & hybrid router (clean condition)
    base_dsl = plans_by_planner.get("base_llama")
    if base_dsl is not None:
        st.set_disturbance((0.0, 0.0), False, 0.0)
        st.ik.reset_scene(params)
        _, eb = st.ik.obs_top()
        dec_b = st.rule_decode(base_dsl, eb if eb is not None else np.array([0.07, 0.01]))
        if not dec_b["valid"]:
            out["base_llama|clean"] = {"plan_valid": False, "B2_ik_closedloop": {"ok": False, "sim_time_s": 0.0},
                                       "H_router_hybrid": {"final_phys": False, "sim_time_s": 0.0, "fallback": False},
                                       "err": dec_b.get("error")}
        else:
            rb = st.run_ik_skill(params=params, goal_xy_decoded=dec_b["goal_xy"], exec_mode=dec_b["exec_mode"],
                                 intended_goal=intended, open_loop=False, reset=True)
            # hybrid router with base DSL (for PLACE_IN policy then fallback)
            st.set_disturbance((0.0, 0.0), False, 0.0)
            if dec_b["exec_mode"] == "PLACE_IN":
                rp_b = st.run_policy_skill(params, dec_b["goal_xy"], "PLACE_IN", intended, _W)
                if rp_b["vis_ok"]:
                    hb = {"final_phys": rp_b["phys_after_policy"], "sim_time_s": rp_b["sim_time_policy_s"], "fallback": False}
                else:
                    st.set_disturbance((0.0, 0.0), False, 0.0)
                    rf_b = st.run_ik_skill(params=None, goal_xy_decoded=dec_b["goal_xy"], exec_mode="PLACE_IN", intended_goal=intended, reset=False)
                    hb = {"final_phys": rf_b["success"], "sim_time_s": round(rp_b["sim_time_policy_s"] + rf_b["sim_time_s"], 3), "fallback": True}
            else:
                hb = {"final_phys": rb["success"], "sim_time_s": rb["sim_time_s"], "fallback": False}
            out["base_llama|clean"] = {"plan_valid": True, "plan_semantic_ok_vs_intended": bool(ParseSemEq(base_dsl, row["teacher_dsl"])),
                                       "B2_ik_closedloop": {"ok": rb["success"], "sim_time_s": rb["sim_time_s"]},
                                       "H_router_hybrid": hb}
    return row["id"], row["category"], out


def ParseSemEq(pred, teacher):
    import dsl_parser as P
    a, b = P.parse_dsl(pred), P.parse_dsl(teacher)
    return bool(a["ok"] and b["ok"] and P.seq_semantic_equal(a["steps"], b["steps"]))


def summarize(per_task):
    # aggregate metrics across task records
    summary = {}
    keys = list(per_task[0][2].keys())
    for k in keys:
        sub = {}
        # collect sub-config names
        cfg_names = list(per_task[0][2][k].keys()) if "plan_valid" not in per_task[0][2][k] else [kk for kk in per_task[0][2][k].keys() if isinstance(per_task[0][2][k][kk], dict)]
        for cfg in cfg_names:
            recs = [x[2][k].get(cfg) for x in per_task if x[2].get(k, {}).get(cfg) is not None]
            if not recs:
                continue
            ok_key = "ok" if "ok" in recs[0] else "final_phys"
            oks = [bool(r[ok_key]) for r in recs]
            vis = [bool(r.get("vis_ok", r.get("vis_ok_final", False))) for r in recs]
            d = {"n": len(recs), "n_ok": int(sum(oks)), "success_rate": round(sum(oks) / len(oks), 4),
                 "sim_time_mean_s": round(float(np.mean([r.get("sim_time_s", 0.0) for r in recs])), 3)}
            if cfg == "P_policy_only":
                ts_list = [r["time_to_success_s"] for r in recs if r.get("time_to_success_s") is not None]
                d["time_to_first_success_mean_s"] = round(float(np.mean(ts_list)), 3) if ts_list else None
                tp = sum(1 for r in recs if r["ok"] and r["vis_ok"]); fp = sum(1 for r in recs if not r["ok"] and r["vis_ok"])
                tn = sum(1 for r in recs if not r["ok"] and not r["vis_ok"]); fn = sum(1 for r in recs if r["ok"] and not r["vis_ok"])
                d["monitor_confusion"] = {"TP": tp, "FP": fp, "TN": tn, "FN": fn}
                d["monitor_precision"] = round(tp / max(1, tp + fp), 4)
                d["monitor_recall"] = round(tp / max(1, tp + fn), 4)
            if cfg.startswith("H_"):
                fb = [r for r in recs if r.get("fallback")]
                d["n_fallback"] = len(fb)
                d["n_rescued"] = sum(1 for r in fb if r.get("final_phys"))
                pol_recs = [r for r in recs if r.get("phys_after_policy") is not None]
                if pol_recs:
                    d["policy_stage_success_rate"] = round(sum(1 for r in pol_recs if r["phys_after_policy"]) / len(pol_recs), 4)
            sub[cfg] = d
        # per category breakdown for main configs
        for cfg in list(sub.keys()):
            by_cat = {}
            for cat in sorted({x[1] for x in per_task}):
                sub_recs = [x[2][k][cfg] for x in per_task if x[1] == cat and cfg in x[2].get(k, {})]
                if sub_recs:
                    ok_key = "ok" if "ok" in sub_recs[0] else "final_phys"
                    by_cat[cat] = f"{sum(1 for r in sub_recs if r[ok_key])}/{len(sub_recs)}"
            sub[cfg]["by_category"] = by_cat
        summary[k] = sub
    return summary


if __name__ == "__main__":
    ckpt = sys.argv[1]
    out_json = sys.argv[2]
    limit = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 3

    rows = json.load(open(os.path.join(BRIDGE, "hybrid_testset.json"), encoding="utf-8"))
    if limit:
        rows = rows[:limit]
    lora_d = json.load(open(os.path.join(BRIDGE, "lora_base_outputs.json"), encoding="utf-8"))
    qwen_d = json.load(open(os.path.join(BRIDGE, "qwen3vl_outputs_v2.json"), encoding="utf-8"))
    lora_map = {x["id"]: x for x in lora_d["lora"]["results"]}
    base_map = {x["id"]: x for x in lora_d["base"]["results"]}
    qwen_map = {x["id"]: x for x in qwen_d["results"]}

    # verify oracle==lora==qwen semantic equivalence per task
    n_lora_eq = sum(1 for r in rows if ParseSemEq(lora_map[r["id"]]["raw"], r["teacher_dsl"]))
    n_qwen_eq = sum(1 for r in rows if ParseSemEq(qwen_map[r["id"]]["raw"], r["teacher_dsl"]))
    print(f"DSL semantic eq vs oracle on {len(rows)}: lora={n_lora_eq}, qwen3vl={n_qwen_eq}", flush=True)

    items = [(r, {"oracle": r["teacher_dsl"], "lora": lora_map[r["id"]]["raw"], "qwen3vl": qwen_map[r["id"]]["raw"],
                  "base_llama": base_map[r["id"]]["raw"]}) for r in rows]
    t0 = time.time()
    per_task = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(ckpt,)) as ex:
        futs = [ex.submit(_run_one, it) for it in items]
        for i, f in enumerate(futs):
            per_task.append(f.result())
            if (i + 1) % 10 == 0:
                print(f"done {i+1}/{len(items)} elapsed {time.time()-t0:.0f}s", flush=True)
                sp = sorted(per_task, key=lambda x: x[0])
                json.dump({"partial": True, "summary": summarize(sp), "per_task": sp}, open(out_json + ".partial.json", "w"), ensure_ascii=False)
    per_task.sort(key=lambda x: x[0])
    summ = summarize(per_task)
    out = {"ckpt": ckpt, "n_tasks": len(rows), "dsl_equiv_count": {"lora": n_lora_eq, "qwen3vl": n_qwen_eq},
           "summary": summ, "per_task": per_task}
    json.dump(out, open(out_json, "w"), indent=2, ensure_ascii=False)
    print("SAVED", out_json, flush=True)
    for k, sub in summ.items():
        print("===", k)
        for cfg, d in sub.items():
            extra = {kk: d[kk] for kk in ('n_fallback', 'n_rescued', 'monitor_precision', 'monitor_recall', 'policy_stage_success_rate') if kk in d}
            print(f"  {cfg}: {d['n_ok']}/{d['n']} ({d['success_rate']*100:.1f}%), sim_t={d['sim_time_mean_s']}s, by_cat={d.get('by_category')}, extra={extra}", flush=True)
