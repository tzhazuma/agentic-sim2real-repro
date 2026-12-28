# -*- coding: utf-8 -*-
"""Aggregate P5 paired results: Wilson CIs, per-category, exact McNemar,
retry statistics, E2 H_full reproducibility check, failure list."""
import json
import math
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
E2 = os.path.join(ROOT, "..", "分层组合落地_HierarchicalStack", "data", "raw_results.json")
CONDS = ["clean", "disturbed", "severe"]
CFGS = ["H_prev", "H_fix"]
CATS = ["inside_single", "relative_single", "area_single", "two_step", "handoff"]


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [max(0.0, c - h), min(1.0, c + h)]


def binom_p_two_sided(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # exact two-sided: 2 * sum_{i=0}^{k} C(n,i) (1/2)^n, capped at 1
    tail = sum(math.comb(n, i) for i in range(0, k + 1))
    return min(1.0, 2.0 * tail * (0.5 ** n))


def mcnemar_exact(pairs):
    """pairs: list of (succ_A, succ_B). b = B succ & A fail, c = A succ & B fail."""
    b = sum(1 for a, bb in pairs if (not a) and bb)
    c = sum(1 for a, bb in pairs if a and (not bb))
    return dict(b_fix_only=b, c_prev_only=c, n_discordant=b + c, p_exact=binom_p_two_sided(b, c))


def main():
    recs = json.load(open(os.path.join(ROOT, "data", "p5_results_partial.json"), encoding="utf-8"))
    by = {(r["config"], r["condition"], r["id"]): r for r in recs}
    ids = sorted({r["id"] for r in recs})
    assert len(by) == 300, len(by)
    cats = {r["id"]: r["category"] for r in recs}

    # ---------- E2 H_full reproducibility check on clean / disturbed
    e2 = json.load(open(E2, encoding="utf-8"))
    e2h = {(r["condition"], r["id"]): r for r in e2
           if r.get("config") == "H_full" and r["condition"] in ("clean", "disturbed")}
    mismatch = []
    for cond in ("clean", "disturbed"):
        for tid in ids:
            e = e2h.get((cond, tid))
            p = by[("H_prev", cond, tid)]
            if e is None:
                continue
            eg = [(g.get("err_cm"), g.get("achieved"), g.get("final_xy_cm")) for g in e.get("goals", [])]
            pg = [(g.get("err_cm"), g.get("achieved"), g.get("final_xy_cm")) for g in p.get("goals", [])]
            if (bool(e["success"]) != bool(p["success"]) or e.get("retries", 0) != p.get("retries", 0)
                    or eg != pg):
                mismatch.append(dict(condition=cond, id=tid, e2_success=e["success"],
                                     p_success=p["success"], e2_retries=e.get("retries"),
                                     p_retries=p.get("retries"), e2_goals=eg, p_goals=pg))
    print("E2 H_full reproducibility: %d compared, %d mismatches" % (len(e2h), len(mismatch)))
    for m in mismatch[:15]:
        print("  MISMATCH", m["condition"], m["id"], "e2", m["e2_success"], m["e2_goals"],
              "p", m["p_success"], m["p_goals"])

    # ---------- summary per config x condition
    summary = {}
    for cond in CONDS:
        summary[cond] = {}
        for cfg in CFGS:
            rs = [by[(cfg, cond, tid)] for tid in ids]
            n = len(rs)
            k = sum(1 for r in rs if r["success"])
            ci = wilson(k, n)
            cat_stats = {}
            for c in CATS:
                cr = [r for r in rs if cats[r["id"]] == c]
                ck = sum(1 for r in cr if r["success"])
                cat_stats[c] = dict(k=ck, n=len(cr), rate=ck / len(cr),
                                    ci=wilson(ck, len(cr)))
            trig = [r for r in rs if r.get("retries", 0) > 0]
            trig_succ = [r for r in trig if r["success"]]
            bfit_eps = [r for r in rs if r.get("n_basket_fits", 0) > 0]
            handoff_eps = [r for r in rs if r.get("handoff_retries", 0) > 0]
            place_eps = [r for r in rs if r.get("place_retries", 0) > 0]
            pick_eps = [r for r in rs if r.get("pick_retries", 0) > 0]
            summary[cond][cfg] = dict(
                n=n, k=k, rate=k / n, wilson95_ci=ci,
                per_category=cat_stats,
                retries_total=sum(r.get("retries", 0) for r in rs),
                mean_retries=sum(r.get("retries", 0) for r in rs) / n,
                retry_episodes=len(trig),
                retry_episode_frac=len(trig) / n,
                retry_rescued=len(trig_succ),
                retry_rescue_rate=(len(trig_succ) / len(trig)) if trig else None,
                handoff_retry_episodes=len(handoff_eps),
                handoff_retry_rescued=sum(1 for r in handoff_eps if r["success"]),
                place_retry_episodes=len(place_eps),
                place_retry_rescued=sum(1 for r in place_eps if r["success"]),
                pick_retry_episodes=len(pick_eps),
                pick_retry_rescued=sum(1 for r in pick_eps if r["success"]),
                basket_fit_episodes=len(bfit_eps),
                basket_fits_total=sum(r.get("n_basket_fits", 0) for r in rs),
                mean_sim_time_s=sum(r.get("sim_time_s", 0) for r in rs) / n,
                mean_n_obs=sum(r.get("n_obs", 0) for r in rs) / n,
                mean_wall_time_s=sum(r.get("wall_time_s", 0) for r in rs) / n,
            )

    # ---------- McNemar exact paired test (H_fix vs H_prev) per condition
    mcnemar = {}
    for cond in CONDS:
        pairs = [(by[("H_prev", cond, tid)]["success"], by[("H_fix", cond, tid)]["success"])
                 for tid in ids]
        mcnemar[cond] = mcnemar_exact(pairs)

    # ---------- basin precision (basket estimate error) & failures
    basin = {}
    for cond in CONDS:
        for cfg in CFGS:
            vals = [r["perception_init"]["basket_err_mm"] for r in recs
                    if r["config"] == cfg and r["condition"] == cond
                    and r.get("perception_init", {}).get("basket_err_mm") is not None]
            fits = []
            for r in recs:
                if r["config"] == cfg and r["condition"] == cond:
                    for u in r.get("units", []):
                        if u.get("basket_fit") and u["basket_fit"].get("fit_ok") and \
                                u["basket_fit"].get("used_cm"):
                            est_b = r["perception_init"]["est_basket_cm"]
                            basin.setdefault("fits", []).append(1)
            basin[(cond, cfg)] = dict(
                mean_init_basket_err_mm=(sum(vals) / len(vals)) if vals else None,
                n_basket_fit_unused_placeholder=0)

    failures = []
    for cond in CONDS:
        for cfg in CFGS:
            for tid in ids:
                r = by[(cfg, cond, tid)]
                if r["success"]:
                    continue
                gerrs = [g.get("err_cm") for g in r.get("goals", [])]
                unit_stages = [(u.get("ok"), u.get("stage")) for u in r.get("units", [])]
                bad_goal = [g for g in r.get("goals", []) if not g.get("achieved")]
                failures.append(dict(
                    condition=cond, config=cfg, id=tid, category=r["category"],
                    stage=r.get("stage"), unit_stages=unit_stages,
                    goal_errors_cm=gerrs,
                    failed_goals=[dict(kind=g.get("kind"), obj=g.get("obj"),
                                       target_xy_cm=g.get("target_xy_cm"),
                                       final_xy_cm=g.get("final_xy_cm"), err_cm=g.get("err_cm"))
                                  for g in bad_goal],
                    retries=r.get("retries", 0),
                    handoff_retries=r.get("handoff_retries", 0),
                    place_retries=r.get("place_retries", 0),
                    init_bias_cm=r["perception_init"].get("biases_cm"),
                    init_err_mm=r["perception_init"].get("err_mm"),
                    basket_err_mm=r["perception_init"].get("basket_err_mm"),
                ))

    # ---------- targeted check ht_32 / ht_43
    special = {}
    for tid in ("ht_32", "ht_43"):
        special[tid] = {}
        for cond in CONDS:
            special[tid][cond] = {}
            for cfg in CFGS:
                r = by[(cfg, cond, tid)]
                special[tid][cond][cfg] = dict(success=r["success"], stage=r["stage"],
                                               retries=r.get("retries"),
                                               goal_errors_cm=[g.get("err_cm") for g in r["goals"]])

    out = dict(
        severe_params=dict(bias_cm=[2.5, 3.5], top_noise=10.0, top_patches=4,
                           top_size=[64.0, 100.0], top_offset_px=14.0,
                           wrist_noise=9.0, wrist_patches=2, wrist_size=[56.0, 88.0]),
        configs=dict(
            H_prev="E2 closed-loop stack (all fix switches False)",
            H_fix="all fix switches True: wrist basket fit + self-ref refresh + robust multi-frame wrist obs + handoff retry + place relocate retry",
        ),
        n_records=len(recs),
        e2_reproducibility=dict(compared=len(e2h), mismatches=len(mismatch), details=mismatch),
        summary=summary,
        mcnemar_exact=mcnemar,
        failures=failures,
        special_tasks=special,
        raw_records=recs,
    )
    outp = os.path.join(ROOT, "data", "stack_fix_results.json")
    with open(outp, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("saved", outp)

    for cond in CONDS:
        for cfg in CFGS:
            s = summary[cond][cfg]
            print("%-9s %-6s %2d/%d = %.1f%% CI=[%.1f, %.1f] retry_eps=%d rescued=%d bfit_eps=%d mean_sim=%.1f" % (
                cond, cfg, s["k"], s["n"], 100 * s["rate"], 100 * s["wilson95_ci"][0],
                100 * s["wilson95_ci"][1], s["retry_episodes"], s["retry_rescued"],
                s["basket_fit_episodes"], s["mean_sim_time_s"]))
        print("  McNemar", cond, mcnemar[cond])
    print("Failures:", len(failures))
    for f in failures:
        print(" ", f["condition"], f["config"], f["id"], f["category"], f["stage"],
              "errs=", f["goal_errors_cm"], "ret=", f["retries"], "ho=", f["handoff_retries"])


if __name__ == "__main__":
    main()
