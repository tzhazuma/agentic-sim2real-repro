# -*- coding: utf-8 -*-
"""Run the full P5 graded physics benchmark (40 paired seeds x 5 levels x 3 methods)."""
import os, sys, json, time
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import p5_scene as S
import p5_bench as B

OUT_JSON = os.path.join(S.OUT_DIR, "physics_occlusion_results.json")
PARTIAL = OUT_JSON + ".partial.json"


def main():
    S.build_derived_xml()
    ts = json.load(open(B.TESTSEEDS_JSON))
    seeds = [t["seed"] for t in ts["trials"]]
    print("n seeds", len(seeds), flush=True)
    sm = B.SceneManager(S.XML_DERIVED)
    skill = B.P5Skill(sm)
    all_cfg = {}
    results = []
    t0 = time.time()
    for level in B.LEVELS:
        for k, seed in enumerate(seeds):
            base = B.raw_candidate(seed)
            cfg = B.build_cfg(level, seed, base)
            all_cfg[f"{level}|{seed}"] = cfg
            for method in B.METHODS:
                r = B.run_trial(sm, skill, cfg, method, capture_frames=False)
                results.append(r)
            if (k + 1) % 10 == 0:
                print(f"{level} {k+1}/{len(seeds)} elapsed={time.time()-t0:.0f}s", flush=True)
        # level summary
        for method in B.METHODS:
            rs = [r for r in results if r["level"] == level and r["method"] == method]
            succ = np.mean([r["success"] for r in rs])
            coll = np.mean([r["coll"]["steps"] > 0 for r in rs])
            print(f"  {level} {method:22s} succ={succ*100:5.1f}% coll={coll*100:5.1f}% "
                  f"avg_coll_steps={np.mean([r['coll']['steps'] for r in rs]):6.1f} "
                  f"avg_sim={np.mean([r['sim_time_s'] for r in rs]):.2f}s", flush=True)
        json.dump({"configs": all_cfg, "results": results, "partial": True}, open(PARTIAL, "w"))
    json.dump({"configs": all_cfg, "results": results, "partial": False}, open(OUT_JSON, "w"))
    print("SAVED", OUT_JSON, "elapsed", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
