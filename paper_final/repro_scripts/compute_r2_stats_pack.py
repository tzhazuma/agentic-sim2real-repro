import json, math, sys
from pathlib import Path

sys.path.insert(0, r"C:\Users\tzh03\piper_hier_bridge")

PKG = Path(r"C:\Users\tzh03\Downloads\R2S2R_Paper_Package")
EV = PKG / "evidence"
BR = Path(r"C:\Users\tzh03\piper_hier_bridge")

# Load apply_variant / score_dsl without running script main block
src = (BR / "paper_reviews" / "run_offline_rule_ablation.py").read_text(encoding="utf-8")
head = src[:src.index("out = {\"models\"")]
ns = {}
exec(head, ns)
apply_variant = ns["apply_variant"]
score_dsl = ns["score_dsl"]
MODELS = ns["MODELS"]
Rdir = ns["R"]

# 1. Trigger / edit / fix / break audit on Exam A
trig_audit = {}
for mname, f0, f1 in MODELS:
    j = json.loads((Rdir / f0).read_text(encoding="utf-8"))
    items = (j.get("results") or j.get("eval"))["ExamA_CompNew"]["preds"]
    n = len(items)
    off_ok = [score_dsl(it.get("pred") or "", it.get("gt") or "") for it in items]
    res_m = {"n": n}
    for vname, kw in (("hold", dict(holder=True, spatial=False, clamp=False)),
                      ("hold_clamp", dict(holder=True, spatial=False, clamp=True)),
                      ("clamp_only", dict(holder=False, spatial=False, clamp=True)),
                      ("spat_only", dict(holder=False, spatial=True, clamp=False))):
        edited = fixed = broke = 0
        for it, ok0 in zip(items, off_ok):
            v = apply_variant(it.get("pred") or "", it.get("user") or "", **kw)
            edited_flag = v.strip() != (it.get("pred") or "").strip()
            ok1 = score_dsl(v, it.get("gt") or "")
            if edited_flag:
                edited += 1
            if not ok0 and ok1:
                fixed += 1
            if ok0 and not ok1:
                broke += 1
        acc = sum(score_dsl(apply_variant(it.get("pred") or "", it.get("user") or "", **kw), it.get("gt") or "") for it in items) / n
        res_m[vname] = {"acc": round(acc * 100, 2), "edited_n": edited, "fixed_n": fixed, "broke_n": broke}
    trig_audit[mname] = res_m
    print(mname, json.dumps(res_m))

def mcn_exact(b, c):
    nn = b + c
    if nn == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(nn, i) for i in range(k + 1)) / (2 ** nn))

def rd_ci(b, c, n):
    # matched-pair mean difference d in {-1,0,1}: mean = (b-c)/n, var = ((b+c)/n - mean^2)/n
    m = (b - c) / n
    var = max(0.0, ((b + c) / n) - m * m) / n
    se = math.sqrt(var)
    return (m * 100, (m - 1.96 * se) * 100, (m + 1.96 * se) * 100)

def holm(pvals):
    # pvals: list of (label, p); returns label -> holm-adjusted p
    idx = sorted(range(len(pvals)), key=lambda i: pvals[i][1])
    m = len(pvals)
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(idx):
        val = min(1.0, (m - rank) * pvals[i][1])
        running = max(running, val)
        adj[i] = running
    return {pvals[i][0]: adj[i] for i in range(m)}

# 2. Main latency all foresight-vs-stale comparisons
lat_file = EV / "latency_pi0_128_results.json"
if lat_file.exists():
    lat = json.loads(lat_file.read_text(encoding="utf-8"))
else:
    ep = json.loads((EV / "evidence_pack_base.json").read_text(encoding="utf-8"))
    lat = ep["latency_pi0_128"]
print("latency json keys:", list(lat.keys())[:20])
lat_mcn = lat.get("mcnemar") or lat.get("mcnemar_tests") or []
if not lat_mcn:
    print("latency structure sample:", json.dumps(lat, ensure_ascii=False)[:1200])
print("distinct latency profiles:", sorted({m.get("profile") for m in lat_mcn}))
rows_lat = []
plist = []
prof_map = {"L0.24": "L0.24", "L0.48": "L0.48", "L0.80": "L0.80", "L1.20": "L1.20"}
for m in lat_mcn:
    pr = m.get("profile")
    if pr and pr not in prof_map.values():
        prof_map["Bursty"] = pr
for ln in ("L0.24", "L0.48", "L0.80", "L1.20", "Bursty"):
    found = None
    pname = prof_map.get(ln, ln)
    for m in lat_mcn:
        if m.get("profile") == pname and {m.get("arm_a"), m.get("arm_b")} == {"C_foresight_chunk", "C_stale_chunk"}:
            found = m
            break
    if found:
        if found["arm_a"] == "C_foresight_chunk":
            b, c = found.get("b_win", found.get("b")), found.get("c_lose", found.get("c"))
        else:
            b, c = found.get("c_lose", found.get("c")), found.get("b_win", found.get("b"))
        p = mcn_exact(b, c)
        rd, lo, hi = rd_ci(b, c, 128)
        rows_lat.append({"lat": ln, "b": b, "c": c, "p": p, "rd": round(rd, 2), "lo": round(lo, 2), "hi": round(hi, 2)})
        plist.append((ln, p))
    else:
        print("lat pair not found in mcnemar for", ln, "sample m:", lat_mcn[0] if lat_mcn else None)
h = holm(plist)
for r in rows_lat:
    r["p_holm"] = h[r["lat"]]
print("main latency foresight vs stale all:", json.dumps(rows_lat, indent=2))

# 3. StressBench Holm + RD + Oracle-vs-Stale from mcnemar (check _raw_ presence)
st = json.loads((EV / "stress_pareto_results.json").read_text(encoding="utf-8"))
print("stress summary cell keys:", list(st["summary"]["Fric1.0"]["L0.24"].keys()))
mc = {(m["fric"], m["lat"], m["a"], m["b"]): m for m in st["mcnemar"]}

def pair_get(fric, lat, a, b):
    if (fric, lat, a, b) in mc:
        m = mc[(fric, lat, a, b)]
        return m["b_win"], m["c_lose"], m["sr_a"], m["sr_b"]
    m = mc[(fric, lat, b, a)]
    return m["c_lose"], m["b_win"], m["sr_b"], m["sr_a"]

p1_list, p2_list = [], []
st_out = {}
for fk in ("Fric1.0", "Fric0.55"):
    for ln in ("L0.24", "L0.48", "L0.80"):
        key = f"{fk}_{ln}"
        b1, c1, sr_t, sr_s = pair_get(fk, ln, "C_foresight_twin", "C_stale_chunk")
        b2, c2, sr_o, _ = pair_get(fk, ln, "C_foresight_oracle", "C_foresight_twin")
        p1 = mcn_exact(b1, c1)
        p2 = mcn_exact(b2, c2)
        p1_list.append((key, p1))
        p2_list.append((key, p2))
        rd1, lo1, hi1 = rd_ci(b1, c1, 64)
        rd2, lo2, hi2 = rd_ci(b2, c2, 64)
        st_out[key] = {
            "b1": b1, "c1": c1, "p1": p1, "p1_holm": None, "rd1": round(rd1, 2), "ci1": [round(lo1, 1), round(hi1, 1)],
            "b2": b2, "c2": c2, "p2": p2, "p2_holm": None, "rd2": round(rd2, 2), "ci2": [round(lo2, 1), round(hi2, 1)],
        }
h1 = holm(p1_list)
h2 = holm(p2_list)
for k, v in st_out.items():
    v["p1_holm"] = h1[k]
    v["p2_holm"] = h2[k]

# Oracle vs Stale from raw vectors if present
os_pairs = {}
for fk in ("Fric1.0", "Fric0.55"):
    for ln in ("L0.24", "L0.48", "L0.80"):
        cell = st["summary"][fk][ln]
        ro = cell.get("_raw_C_foresight_oracle")
        rs = cell.get("_raw_C_stale_chunk")
        if ro and rs:
            b = sum(1 for a, b_ in zip(ro, rs) if a[0] == 1 and b_[0] == 0)
            c = sum(1 for a, b_ in zip(ro, rs) if a[0] == 0 and b_[0] == 1)
            os_pairs[f"{fk}_{ln}"] = {"b": b, "c": c, "p": mcn_exact(b, c), "sr_o": sum(a[0] for a in ro)/len(ro)*100, "sr_s": sum(a[0] for a in rs)/len(rs)*100}

out = {"rule_trigger_audit": trig_audit, "main_latency_fs": rows_lat, "stress_stats": st_out, "oracle_vs_stale": os_pairs}
(EV / "r2_stats_pack.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print("saved r2_stats_pack.json; oracle_vs_stale:", os_pairs)
print("stress holm p1/p2:", [(k, round(v["p1_holm"], 4), round(v["p2_holm"], 4)) for k, v in st_out.items()])
