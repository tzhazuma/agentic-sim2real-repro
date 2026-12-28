# -*- coding: utf-8 -*-
"""Generate P5 datasets (train 8000 / val 500 / test 200) with compact token labels.

Reuses gen_dataset.py builders (same scenes, teacher DSL, templates) and adds
the compact discrete token sequence for each teacher DSL.
Run:
  "C:/Program Files/Python314/python.exe" gen_p5_data.py --out_dir ../data
"""
import argparse
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dsl_parser as P  # noqa: E402
import gen_dataset as G  # noqa: E402
import p5_tokens as T  # noqa: E402

CAT_ORDER = ["inside_single", "relative_single", "area_single", "two_step", "handoff"]
BUILDER_BY_CAT = {
    "inside_single": G.build_inside,
    "relative_single": G.build_relative,
    "area_single": G.build_area,
    "two_step": G.build_two_step,
    "handoff": G.build_handoff,
}


def finalize(rec):
    dsl = rec["dsl"]
    toks = T.encode_dsl(dsl, with_end=True)
    assert all(t in T.SYM2IDX for t in toks)
    dec = T.decode_symbols(toks)
    assert dec is not None and P.normalize_text(dec) == P.normalize_text(dsl), (dsl, dec)
    m = T.eval_symbols(toks, dsl)
    assert m["semantic_ok"], (dsl, m)
    rec["tokens"] = toks
    rec["n_tokens_content"] = len(toks) - 1      # excluding <E>
    rec["n_tokens_with_end"] = len(toks)         # including <E> (compare with BPE incl. EOS)
    rec["token_ids"] = [T.SYM2IDX[t] for t in toks]
    return rec


def make_split(rng, n, split, prefix, seen):
    cats = [b for b, _ in G.BUILDERS]
    weights = [w for _, w in G.BUILDERS]
    rows = []
    attempts = 0
    while len(rows) < n and attempts < n * 80:
        attempts += 1
        builder = rng.choices(cats, weights=weights)[0]
        res = G.sample_scene_and_ops(rng, builder, split)
        if res is None:
            continue
        objects, ops, cat, instr, arms_line = res
        if instr in seen:
            continue
        seen.add(instr)
        rec = G.make_split.__globals__["make_split"] if False else None
        dsl_lines = []
        for op in ops:
            dsl_lines += G.op_to_dsl_lines(op)
        dsl = "\n".join(dsl_lines)
        parsed = P.parse_dsl(dsl)
        assert parsed["ok"], (dsl, parsed)
        rec = dict(
            id="%s_%04d" % (prefix, len(rows)), split=split, category=cat,
            arms_line=arms_line, objects=objects, instruction=instr,
            user=G.render_user(arms_line, objects, instr), dsl=dsl, ops=ops,
            steps=[list(s) for s in parsed["steps"]],
        )
        rows.append(finalize(rec))
    assert len(rows) == n, "only %d/%d" % (len(rows), n)
    return rows


def make_balanced(rng, counts, split, prefix, seen):
    rows = []
    for cat in CAT_ORDER:
        builder = BUILDER_BY_CAT[cat]
        got = 0
        tries = 0
        while got < counts[cat]:
            tries += 1
            assert tries < counts[cat] * 200
            res = G.sample_scene_and_ops(rng, builder, split)
            if res is None:
                continue
            objects, ops, rcat, instr, arms_line = res
            assert rcat == cat
            if instr in seen:
                continue
            seen.add(instr)
            dsl_lines = []
            for op in ops:
                dsl_lines += G.op_to_dsl_lines(op)
            dsl = "\n".join(dsl_lines)
            parsed = P.parse_dsl(dsl)
            assert parsed["ok"]
            rec = dict(
                id="%s_%04d" % (prefix, len(rows)), split=split, category=cat,
                arms_line=arms_line, objects=objects, instruction=instr,
                user=G.render_user(arms_line, objects, instr), dsl=dsl, ops=ops,
                steps=[list(s) for s in parsed["steps"]],
            )
            rows.append(finalize(rec))
            got += 1
    return rows


def token_stats(rows):
    import numpy as np
    out = {}
    for name, rs in rows.items():
        a = np.array([r["n_tokens_with_end"] for r in rs])
        out[name] = dict(n=len(rs), mean=round(float(a.mean()), 2),
                         median=round(float(np.median(a)), 1),
                         p95=round(float(np.percentile(a, 95)), 1), max=int(a.max()),
                         mean_content=round(float(np.mean([r["n_tokens_content"] for r in rs])), 2))
        for cat in CAT_ORDER:
            sub = [r["n_tokens_with_end"] for r in rs if r["category"] == cat]
            if sub:
                out[name][cat] = dict(n=len(sub), mean=round(float(np.mean(sub)), 2),
                                      median=round(float(np.median(sub)), 1),
                                      p95=round(float(np.percentile(sub, 95)), 1), max=int(max(sub)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=os.path.join(HERE, "..", "data"))
    ap.add_argument("--n_train", type=int, default=8000)
    ap.add_argument("--n_val", type=int, default=500)
    ap.add_argument("--seed", type=int, default=20261228)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()
    rng_tr = random.Random(args.seed)
    rng_va = random.Random(args.seed + 99991)
    rng_te = random.Random(args.seed + 555557)
    train = make_split(rng_tr, args.n_train, "train", "tr5", set())
    seen_instr = set(r["instruction"] for r in train)
    seen_user = set(r["user"] for r in train)
    val = make_split(rng_va, args.n_val, "val", "va5", seen_instr)
    seen_user |= set(r["user"] for r in val)
    counts = {"inside_single": 54, "relative_single": 48, "area_single": 20, "two_step": 48, "handoff": 30}
    assert sum(counts.values()) == 200
    test = make_balanced(rng_te, counts, "val", "te5", seen_instr)
    assert not (set(r["user"] for r in test) & seen_user), "test user prompt overlaps train/val"
    assert len(set(r["instruction"] for r in train)) == len(train)
    print("generated in %.1fs: train %d val %d test %d" % (time.time() - t0, len(train), len(val), len(test)))
    for name, rows in (("train_p5.jsonl", train), ("val_p5.jsonl", val), ("test_p5.jsonl", test)):
        path = os.path.join(args.out_dir, name)
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print("wrote", path, "%.2f MB" % (os.path.getsize(path) / 1e6))
    stats = token_stats(dict(train=train, val=val, test=test))
    print(json.dumps(stats, ensure_ascii=False, indent=1))
    json.dump(dict(vocab=T.SYMBOLS, stats=stats),
              open(os.path.join(args.out_dir, "p5_token_stats.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    # show examples
    for cat in CAT_ORDER:
        r = next(x for x in test if x["category"] == cat)
        print("=" * 70)
        print(r["id"], cat, "| tokens:", r["n_tokens_with_end"])
        print(r["instruction"])
        print(r["dsl"])
        print(" ".join(r["tokens"]))


if __name__ == "__main__":
    main()
