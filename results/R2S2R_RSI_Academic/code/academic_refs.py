# -*- coding: utf-8 -*-
import json

ALL = {r["key"]: r for r in json.load(open(r"C:\Users\tzh03\piper_hier_bridge\lit_refs.json", encoding="utf-8"))}

ORDER = [
    "spar", "nativerua", "atomharness", "ruabench", "rtc", "ttrtc",
    "vlash", "liberoplus", "robotwin2", "fast", "beast", "faster",
    "lapa", "univla", "clap", "lary", "fastwam", "r2w2r",
    "arstag", "agenticr2s", "roboexpand", "narcissus", "prsipaper", "embodirsi",
    "f4r", "roborsibench", "looprua", "repovla", "reflectvla", "roboevo2",
    "search_evo", "dynaharness", "roboace", "lagen", "wm4vla", "itdpo",
    "retainbydoing", "rapo", "rsisurvey", "demo2eval", "uopsd", "srd",
    "rl_base_contrib", "qwen35rel", "gemma4tech", "hcl", "replay_forget",
    "digpro", "sst", "safedec", "shortcut", "vllm", "sglang", "museglimmer", "nemosnano", "basalteng",
]
REFS = [ALL[k] for k in ORDER]
IDX = {k: i + 1 for i, k in enumerate(ORDER)}


def cite(*keys):
    nums = sorted(set(IDX[k] for k in keys))
    return "[" + ",".join(str(n) for n in nums) + "]"


def ref_line(i, r):
    return f"[{i}] {r['authors']} ({r['year']}). {r['title']}. {r['venue']}. {r['url']}"
