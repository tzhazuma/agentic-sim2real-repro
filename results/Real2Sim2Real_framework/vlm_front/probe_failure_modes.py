"""Probe VLM failure modes on two out-of-distribution synthetic scenes.

A) swapped layout: the objects are moved to each other's old positions (does the
   pure-VLM xy track the image or emit a language-prior lattice?)
B) missing target: red_cube removed (does the VLM hallucinate / how does each mode
   handle a task target that is absent?)

Usage (from real2sim2real/):
  PYTHONPATH=<abs path to real2sim2real parent> python <this file> <out.json>
  or simply: PYTHONIOENCODING=utf-8 python -c "import sys; sys.path.insert(0,'<...>'); exec(open('probe_failure_modes.py').read())"
"""
from __future__ import annotations

import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
R2S = "C:/Users/tzh03/Downloads/repro/agentic-sim2real-repro/real2sim2real"
if R2S not in sys.path:
    sys.path.insert(0, R2S)

from r2s2r.real_frames import make_nominal_calibration, make_true_world, render_real_frames, save_calibration  # noqa: E402
from r2s2r.scene_spec import ObjSpec  # noqa: E402
from r2s2r.vlm_front import VLMClient, run_modes  # noqa: E402

ENDPOINT = os.environ.get("VLM_ENDPOINT", "http://10.19.138.148:8000/v1")
MODEL = os.environ.get("VLM_MODEL", "qwen3-vl-4b-instruct")


def _world_a():
    w = make_true_world(seed=0)
    moved = {
        "red_cube": [-0.090, 0.085], "blue_cube": [0.070, 0.050],
        "yellow_cyl": [0.115, -0.065], "green_plate": [-0.035, -0.095],
    }
    w.objects = [ObjSpec(o.name, o.kind, o.half, o.color, moved[o.name], o.z_rest, o.movable, h=o.h) for o in w.objects]
    return w


def _world_b():
    # SimEnv's weld constraint requires red_cube to exist, so move it far out of view instead of deleting
    w = make_true_world(seed=0)
    for o in w.objects:
        if o.name == "red_cube":
            o.xy = [2.0, 2.0]
    return w


def _run(name, world, client, out_root):
    d = os.path.join(out_root, name)
    cam = make_nominal_calibration(world.camera)
    os.makedirs(os.path.join(d, "real_obs"), exist_ok=True)
    world.save(os.path.join(d, "true_world.json"))
    save_calibration(cam, os.path.join(d, "calibration_nominal.json"))
    render_real_frames(world, os.path.join(d, "real_obs"), n_frames=3, seed=1)
    import numpy as np
    from PIL import Image
    from r2s2r import agentic
    imgs = agentic.detect_keyframes(os.path.join(d, "real_obs"), max_frames=2)
    res = run_modes(os.path.join(d, "real_obs"), cam, client.complete, modes=("pure", "hybrid"),
                    truth=world, max_repairs=3, images=imgs)
    return res


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "probe_failure_modes.json")
    client = VLMClient(endpoint=ENDPOINT, model=MODEL, timeout=120.0, retries=1)
    tmp = tempfile.mkdtemp(prefix="vlm_front_probe_")
    out = {"endpoint": ENDPOINT, "model": MODEL, "probes": {}}
    for name, world in (("A_swapped_layout", _world_a()), ("B_missing_target", _world_b())):
        print("probe", name)
        res = _run(name, world, client, tmp)
        out["probes"][name] = res
        for m in ("pure", "hybrid"):
            r = res[m]
            print(f"  [{m}] valid={r['schema_valid']} repairs={r['repair_attempts']} fallback={r['fallback']} "
                  f"objs={r['object_count']} delta_mm={r['position_delta_mm_mean']} "
                  f"truth_mm={(r.get('vs_truth') or {}).get('layout_error_mm_mean')} task={r['task']}")
            print("   raw:", (r["raw_responses"][0] if r["raw_responses"] else "")[:500])
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
