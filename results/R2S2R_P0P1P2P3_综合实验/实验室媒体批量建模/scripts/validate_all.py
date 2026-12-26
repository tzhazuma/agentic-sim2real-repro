# -*- coding: utf-8 -*-
"""Validate all generated scene XMLs, renders, annotations and cluster coverage; write validation_report.json."""
import os, sys, json, re, glob, math
import numpy as np
from PIL import Image
import mujoco

OUT_DIR = r"C:\Users\tzh03\Downloads\复现结果\实验室媒体批量建模"
SCENE_DIR = os.path.join(OUT_DIR, "scenes")
MESH_DIR = os.path.join(OUT_DIR, "meshes")


def main():
    report = {"checks": {}}
    anns = json.load(open(os.path.join(OUT_DIR, "all_annotations.json"), encoding="utf-8"))
    clusters = json.load(open(os.path.join(OUT_DIR, "clusters_summary.json"), encoding="utf-8"))
    manifest = json.load(open(os.path.join(OUT_DIR, "scene_manifest.json"), encoding="utf-8"))

    report["checks"]["annotations_total"] = len(anns)
    report["checks"]["annotations_parse_ok"] = sum(1 for a in anns if a.get("parse_ok"))
    report["checks"]["per_image_json_count"] = len(glob.glob(os.path.join(OUT_DIR, "per_image_json", "*.json")))
    report["checks"]["clusters"] = len(clusters["clusters"])
    report["checks"]["cluster_size_sum"] = sum(c["size"] for c in clusters["clusters"])
    report["checks"]["manifest_scenes"] = len(manifest)

    xml_files = sorted(glob.glob(os.path.join(SCENE_DIR, "*.xml")))
    report["checks"]["xml_files"] = len(xml_files)

    meshes = sorted(os.path.basename(p) for p in glob.glob(os.path.join(MESH_DIR, "*.STL")))
    report["checks"]["mesh_files"] = meshes

    scene_checks = []
    for e in manifest:
        sid = e["scene_id"]
        xp = os.path.join(OUT_DIR, e["xml"])
        r = {"scene_id": sid, "cluster_id": e["cluster_id"], "mapping_mode": e["mapping_mode"], "xml_exists": os.path.exists(xp)}
        try:
            txt = open(xp, encoding="utf-8").read()
            r["xml_bytes"] = len(txt)
            r["meshdir_ok"] = 'meshdir="../meshes"' in txt
            r["mesh_files_referenced"] = sorted(set(re.findall(r'file="([^"]+\.STL)"', txt)))
            r["missing_mesh_files"] = [m for m in r["mesh_files_referenced"] if not os.path.exists(os.path.join(MESH_DIR, m))]
            m = mujoco.MjModel.from_xml_path(xp)
            d = mujoco.MjData(m)
            mujoco.mj_resetData(m, d)
            mujoco.mj_forward(m, d)
            finite = bool(np.all(np.isfinite(d.qpos)) and np.all(np.isfinite(d.xpos)))
            cams = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_CAMERA, i) for i in range(m.ncam)]
            r.update({"load_ok": True, "forward_finite": finite, "nbody": int(m.nbody), "ngeom": int(m.ngeom),
                      "ncam": int(m.ncam), "cameras": cams, "has_topcam": "topcam" in cams, "has_persp": "persp" in cams,
                      "n_objects_in_manifest": len(e.get("objects", []))})
        except Exception as ex:
            r.update({"load_ok": False, "error": repr(ex)})
        cp = os.path.join(OUT_DIR, e["compare_image"])
        r["compare_exists"] = os.path.exists(cp)
        if r["compare_exists"]:
            im = np.asarray(Image.open(cp).convert("RGB"), dtype=np.float32)
            r["compare_size"] = [int(im.shape[1]), int(im.shape[0])]
            r["compare_std"] = round(float(im.std()), 2)
            r["compare_nonblank"] = bool(im.std() > 10.0)
            # panel-wise std (3 panels) to ensure each panel is not blank
            pw = im.shape[1] // 3
            r["panel_std"] = [round(float(im[46:, k * pw:(k + 1) * pw].std()), 2) for k in range(3)]
            r["all_panels_nonblank"] = bool(all(s > 8.0 for s in r["panel_std"]))
        scene_checks.append(r)

    report["scenes"] = scene_checks
    report["summary"] = {
        "all_xml_load_ok": all(s.get("load_ok") for s in scene_checks),
        "all_meshdir_ok": all(s.get("meshdir_ok") for s in scene_checks),
        "all_mesh_files_present": all(not s.get("missing_mesh_files") for s in scene_checks),
        "all_have_topcam_persp": all(s.get("has_topcam") and s.get("has_persp") for s in scene_checks),
        "all_forward_finite": all(s.get("forward_finite") for s in scene_checks),
        "all_compare_nonblank": all(s.get("compare_nonblank") for s in scene_checks),
        "all_panels_nonblank": all(s.get("all_panels_nonblank") for s in scene_checks),
        "n_scenes_ok": sum(1 for s in scene_checks if s.get("load_ok")),
        "n_scenes_total": len(scene_checks),
    }
    json.dump(report, open(os.path.join(OUT_DIR, "validation_report.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print("checks:", json.dumps(report["checks"], ensure_ascii=False))
    print("summary:", json.dumps(report["summary"], ensure_ascii=False))
    bad = [s["scene_id"] for s in scene_checks if not (s.get("load_ok") and s.get("has_topcam") and s.get("has_persp") and s.get("all_panels_nonblank") and not s.get("missing_mesh_files"))]
    print("problem scenes:", bad)
    for s in scene_checks:
        print(f"  {s['scene_id']:22s} load={s.get('load_ok')} cams={s.get('cameras')} objs={s.get('n_objects_in_manifest')} panel_std={s.get('panel_std')}")


if __name__ == "__main__":
    main()
