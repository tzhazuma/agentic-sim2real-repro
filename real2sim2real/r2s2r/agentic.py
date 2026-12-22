"""Agentic front-end (group-meeting direction): video frames -> text description -> SceneSpec.

Two paths:
  * rule-based captioner (no LLM required, runs offline, used by the pipeline smoke)
  * LLM hook: pass any callable `llm(prompt: str) -> str` returning the scene JSON
    (works with a local 4B VLM, a cloud model, or an OpenAI-compatible endpoint).
"""
from __future__ import annotations

import json
import os

import numpy as np
from PIL import Image

from .perception import detect_color_blobs
from .scene_spec import CameraSpec, OBJECT_TEMPLATE, ObjSpec, SceneSpec, TaskSpec

_KIND_CN = {"cube": "立方体", "cylinder": "圆柱", "plate": "圆盘"}
_COLOR_CN = {"red": "红色", "blue": "蓝色", "green": "绿色", "yellow": "黄色", "cyan": "青色"}


def _rel_name(dx: float, dy: float) -> str:
    horiz = "右" if dx > 0.02 else ("左" if dx < -0.02 else "")
    vert = "前" if dy < -0.02 else ("后" if dy > 0.02 else "")
    return (vert + horiz) or "正对"


def detect_keyframes(frames_dir: str, max_frames: int = 4) -> list[str]:
    files = sorted(f for f in os.listdir(frames_dir) if f.lower().endswith((".png", ".jpg")))
    if len(files) <= max_frames:
        return [os.path.join(frames_dir, f) for f in files]
    idx = np.linspace(0, len(files) - 1, max_frames).round().astype(int)
    return [os.path.join(frames_dir, files[i]) for i in idx]


def describe_scene(spec: SceneSpec) -> dict:
    """Rule-based scene caption from a SceneSpec (the 'agentic read -> text' step)."""
    lines = ["俯视桌面场景，共 %d 个物体。" % len(spec.objects)]
    for o in spec.objects:
        kind = _KIND_CN.get(o.kind, o.kind)
        color = _COLOR_CN.get(o.color, o.color)
        size = f"{o.half * 200:.0f}cm" if o.kind == "cube" else f"半径{o.half * 100:.1f}cm"
        lines.append(f"- {color}{kind}（{size}）位于桌面 ({o.xy[0]:+.2f}, {o.xy[1]:+.2f}) m。")
    rels = []
    objs = spec.objects
    for i in range(len(objs)):
        for j in range(i + 1, len(objs)):
            a, b = objs[i], objs[j]
            dx, dy = a.xy[0] - b.xy[0], a.xy[1] - b.xy[1]
            rels.append({"a": a.name, "b": b.name, "rel": _rel_name(dx, dy)})
    if rels:
        rel_txt = "；".join(f"{r['a']} 在 {r['b']} 的{_rel_name(*_dxdy(spec, r))}" for r in rels[:4])
        lines.append("空间关系：" + rel_txt + "。")
    lines.append("任务候选：把红色方块放到绿色圆盘上。")
    return {
        "text": "\n".join(lines),
        "objects": [{"name": o.name, "color": o.color, "kind": o.kind, "xy": o.xy, "half": o.half} for o in spec.objects],
        "relations": rels,
        "task": {"kind": spec.task.kind, "target": spec.task.target, "goal_region": spec.task.goal_region},
    }


def _dxdy(spec: SceneSpec, r: dict):
    a, b = spec.obj(r["a"]), spec.obj(r["b"])
    return a.xy[0] - b.xy[0], a.xy[1] - b.xy[1]


def scene_json_prompt(obs: dict, spec: SceneSpec) -> str:
    """Prompt template for an LLM to (re)write the scene as structured JSON."""
    return (
        "你是具身场景解析器。根据下面的观测与初始估计，输出 JSON："
        '{"objects":[{"name","kind","half","color","xy":[x,y],"z_rest","movable"}],'
        '"task":{"kind":"pick_place","target":"red_cube","goal_region":"green_plate"}}。\n'
        f"观测：{json.dumps(obs, ensure_ascii=False)}\n"
        f"初始估计：{json.dumps(describe_scene(spec), ensure_ascii=False)}"
    )


def spec_from_llm_json(payload: str, camera: CameraSpec) -> SceneSpec:
    """Parse/validate scene JSON emitted by an LLM into a SceneSpec."""
    txt = payload.strip()
    if txt.startswith("```"):
        txt = txt.strip("`").split("\n", 1)[-1]
        if txt.endswith("```"):
            txt = txt[:-3]
    data = json.loads(txt)
    objs = []
    for o in data["objects"]:
        objs.append(
            ObjSpec(
                name=o["name"], kind=o.get("kind", "cube"), half=float(o.get("half", 0.02)),
                color=o.get("color", "red"), xy=[float(o["xy"][0]), float(o["xy"][1])],
                z_rest=float(o.get("z_rest", 0.02)), movable=bool(o.get("movable", True)),
                h=float(o.get("h", 0.0)),
            )
        )
    task = TaskSpec(**data.get("task", {}))
    return SceneSpec(objs, camera, task)


def agentic_scene_from_frames(frames_dir: str, cam_nominal: CameraSpec, llm=None, frame_name: str = "frame_000.png"):
    """Full agentic front-end: keyframes -> observation -> text/scene (rule or LLM)."""
    from .ingest import ingest_reference

    keyframes = detect_keyframes(frames_dir)
    spec0, obs = ingest_reference(frames_dir, cam_nominal, frame_name=frame_name)
    desc = describe_scene(spec0)
    spec = spec0
    used_llm = False
    if llm is not None:
        try:
            out = llm(scene_json_prompt(obs, spec0))
            spec = spec_from_llm_json(out, cam_nominal)
            desc["llm_text"] = out
            used_llm = True
        except Exception as e:  # noqa: BLE001
            desc["llm_error"] = repr(e)
    desc.update({"keyframes": [os.path.basename(k) for k in keyframes], "used_llm": used_llm})
    return spec, obs, desc


def save_description(desc: dict, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "scene_description.txt"), "w", encoding="utf-8") as f:
        f.write(desc["text"] + "\n")
    with open(os.path.join(out_dir, "scene_description.json"), "w", encoding="utf-8") as f:
        json.dump(desc, f, ensure_ascii=False, indent=2)
