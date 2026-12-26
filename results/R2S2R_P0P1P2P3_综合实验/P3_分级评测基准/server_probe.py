# -*- coding: utf-8 -*-
"""外部公开 Benchmark / 跨引擎环境可行性轻量探测（Part 4）。

用 Python 3.15 (含 paramiko) SSH 到 10.19.138.148 / .149，只做：
  * 顶层目录列表（/home/tangzh、/data/tangzh、/opt，均为单层 ls）
  * 顶层已有 venv/conda 环境的 python 里 importlib.util.find_spec 检查候选包
禁止：/mnt 或根目录的大规模 find、下载/安装任何包、启动仿真。

输出: external_benchmark_probe.json
"""
from __future__ import annotations

import json
import os
import shlex
import time

import paramiko

HOSTS = ["10.19.138.148", "10.19.138.149"]
USER = "tangzh"
PASSWORD = __import__("os").environ.get("R2S2R_SSH_PASS", "")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "external_benchmark_probe.json")

CANDIDATE_PKGS = [
    "robosuite", "sapien", "mani_skill", "libero", "robodreamer", "RoboTwin", "robotwin",
    "isaacgym", "isaaclab", "omni", "omniverse", "mujoco", "gymnasium", "gym",
    "robocasa", "metaworld", "rlbench", "pybullet", "dm_control", "habitat",
    "calvin_env", "tacsl", "serl_launcher", "franka_sim", "robosuite_models",
]

# 只列出这些顶层目录（单层 ls，不做递归 find）
TOP_DIRS = ["/home/tangzh", "/data/tangzh", "/opt"]


def _run(ssh, cmd, timeout=25):
    try:
        stdin, stdout, stderr = ssh.exec_command(f"timeout {timeout} bash -lc {shlex.quote(cmd)}", get_pty=False)
        out = stdout.read().decode("utf-8", "replace")
        err = stderr.read().decode("utf-8", "replace")
        rc = stdout.channel.recv_exit_status()
        return {"cmd": cmd, "rc": rc, "stdout": out.strip(), "stderr": err.strip()[:800]}
    except Exception as e:  # noqa: BLE001
        return {"cmd": cmd, "rc": -1, "stdout": "", "stderr": f"{type(e).__name__}: {e}"}


def probe_host(host):
    res = {"host": host, "connected": False, "commands": [], "dirs": {}, "pythons": {}, "findings": {}}
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    try:
        ssh.connect(host, username=USER, password=PASSWORD, timeout=12, banner_timeout=10, auth_timeout=10)
    except Exception as e:  # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {e}"
        return res
    res["connected"] = True
    try:
        r = _run(ssh, "hostname; uname -sr; nproc; free -g | head -2")
        res["commands"].append(r)
        r = _run(ssh, "nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader 2>/dev/null | head -8")
        res["gpus"] = r["stdout"].splitlines()
        res["commands"].append(r)
        r = _run(ssh, "df -h / /home /data 2>/dev/null | head -8")
        res["disk"] = r["stdout"].splitlines()
        res["commands"].append(r)

        # 1) 顶层目录列表（单层 ls）
        for d in TOP_DIRS:
            r = _run(ssh, f"if [ -d {d} ]; then echo __EXISTS__; ls -1 {d} 2>/dev/null | head -80; else echo __MISSING__; fi", timeout=15)
            lines = r["stdout"].splitlines()
            exists = "__EXISTS__" in lines
            entries = [x for x in lines if x not in ("__EXISTS__", "__MISSING__")]
            res["dirs"][d] = {"exists": exists, "entries": entries}
            res["commands"].append({"cmd": f"ls -1 {d} (top-level only)", "rc": r["rc"], "stderr": r["stderr"]})

        # 2) 顶层环境里可用的 python 解释器（只 glob 一层）
        r = _run(ssh, "ls -d /home/tangzh/*/bin/python /home/tangzh/*/bin/python3 /home/tangzh/*/bin/python3.* "
                      "/home/tangzh/*/envs/*/bin/python /home/tangzh/miniconda*/bin/python /home/tangzh/anaconda*/bin/python "
                      "/data/tangzh/*/bin/python /data/tangzh/*/bin/python3 /data/tangzh/*/bin/python3.* "
                      "/data/tangzh/*/envs/*/bin/python /opt/conda/bin/python /usr/bin/python3 2>/dev/null | sort -u | head -40", timeout=15)
        pys = [p for p in r["stdout"].splitlines() if p.strip()]
        res["commands"].append({"cmd": "ls -d top-level venv pythons (glob depth<=2)", "rc": r["rc"], "stderr": r["stderr"]})
        res["python_candidates"] = pys

        # 3) 候选包检测（每个解释器执行一次轻量 find_spec，不 import 重包）
        probe_code = (
            "import importlib.util as u, sys, json\n"
            "pkgs = " + json.dumps(CANDIDATE_PKGS) + "\n"
            "found = {p: bool(u.find_spec(p)) for p in pkgs}\n"
            "print(json.dumps({'exe': sys.executable, 'ver': sys.version.split()[0], 'found': {k: v for k, v in found.items() if v}}))\n"
        )
        for py in pys:
            r = _run(ssh, f"{py} -c {shlex.quote(probe_code)}", timeout=25)
            rec = {"rc": r["rc"], "stdout": r["stdout"], "stderr": r["stderr"][:300]}
            for line in r["stdout"].splitlines():
                try:
                    j = json.loads(line)
                    if isinstance(j, dict) and "found" in j:
                        rec["found"] = j["found"]; rec["version"] = j["ver"]; rec["exe"] = j["exe"]
                except Exception:  # noqa: BLE001
                    pass
            res["pythons"][py] = rec
        # 默认 python3
        r = _run(ssh, f"python3 -c {shlex.quote(probe_code)}", timeout=20)
        for line in r["stdout"].splitlines():
            try:
                j = json.loads(line)
                if "found" in j:
                    res["pythons"]["python3(default)"] = {"rc": r["rc"], "found": j["found"], "version": j["ver"]}
            except Exception:  # noqa: BLE001
                pass

        # 4) 从顶层目录名归纳线索
        all_entries = []
        for d, rec in res["dirs"].items():
            for e in rec["entries"]:
                all_entries.append((d, e))
        keys = ["robosuite", "sapien", "mani", "skill", "libero", "robodreamer", "dreamer", "robotwin", "isaac",
                "genie", "cog", "sim", "mujoco", "roma", "r2s2r", "bench", "venv", "env", "conda"]
        hits = [{"dir": d, "entry": e} for d, e in all_entries if any(k in e.lower() for k in keys)]
        res["findings"]["dir_name_hits"] = hits[:80]
    finally:
        try:
            ssh.close()
        except Exception:  # noqa: BLE001
            pass
    return res


def summarize(all_res):
    """把探测结果整理为可读结论（后续人工在报告中展开）。"""
    out = {}
    for host, r in all_res.items():
        if not r.get("connected"):
            out[host] = {"connected": False, "error": r.get("error")}
            continue
        pkgs = {}
        for py, rec in r.get("pythons", {}).items():
            for p, ok in (rec.get("found") or {}).items():
                if ok:
                    pkgs.setdefault(p, []).append(py)
        out[host] = {
            "connected": True,
            "gpus": r.get("gpus"),
            "disk": r.get("disk"),
            "top_dirs": {d: (rec["exists"], rec["entries"][:40]) for d, rec in r.get("dirs", {}).items()},
            "packages_found": {k: v for k, v in pkgs.items()},
            "python_candidates": r.get("python_candidates", []),
            "dir_name_hits": r.get("findings", {}).get("dir_name_hits", []),
        }
    return out


def main():
    all_res = {}
    for h in HOSTS:
        t0 = time.time()
        all_res[h] = probe_host(h)
        print(f"{h}: connected={all_res[h].get('connected')} in {time.time()-t0:.1f}s", flush=True)
    final = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "method": "paramiko SSH (Python 3.15); 仅单层 ls 顶层目录 + 顶层 venv 的 importlib.util.find_spec；未做递归 find、未下载/安装任何包、未启动仿真",
        "candidate_pkgs": CANDIDATE_PKGS,
        "hosts": all_res,
        "summary": summarize(all_res),
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(final, f, ensure_ascii=False, indent=2)
    print(json.dumps(final["summary"], ensure_ascii=False, indent=1)[:6000])


if __name__ == "__main__":
    main()
