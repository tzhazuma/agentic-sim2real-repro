# -*- coding: utf-8 -*-
import json, shlex, time, paramiko
OUT = "external_benchmark_probe.json"
PKGS = ["robosuite", "sapien", "mani_skill", "libero", "robodreamer", "RoboTwin", "isaacgym", "isaaclab", "omni", "mujoco", "gymnasium", "gym", "robocasa", "metaworld", "rlbench", "pybullet", "dm_control", "calvin_env", "robomimic", "bddl"]
def run(ssh, cmd, timeout=25):
    try:
        _, so, se = ssh.exec_command(f"timeout {timeout} bash -lc {shlex.quote(cmd)}")
        out = so.read().decode("utf-8", "replace").strip(); rc = so.channel.recv_exit_status()
        return {"cmd": cmd, "rc": rc, "stdout": out, "stderr": se.read().decode("utf-8", "replace")[:300]}
    except Exception as e:
        return {"cmd": cmd, "rc": -1, "stdout": "", "stderr": repr(e)}
code = ("import importlib.util as u, sys, json; pkgs=" + repr(PKGS) + "; "
        "print(json.dumps({'ver': sys.version.split()[0], 'found': {p: bool(u.find_spec(p)) for p in pkgs}}))")
res = {}
for host in ["10.19.138.148", "10.19.138.149"]:
    ssh = paramiko.SSHClient(); ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(host, username="tangzh", password=__import__("os").environ.get("R2S2R_SSH_PASS", ""), timeout=12)
    cmds = [
        "ls -d /data/tangzh/*/*/bin/python* 2>/dev/null | head -30",
        "ls -d /data/tangzh/IsaacLab/* 2>/dev/null | head -30",
        "ls -1 /data/tangzh/r2s2r_bench 2>/dev/null | head -30",
        "ls -1 /data/tangzh/ruabench 2>/dev/null | head -25",
        "ls -1 /data/tangzh/r2s2r 2>/dev/null | head -30",
        "ls -d /home/tangzh/*/*/bin/python* /home/tangzh/data/* 2>/dev/null | head -30",
        "ls -d /home/tangzh/*isaac* /home/tangzh/*robo* /home/tangzh/*sim* /home/tangzh/*conda* /home/tangzh/.*conda* 2>/dev/null | head -20",
        "ls -d /data/tangzh/*isaac* /data/tangzh/*robo* /data/tangzh/*sim* /data/tangzh/*sapien* /data/tangzh/*mani* /data/tangzh/*dream* 2>/dev/null | head -30",
        "ls -1 /data/tangzh/skydive_lab 2>/dev/null | head -20",
    ]
    rr = []
    for c in cmds:
        r = run(ssh, c); rr.append(r)
        print(f"--- {host} $ {c}\n{r['stdout'][:1200]}")
    # probe newly found pythons
    found = []
    for line in rr[0]["stdout"].splitlines():
        p = line.strip()
        if p.endswith(("python", "python3", "python3.10", "python3.11", "python3.12")) and p not in found:
            found.append(p)
    for extra in ["/data/tangzh/liberoplus_venv/bin/python", "/data/tangzh/roma_libero_pro/sim_env/bin/python"]:
        r = run(ssh, f"test -x {extra} && echo yes || echo no")
        if r["stdout"].strip() == "yes" and extra not in found: found.append(extra)
    pys = {}
    for py in found[:20]:
        r = run(ssh, f"{py} -c {shlex.quote(code)}", 30)
        try:
            j = json.loads(r["stdout"].splitlines()[-1]); pys[py] = {"ver": j["ver"], "found": {k: v for k, v in j["found"].items() if v}}
        except Exception:
            pys[py] = {"error": r["stderr"][:150], "rc": r["rc"]}
        print("   PY", py, pys[py])
    res[host] = {"commands": rr, "pythons": pys}
    ssh.close()
d = json.load(open(OUT, encoding="utf-8")); d["followup_depth2_probe"] = res
json.dump(d, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
