# -*- coding: utf-8 -*-
"""Generic sequential multi-engine benchmark runner with GPU free-memory guard and full PPID-tree cleanup."""
import argparse
import json
import os
import signal
import subprocess
import time
import urllib.request

from muse_bench_common import eval_suite


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def all_procs():
    t = {}
    for d in os.listdir("/proc"):
        if d.isdigit():
            try:
                st = open(f"/proc/{d}/stat").read().rsplit(")", 1)[1].split()
                t[int(d)] = int(st[1])
            except Exception:
                pass
    return t


def tree_pids(root):
    pps = all_procs()
    kids = {}
    for k, pp in pps.items():
        kids.setdefault(pp, []).append(k)
    out, stack = [], [root]
    while stack:
        x = stack.pop()
        out.append(x)
        stack.extend(kids.get(x, []))
    return out


def kill_tree(root):
    for sig, pause in ((signal.SIGTERM, 6), (signal.SIGKILL, 3)):
        ids = list(reversed(tree_pids(root)))
        for i in ids:
            try:
                os.kill(i, sig)
            except Exception:
                pass
        time.sleep(pause)
    try:
        if os.path.exists(f"/proc/{root}"):
            os.kill(root, signal.SIGKILL)
    except Exception:
        pass


def gpu_info():
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.used,memory.free", "--format=csv,noheader,nounits"]).decode()
    res = {}
    for ln in out.strip().splitlines():
        idx, used, free = [int(x.strip()) for x in ln.split(",")]
        res[idx] = {"used": used, "free": free}
    return res


def pick_gpus(candidates, need_free_mb, count=1):
    gi = gpu_info()
    picked = []
    for c in candidates:
        if gi.get(c, {}).get("free", 0) >= need_free_mb:
            picked.append(c)
            if len(picked) == count:
                return picked
    return None


def http_health(port):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
            return r.status == 200
    except Exception:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=3) as r:
                return r.status == 200
        except Exception:
            return False


def save_atomic(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def start_one_server(job, port, extra_flags, log_dir):
    engine = job["engine"]
    gi = gpu_info()
    need = job.get("min_free_mb", 12000)
    candidates = job.get("gpus", [3, 0])
    chosen = pick_gpus(candidates, need, int(job.get("n_gpus", 1)))
    if chosen is None:
        return None, f"insufficient free VRAM: need {need} MiB on {candidates}, now {gi}"

    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONUNBUFFERED="1")
    for k, v in (job.get("env_extra") or {}).items():
        env[k] = v

    if engine == "llama":
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(x) for x in chosen)
        env["LD_LIBRARY_PATH"] = job.get("lib_dir", "") + ":" + env.get("LD_LIBRARY_PATH", "")
        base = [job["bin"], "-m", job["model"], "--host", "127.0.0.1", "--port", str(port),
                "-c", str(job.get("ctx", 12288)), "-t", "12", "--parallel", "4", "--jinja"] + extra_flags
        cmds = [base]
        for alt in (job.get("bin_candidates") or []):
            if os.path.exists(alt):
                cmds.append([alt] + base[1:])
    else:
        # Basalt: physical GPU indices via --gpu
        gpu_flag = chosen if len(chosen) == 1 else job.get("gpu_list_for_basalt", chosen)
        b_args = ["--host", "127.0.0.1", "--port", str(port), "--max-context", str(job.get("ctx", 8192)),
                  "--gpu", ",".join(str(x) for x in gpu_flag)]
        if len(gpu_flag) > 1 and job.get("gpu_mode"):
            b_args += ["--gpu-mode", job["gpu_mode"]]
        b_args += extra_flags
        root = job.get("basalt_root") or os.path.dirname(os.path.dirname(job["bin"]))
        py = job.get("python") or os.path.join(root, ".venv/bin/python")
        cmds = [[job["bin"], "serve", job["model"], "--python", py] + b_args,
                [py, "-m", "serve.server", "--engine-bin", job["bin"], "--model", job["model"]] + b_args]

    for cmd in cmds:
        lf_path = os.path.join(log_dir, f"srv_{port}_{int(time.time())}.log")
        lf = open(lf_path, "w")
        proc_cwd = job.get("basalt_root") if engine != "llama" else None
        penv = dict(env)
        if engine != "llama" and proc_cwd:
            penv["PYTHONPATH"] = proc_cwd + ":" + penv.get("PYTHONPATH", "")
            env["PYTHONPATH"] = penv["PYTHONPATH"]
        try:
            p = subprocess.Popen(cmd, env=penv, cwd=proc_cwd, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
        except Exception as _pe:
            lf.close()
            log("Popen failed for binary", cmd[0], str(_pe))
            continue
        t0 = time.time()
        ready = False
        while time.time() - t0 < 360:
            if p.poll() is not None:
                break
            if http_health(port):
                ready = True
                break
            time.sleep(3)
        if ready:
            startup = round(time.time() - t0, 1)
            # measure vram delta on chosen GPUs after 3s settle
            time.sleep(3)
            ug = gpu_info()
            used_sum = sum(ug[c]["used"] for c in chosen)
            return (p, lf, startup, chosen, used_sum), None
        tail = ""
        try:
            lf.close()
            tail = open(lf_path, errors="ignore").read()[-1500:]
        except Exception:
            pass
        log("server failed with cmd0=", cmd[0], "retrying alt if any; tail:", tail[-500:])
        kill_tree(p.pid)
        time.sleep(5)
    return None, "all server commands failed to become ready"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cfg = json.load(open(args.config, encoding="utf-8"))
    jobs = cfg["jobs"]
    results = {}
    if os.path.exists(args.out):
        try:
            results = json.load(open(args.out, encoding="utf-8"))
        except Exception:
            results = {}
    log_dir = os.path.join(os.path.dirname(args.out), "logs")
    os.makedirs(log_dir, exist_ok=True)

    for j in jobs:
        name = j["name"]
        if results.get(name, {}).get("done"):
            log("SKIP already done:", name)
            continue
        if j.get("wait_marker"):
            wm = j["wait_marker"]
            tw = time.time()
            while not os.path.exists(wm) and time.time() - tw < 1500:
                time.sleep(15)
            if not os.path.exists(wm):
                results[name] = {"done": True, "skipped": f"marker timeout {wm}"}
                save_atomic(args.out, results)
                continue

        for effort in j.get("efforts", ["default"]):
            ekey = f"{name}__eff-{effort}"
            if results.get(ekey, {}).get("done"):
                log("SKIP already done:", ekey)
                continue
            mode = j.get("effort_mode", "none")
            extra = list(j.get("extra_args") or [])
            eff_cfg = {}
            if mode == "server_flag":
                if effort != "default":
                    extra += ["--reasoning-effort", effort]
            elif mode == "template_kwarg":
                if effort != "default":
                    eff_cfg["chat_template_kwargs"] = {"reasoning_effort": effort}
            elif mode == "request_field":
                if effort != "default":
                    eff_cfg["extra_body"] = {"reasoning_effort": effort}

            port = int(j.get("port_base", 18700)) + (abs(hash(ekey)) % 500)
            # deterministic port per job+effort from simple sum
            port = int(j.get("port_base", 18700)) + (sum(ord(ch) for ch in ekey) % 400)
            log("START", ekey, "port=", port, "extra=", extra)
            srv, err = start_one_server(j, port, extra, log_dir)
            entry = {"name": ekey, "effort": effort, "engine": j["engine"], "model_label": j["model_label"],
                     "host_label": cfg.get("host_label"), "extra_args": extra}
            if srv is None:
                entry["ready"] = False
                entry["error"] = err
                entry["done"] = True
                results[ekey] = entry
                save_atomic(args.out, results)
                log("FAILED START", ekey, err)
                continue
            proc, lf, startup, chosen, used_sum = srv
            entry["ready"] = True
            entry["startup_s"] = startup
            entry["physical_gpus"] = chosen
            entry["gpu_used_sum_mib_after"] = used_sum
            log("READY", ekey, "startup", startup, "s gpus", chosen)
            try:
                suite = eval_suite(port, eff_cfg, max_gen_tokens=j.get("max_gen_tokens", 1024),
                                   max_repair_tokens=j.get("max_repair_tokens", 1400), log=log)
                entry["suite"] = suite
            except Exception as e:
                entry["bench_error"] = str(e)
                log("BENCH EXCEPTION", ekey, e)
            finally:
                kill_tree(proc.pid)
                try:
                    lf.close()
                except Exception:
                    pass
                time.sleep(8)
            entry["done"] = True
            results[ekey] = entry
            save_atomic(args.out, results)
            log("DONE", ekey)

    results["_meta"] = {"all_jobs_done": True, "finished_at": time.time(), "host_label": cfg.get("host_label")}
    save_atomic(args.out, results)
    log("TRACK_ALL_DONE")


if __name__ == "__main__":
    main()
