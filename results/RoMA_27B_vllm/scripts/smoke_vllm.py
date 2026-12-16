#!/usr/bin/env python3
"""Smoke test for the RoMA-27B vLLM server on 149 (port 18100).

1) /v1/models
2) simple text prompt
3) official roma.deploy.client sample request (2 images)
Records raw outputs, latencies, token usage, and validates the RoMA command grammar.
"""
import json
import re
import subprocess
import sys
import time
import urllib.request

BASE = "http://127.0.0.1:18100/v1"
MODEL = "h-siyuan/RoMA-27B"
OUT = "/dev/shm/tangzh_roma_149/work"
REPO = "/dev/shm/tangzh_roma_149/repo"
PY = "/dev/shm/tangzh_roma_149/vllm_env/bin/python"


def post(path, payload, timeout=600):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        BASE + path,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        status = resp.status
        raw = resp.read().decode("utf-8", "replace")
    dt = time.time() - t0
    return status, raw, dt


def get(path, timeout=30):
    with urllib.request.urlopen(BASE + path, timeout=timeout) as resp:
        return resp.status, resp.read().decode("utf-8", "replace")


def main():
    results = {}

    status, raw = get("/models")
    results["models"] = {"status": status, "body": raw[:2000]}
    print("MODELS", status, raw[:500])

    # 1) simple prompt
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": "What is 2+2? Answer in one word."}],
        "temperature": 0.0,
        "max_tokens": 64,
    }
    try:
        status, raw, dt = post("/chat/completions", payload)
        obj = json.loads(raw)
        msg = obj["choices"][0]["message"]
        results["simple_prompt"] = {
            "http_status": status,
            "latency_s": round(dt, 3),
            "usage": obj.get("usage"),
            "message": msg,
            "raw_first_2000": raw[:2000],
        }
        print("SIMPLE", status, round(dt, 2), "msg=", msg)
    except Exception as e:
        results["simple_prompt"] = {"error": repr(e)}
        print("SIMPLE ERROR", repr(e))

    # 2) official client sample (temperature 0 for deterministic smoke)
    cmd = [
        PY, "-m", "roma.deploy.client",
        "--base-url", BASE,
        "--model", MODEL,
        "--system-file", "examples/data/sample_system.txt",
        "--observation", "@examples/data/sample_observation.txt",
        "--image", "examples/data/front_sample.jpg",
        "--image", "examples/data/wrist_sample.jpg",
        "--temperature", "0",
        "--top-p", "1.0",
        "--top-k", "-1",
        "--max-tokens", "4096",
    ]
    env = {"PYTHONPATH": REPO, "PATH": "/usr/bin:/bin"}
    t0 = time.time()
    try:
        p = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True, timeout=1200)
        dt = time.time() - t0
        open(OUT + "/client_sample_reply.txt", "w").write(p.stdout)
        open(OUT + "/client_sample_stderr.txt", "w").write(p.stderr)
        reply = p.stdout
        # grammar check
        commands = []
        has_commands_hdr = "COMMANDS:" in reply
        if has_commands_hdr:
            tail = reply.split("COMMANDS:", 1)[1]
            commands = [ln.strip() for ln in tail.splitlines() if ln.strip()][:8]
        pat = re.compile(
            r"^(move\s+(-?\d+(\.\d+)?\s+){1,3}-?\d+(\.\d+)?|"
            r"move\s+[xyz]\s+-?\d+(\.\d+)?|"
            r"rotate\s+(roll|pitch|yaw)\s+-?\d+(\.\d+)?|"
            r"point\s+(down|down15|down30|down45|down60|down75|forward)|"
            r"gripper\s+(open|close|-?\d+(\.\d+)?)|home|wait|done)$"
        )
        # simpler explicit checks
        def valid_cmd(c):
            parts = c.split()
            if not parts:
                return False
            k = parts[0]
            if k == "move":
                return len(parts) in (3, 4) and all(_num(x) for x in parts[1:]) and (len(parts) == 3 or parts[1] in "xyz")
            if k == "rotate":
                return len(parts) == 3 and parts[1] in ("roll", "pitch", "yaw") and _num(parts[2])
            if k == "point":
                return len(parts) == 2 and parts[1] in ("down", "down15", "down30", "down45", "down60", "down75", "forward")
            if k == "gripper":
                return len(parts) == 2 and (parts[1] in ("open", "close") or _num(parts[1]))
            if k in ("home", "wait", "done"):
                return len(parts) == 1
            return False

        cmd_lines = []
        if has_commands_hdr:
            for ln in reply.split("COMMANDS:", 1)[1].splitlines():
                if ln.strip() and not ln.strip().startswith("<"):
                    cmd_lines.append(ln.strip())
        results["official_client_sample"] = {
            "returncode": p.returncode,
            "wall_s": round(dt, 3),
            "reply_chars": len(reply),
            "has_think_tag": "<think>" in reply,
            "has_commands_header": has_commands_hdr,
            "command_lines": cmd_lines[:10],
            "all_commands_valid": bool(cmd_lines) and all(valid_cmd(c) for c in cmd_lines[:4]),
            "reply_head_1500": reply[:1500],
            "reply_tail_800": reply[-800:],
            "stderr_tail": p.stderr[-1000:],
        }
        print("CLIENT rc=", p.returncode, "wall=", round(dt, 2), "chars=", len(reply),
              "cmds=", cmd_lines[:4], "valid=", results["official_client_sample"]["all_commands_valid"])
        print("REPLY_HEAD:\n", reply[:800])
    except Exception as e:
        results["official_client_sample"] = {"error": repr(e)}
        print("CLIENT ERROR", repr(e))

    json.dump(results, open(OUT + "/smoke_results.json", "w"), ensure_ascii=False, indent=2)
    print("WROTE", OUT + "/smoke_results.json")


def _num(x):
    try:
        float(x)
        return True
    except Exception:
        return False


if __name__ == "__main__":
    main()
