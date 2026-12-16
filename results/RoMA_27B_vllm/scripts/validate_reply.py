import json, re, sys

path = sys.argv[1] if len(sys.argv) > 1 else "/dev/shm/tangzh_roma_149/work/client_sample_reply.txt"
r = open(path, encoding="utf-8").read()

def _num(x):
    try:
        float(x); return True
    except Exception:
        return False

def valid(c):
    p = c.split()
    if not p: return False
    k = p[0]
    if k == "move":
        if len(p) == 3: return p[1] in ("x", "y", "z") and _num(p[2])
        if len(p) == 4: return all(_num(x) for x in p[1:])
        return False
    if k == "rotate":
        return len(p) == 3 and p[1] in ("roll", "pitch", "yaw") and _num(p[2])
    if k == "point":
        return len(p) == 2 and p[1] in ("down", "down15", "down30", "down45", "down60", "down75", "forward")
    if k == "gripper":
        return len(p) == 2 and (p[1] in ("open", "close") or _num(p[1]))
    return k in ("home", "wait", "done") and len(p) == 1

tail = r.split("COMMANDS:", 1)[1] if "COMMANDS:" in r else ""
cmds = [l.strip() for l in tail.splitlines() if l.strip() and not l.strip().startswith("<")]
print("CHARS", len(r))
print("HAS_THINK", "thinking" in r or "</think>" in r)
print("HAS_NOTES", "NOTES:" in r)
print("COMMANDS_LIST", cmds)
print("ALL_VALID", bool(cmds) and all(valid(c) for c in cmds))
print("IS_JSON", False)
try:
    json.loads(r); print("JSON_PARSE", True)
except Exception:
    print("JSON_PARSE", False)
print("---BEGIN---")
print(r)
print("---END---")
