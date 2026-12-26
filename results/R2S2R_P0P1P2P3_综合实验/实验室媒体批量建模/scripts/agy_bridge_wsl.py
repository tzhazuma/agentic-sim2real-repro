import os, sys, json, time, shutil, subprocess, tempfile, glob

def find_bin():
    cands = sorted(glob.glob("/home/linuxbrew/.linuxbrew/Caskroom/antigravity-cli/*/antigravity"))
    if not cands:
        cands = sorted(glob.glob("/home/*/.linuxbrew/Caskroom/antigravity-cli/*/antigravity"))
    if not cands:
        raise FileNotFoundError("antigravity CLI binary not found")
    return cands[-1]

def main():
    model, img_wsl, prompt_path, out_wsl = sys.argv[1:5]
    prompt = open(prompt_path, encoding="utf-8").read()
    work = tempfile.mkdtemp(prefix="agy_scene_", dir="/tmp")
    try:
        dst = os.path.join(work, "cur.jpg")
        shutil.copyfile(img_wsl, dst)
        args = [find_bin(), "--model", model, "--print-timeout=110s", "--output-format=json",
                "--disable-slash-commands", "--dangerously-skip-permissions", "--print=" + prompt]
        t0 = time.time()
        p = subprocess.run(args, cwd=work, capture_output=True, text=True, timeout=140,
                           env=dict(os.environ, AGY_CLI_DISABLE_AUTO_UPDATE="true"))
        rec = {"latency_s": round(time.time() - t0, 2), "returncode": p.returncode, "model": model}
        stdout = p.stdout or ""
        try:
            outer = json.loads(stdout)
            txt = outer.get("response", "")
        except Exception:
            txt = stdout
        import re
        txt = txt.strip()
        txt = re.sub(r"^```(?:json)?\s*", "", txt)
        txt = re.sub(r"\s*```$", "", txt)
        parsed = None
        local_repair_used = [False]
        try:
            parsed = json.loads(txt)
        except Exception:
            i, j = txt.find("{"), txt.rfind("}")
            if i >= 0 and j > i:
                try:
                    parsed = json.loads(txt[i:j + 1])
                except Exception:
                    pass
        if parsed is None and txt.startswith("{"):
            # attempt local repair of truncated JSON
            def repair(s):
                # close unterminated string, trim to last complete object in objects list
                k = s.find('"objects"')
                if k >= 0:
                    lb = s.find("[", k)
                    if lb >= 0:
                        # find matching last complete object by scanning braces
                        depth = 0; instr = False; esc = False; last_end = -1
                        for idx in range(lb, len(s)):
                            c = s[idx]
                            if instr:
                                if esc: esc = False
                                elif c == "\\": esc = True
                                elif c == '"': instr = False
                            else:
                                if c == '"': instr = True
                                elif c == "{":
                                    depth += 1
                                elif c == "}":
                                    depth -= 1
                                    if depth == 0: last_end = idx
                        if last_end > lb:
                            cand = s[:last_end + 1].rstrip().rstrip(",") + "]}"
                            try:
                                return json.loads(cand)
                            except Exception:
                                pass
                return None
            parsed = repair(txt)
            if parsed is not None:
                local_repair_used[0] = True
        rec["parsed"] = parsed
        rec["repaired_truncated_json"] = bool(parsed is not None and local_repair_used[0])
        rec["raw_tail"] = txt[-2000:]
        json.dump(rec, open(out_wsl, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    finally:
        shutil.rmtree(work, ignore_errors=True)

if __name__ == "__main__":
    main()
