import os, sys, json, time, shutil, subprocess, tempfile, uuid

import glob
_bins = sorted(glob.glob("/home/linuxbrew/.linuxbrew/Caskroom/antigravity-cli/*/antigravity"), key=lambda p: os.path.getmtime(p))
BIN = _bins[-1] if _bins else "/home/linuxbrew/.linuxbrew/Caskroom/antigravity-cli/1.6.4/antigravity"

def main():
    model, img_wsl, prompt_path, out_wsl = sys.argv[1:5]
    prompt = open(prompt_path, encoding="utf-8").read()
    # isolated work dir per call so parallel calls never overwrite each other's cur.jpg
    work = tempfile.mkdtemp(prefix="agy_scene_", dir="/tmp")
    try:
        dst = os.path.join(work, "cur.jpg")
        shutil.copyfile(img_wsl, dst)
        args = [BIN, "--model", model, "--print-timeout=110s", "--output-format=json",
                "--disable-slash-commands", "--dangerously-skip-permissions", "--print=" + prompt]
        t0 = time.time()
        p = subprocess.run(args, cwd=work, capture_output=True, text=True, timeout=130,
                           env=dict(os.environ, AGY_CLI_DISABLE_AUTO_UPDATE="true"))
        rec = {"latency_s": round(time.time()-t0, 2), "returncode": p.returncode}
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
        try:
            parsed = json.loads(txt)
        except Exception:
            i, j = txt.find("{"), txt.rfind("}")
            if i >= 0 and j > i:
                try:
                    parsed = json.loads(txt[i:j+1])
                except Exception:
                    pass
        rec["parsed"] = parsed
        rec["raw_tail"] = txt[-1500:]
        json.dump(rec, open(out_wsl, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    finally:
        shutil.rmtree(work, ignore_errors=True)

if __name__ == "__main__":
    main()
