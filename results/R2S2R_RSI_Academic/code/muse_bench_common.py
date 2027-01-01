# -*- coding: utf-8 -*-
"""Shared 4-tier task difficulty + speed benchmark suite for Muse / Mistral-5-Nano evaluations."""
import concurrent.futures
import json
import os
import random
import re
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import p5_tokens as T  # noqa: E402


def normalize_dsl_text(cd):
    s = (cd or "").strip()
    s = re.sub(r"[\s;；]+(?=(?:PICK|PLACE_IN|PLACE_AT|HANDOFF_TO_R|HANDOFF_TO_L)\s*\()", "\n", s)
    s = re.sub(r"\s*,\s*", ", ", s)
    return "\n".join(ln.strip() for ln in s.splitlines() if ln.strip())


ACTION_RE = re.compile(r"^(PICK|PLACE_IN|PLACE_AT|HANDOFF_TO_R|HANDOFF_TO_L)\s*\(", re.I)


def extract_dsl(text):
    s = (text or "").strip()
    m_json = re.search(r"\{[^{}]*\"(?:corrected_dsl|dsl)\"\s*:\s*\"((?:[^\"\\]|\\.)*)\"", s, re.S)
    if m_json:
        try:
            obj = json.loads(m_json.group(0))
            for k in ("corrected_dsl", "dsl"):
                if isinstance(obj.get(k), str) and "PICK" in obj[k]:
                    s = obj[k]
                    break
        except Exception:
            pass
    s = re.sub(r"```(?:dsl|python|text)?", "", s).replace("```", "")
    s = normalize_dsl_text(s)
    lines = []
    for ln in s.splitlines():
        ln = ln.strip()
        m = re.search(r"((?:PICK|PLACE_IN|PLACE_AT|HANDOFF_TO_R|HANDOFF_TO_L)\s*\(.*)", ln, re.I)
        if m:
            act = m.group(1)
            cut = re.split(r"(?:说明|解释|注：|Note:|Explanation|理由)", act)[0].strip()
            if cut.endswith((".", "。")) and cut.count(")") == cut.count("("):
                cut = cut[:-1]
            lines.append(cut)
    return "\n".join(lines).strip()


OBJ_GLOSSARY = (
    "物体英文名对照：yellow_block(黄积木/黄色方块)、orange_block(橙积木/橙色方块)、blue_block(蓝积木)、red_block(红积木)、"
    "bread(面包)、blue_box(蓝盒子)；容器名：white_basket(白篮子)、yellow_basket(黄篮子)、white_bag(白袋/white bag)、orange_box(橙盒)；"
    "区域名：left_area(左侧区域)、right_area(右侧区域)。"
)
DSL_SPEC = (
    "你是双臂机器人的高层任务规划器，只负责输出高层离散动作序列。动作语法严格为以下五种：\n"
    "- PICK(臂,物体,0)：用指定臂抓取物体，臂只能是 L 或 R。\n"
    "- PLACE_IN(臂,容器)：持物臂直接把已抓物体放进容器。\n"
    "- PLACE_AT(臂,物体,ABS(x,y))：持物臂把刚抓的物体放到桌面绝对坐标 (x,y) cm。\n"
    "- PLACE_AT(臂,物体,OFFSET_FROM(参考物,dx,dy))：放到参考物相对偏移位置（向左 dx 为负、向右为正；向机器人方向 dy 为负、远离为正，单位 cm）。\n"
    "- PLACE_AT(臂,物体,AREA(区域名))：放到区域（区域名只能是 left_area 或 right_area）。\n"
    "交接动作只有 HANDOFF_TO_R(L,R)（左臂交给右臂）和 HANDOFF_TO_L(R,L)（右臂交给左臂）。交接后必须由接手臂执行后续放置。\n"
    "重要规则：\n"
    "1. 只有 PICK 的取物臂按被取物体 x 坐标选择默认值（物体 x<0 用 L，x>=0 用 R），除非指令明确要求换手或交接。\n"
    "2. 放入容器 PLACE_IN 直接用持物臂完成，绝不因为容器在桌面对侧而额外加交接；只有指令本身明确要求交接时才使用交接动作。\n"
    "3. PLACE_AT 里的物体名和臂必须和刚 PICK 的一致（或交接后的接手臂）。\n"
    "格式示例（仅示范语法格式，请按用户实际场景和指令计算坐标与臂）：\n"
    "示例A：物体 blue_block 在 x=-12.0，指令“把蓝积木放进白袋” -> 输出两行：\n"
    "PICK(L, blue_block, 0)\nPLACE_IN(L, white_bag)\n"
    "示例B：物体 red_block 在 x=10.0，指令“放在白袋左边 5cm” -> 输出两行：\n"
    "PICK(R, red_block, 0)\nPLACE_AT(R, red_block, OFFSET_FROM(white_bag, -5, 0))\n"
    "只输出动作行，每条动作一行，不要输出任何解释、markdown 代码块或其他文字。"
    + OBJ_GLOSSARY
)


def final_answer(content, reasoning):
    for cand in (content or "", reasoning or ""):
        if not cand:
            continue
        s = cand
        if "<|message|>" in s:
            segs = s.split("<|start|>")
            user_segs = [g for g in segs if "to=user" in g]
            if user_segs:
                s = user_segs[-1].split("<|message|>", 1)[-1]
            else:
                s = s.split("<|message|>")[-1]
        s = re.sub(r"<\|[^>]*\|>", "", s).strip()
        if s:
            return s
    return ""


def build_task_cases():
    rows = json.load(open(os.path.join(HERE, "sft_core_rows.json"), encoding="utf-8"))
    rng = random.Random(2027)

    def pick_cat(cat, n):
        pool, seen = [], set()
        for r in rows:
            if r["category"] != cat:
                continue
            key = (r["user"], r["dsl"])
            if key in seen:
                continue
            seen.add(key)
            pool.append(r)
        idx = list(range(len(pool)))
        rng.shuffle(idx)
        return [pool[i] for i in idx[:n]]

    easy = pick_cat("inside", 8)
    med = pick_cat("abs_direct", 4) + pick_cat("area", 4)
    hard = pick_cat("handoff_lr", 8)
    repair = json.load(open(os.path.join(HERE, "bench_repair_cases.json"), encoding="utf-8"))[:12]
    return {"easy": easy, "medium": med, "hard": hard, "repair": repair}


CASES_CACHE = None


def get_cases():
    global CASES_CACHE
    if CASES_CACHE is None:
        CASES_CACHE = build_task_cases()
    return CASES_CACHE


def stream_chat(port, body, timeout=240):
    body = dict(body, stream=True, stream_options={"include_usage": True})
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode(), method="POST", headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    ttft = None
    t_first = t_last = None
    parts, rparts = [], []
    usage = {}
    ntok = 0
    finish_reason = None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        buf = b""
        while True:
            chunk = r.read1(65536) if hasattr(r, "read1") else r.read(4096)
            if not chunk:
                break
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                line = line.decode("utf-8", "ignore").strip()
                if not line.startswith("data:"):
                    continue
                ds = line[5:].strip()
                if ds == "[DONE]":
                    break
                try:
                    obj = json.loads(ds)
                except Exception:
                    continue
                if obj.get("usage"):
                    usage = obj["usage"]
                ch0 = ((obj.get("choices") or [{}])[0])
                if ch0.get("finish_reason"):
                    finish_reason = ch0["finish_reason"]
                delta = ((obj.get("choices") or [{}])[0].get("delta") or {})
                txt = delta.get("content") or ""
                rt = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if txt or rt:
                    now = time.time()
                    if ttft is None:
                        ttft = now - t0
                        t_first = now
                    t_last = now
                    ntok += 1
                    if txt:
                        parts.append(txt)
                    if rt:
                        rparts.append(rt)
    t_end = time.time()
    comp = int(usage.get("completion_tokens") or ntok)
    dur = max(1e-3, (t_last - t_first)) if (t_last and t_first and t_last > t_first) else max(0.05, t_end - t0 - (ttft or 0.0))
    return {
        "content": "".join(parts), "reasoning": "".join(rparts), "ttft_s": round(ttft or 0.0, 4),
        "wall_s": round(t_end - t0, 3), "comp_tokens": comp,
        "decode_tok_s": round(max(0, comp - 1) / dur, 2) if comp > 1 else round(comp / max(1e-3, t_end - t0), 2),
        "finish_reason": finish_reason,
    }


def post_chat(port, body, timeout=240):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode(), method="POST", headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        rj = json.loads(r.read().decode())
    dt = time.time() - t0
    msg = (rj.get("choices") or [{}])[0].get("message") or {}
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    u = rj.get("usage") or {}
    tim = rj.get("timings") or {}
    ct = int(u.get("completion_tokens") or 0)
    dec = tim.get("predicted_per_second")
    if not dec or not isinstance(dec, (int, float)):
        dec = max(0, ct - 1) / max(0.05, dt - (u.get("prompt_tokens", 0) / max(1.0, tim.get("prompt_per_second", 300.0))))
    return {
        "content": content, "reasoning": reasoning, "wall_s": round(dt, 3), "comp_tokens": ct,
        "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0,
        "prompt_tokens": u.get("prompt_tokens"), "decode_tok_s": round(float(dec), 2) if dec else 0.0,
        "ttft_est_s": round(max(0.0, dt - (ct / float(dec))) if dec else dt, 4),
        "timings": tim,
    }


def score_gen(text, gt):
    dsl = extract_dsl(text)
    syn = sem = False
    try:
        nd = normalize_dsl_text(dsl)
        if "PICK(" in nd and ("PLACE_IN(" in nd or "PLACE_AT(" in nd):
            ev = T.eval_symbols(T.encode_dsl(nd), gt, tol=0.5)
            syn = bool(ev.get("syntax_ok"))
            sem = bool(ev.get("semantic_ok"))
    except Exception:
        pass
    return syn, sem, dsl


def eval_suite(port, effort_cfg=None, max_gen_tokens=1024, max_repair_tokens=1400, log=print):
    effort_cfg = effort_cfg or {}
    cases = get_cases()
    out = {}

    def add_eff(body):
        b = dict(body)
        if "chat_template_kwargs" in effort_cfg:
            b["chat_template_kwargs"] = dict(effort_cfg["chat_template_kwargs"])
        if "extra_body" in effort_cfg:
            b.update(effort_cfg["extra_body"])
        return b

    try:
        stream_chat(port, add_eff({"model": "m", "messages": [{"role": "user", "content": "你好"}], "max_tokens": 8, "temperature": 0.0}), timeout=240)
    except Exception as e:
        log("warmup exception:", e)

    s_short = stream_chat(port, add_eff({"model": "m", "messages": [{"role": "user", "content": "请详细列出双臂机器人桌面抓取放置的安全检查清单。"}], "max_tokens": 128, "temperature": 0.0}), timeout=300)
    long_txt = ("桌面场景：黄色方块在(-19.2, 3.1)，橙色方块在(12.4, -2.0)，白色篮子在(7.1, 1.0)。双臂机器人位于两侧，中间有交接区域，需要考虑碰撞安全。" * 22)
    s_long = stream_chat(port, add_eff({"model": "m", "messages": [{"role": "user", "content": long_txt + "\n请给出放置规划。"}], "max_tokens": 32, "temperature": 0.0}), timeout=300)
    est_ptok = len(long_txt) * 2 // 3
    pre_tps = round(est_ptok / max(0.02, s_long["ttft_s"]), 2)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        t0 = time.time()
        conc = list(ex.map(lambda i: stream_chat(port, add_eff({"model": "m", "messages": [{"role": "user", "content": f"任务{i+1}：给出机械臂协作避障的安全检查清单。"}], "max_tokens": 80, "temperature": 0.0}), timeout=300), range(4)))
        cwall = time.time() - t0
    ctok = sum(x["comp_tokens"] for x in conc)
    out["speed"] = {
        "short_decode_tok_s": s_short["decode_tok_s"], "short_ttft_s": s_short["ttft_s"],
        "short_wall_s": s_short["wall_s"], "short_comp_tokens": s_short["comp_tokens"],
        "long_prefill_tok_s_est": pre_tps, "long_ttft_s": s_long["ttft_s"], "long_decode_tok_s": s_long["decode_tok_s"],
        "conc4_agg_tok_s": round(ctok / max(0.05, cwall), 2), "conc4_wall_s": round(cwall, 2), "conc4_tokens": ctok,
    }
    log("speed:", out["speed"])

    for tier in ("easy", "medium", "hard"):
        n_ok = n_syn = n_trunc = 0
        walls = []
        samples = []
        for i, c in enumerate(cases[tier]):
            body = add_eff({
                "model": "m",
                "messages": [{"role": "system", "content": DSL_SPEC}, {"role": "user", "content": f"{c['user']}\n用户指令：{c['instruction']}"}],
                "max_tokens": max_gen_tokens, "temperature": 0.0,
            })
            try:
                r = stream_chat(port, body, timeout=300)
            except Exception:
                r = {"content": "", "reasoning": "", "wall_s": 300.0, "comp_tokens": 0, "finish_reason": "error"}
            ans = final_answer(r.get("content") or "", r.get("reasoning") or "")
            syn, sem, edsl = score_gen(ans, c["dsl"])
            n_syn += int(syn); n_ok += int(sem)
            n_trunc += int(r.get("finish_reason") == "length" or ("PICK" not in ans and tier != "_"))
            walls.append(r["wall_s"])
            if i < 3:
                samples.append({"gt": c["dsl"], "pred": edsl, "raw": ans[:160], "sem": sem, "wall": round(r["wall_s"], 2)})
        n = len(cases[tier])
        out[tier] = {
            "n": n, "sem_acc": round(n_ok / n, 4), "syn_rate": round(n_syn / n, 4),
            "fail_or_trunc_rate": round(n_trunc / n, 4), "mean_wall_s": round(sum(walls) / max(1, len(walls)), 3), "samples": samples,
        }
        log(f"{tier}: sem={n_ok}/{n} syn={n_syn}/{n} mean_t={out[tier]['mean_wall_s']}s")

    sys_msg = ("你是机器人分层规划器的故障归因与纠错专家。输入给出桌面物体坐标、用户中文指令、以及规划器生成的错误DSL计划。"
               "DSL格式：PICK(臂,物体,g) 后跟可选 HANDOFF_TO_R(L,R) 或 HANDOFF_TO_L(R,L)，再跟 PLACE_IN(臂,容器) 或 PLACE_AT(臂,物体,ABS(x,y)/OFFSET_FROM(ref,dx,dy))。"
               "规则：x<0默认左臂L、x>=0默认右臂R（仅指PICK取物臂；容器放置直接用持物臂，除非明确交接）；交接后由接手方放置（HANDOFF_TO_R后右臂放，HANDOFF_TO_L后左臂放）；"
               "OFFSET_FROM中dx<0表示左、dx>0右，dy<0表示朝向机器人前方、dy>0后方。直接只输出一个JSON对象，不要多余文字："
               '{"error_type": "arm_choice"|"handoff"|"offset_value"|"object_or_type", "corrected_dsl": "修正后的完整DSL字符串"}')
    nj = nsyn = nsem = ntrunc = 0
    rwalls = []
    rsamples = []
    for i, c in enumerate(cases["repair"]):
        body = add_eff({
            "model": "m",
            "messages": [{"role": "system", "content": sys_msg}, {"role": "user", "content": f"{c['user']}\n\n错误规划DSL：\n{c['pred']}"}],
            "max_tokens": max_repair_tokens, "temperature": 0.0,
        })
        try:
            r = stream_chat(port, body, timeout=360)
            content = final_answer(r.get("content") or "", r.get("reasoning") or "")
            fr = r.get("finish_reason")
        except Exception:
            fr = "error"
            r = {"wall_s": 360.0}
            content = ""
        j_ok = s_ok = m_ok = False
        try:
            m = re.search(r"\{.*\}", content, re.S)
            if m:
                obj = json.loads(m.group(0))
                j_ok = True
                cd = obj.get("corrected_dsl")
                if isinstance(cd, str) and cd.strip():
                    nd = normalize_dsl_text(cd)
                    ev = T.eval_symbols(T.encode_dsl(nd), c["gt"], tol=0.5)
                    s_ok = bool(ev.get("syntax_ok"))
                    m_ok = bool(ev.get("semantic_ok"))
        except Exception:
            pass
        nj += int(j_ok); nsyn += int(s_ok); nsem += int(m_ok)
        ntrunc += int(fr == "length")
        rwalls.append(r["wall_s"])
        if i < 3:
            rsamples.append({"json": j_ok, "sem": m_ok, "wall": round(r["wall_s"], 2), "raw": content[:200]})
    nr = len(cases["repair"])
    out["repair"] = {
        "n": nr, "json_valid_rate": round(nj / nr, 4), "norm_syn_rate": round(nsyn / nr, 4),
        "norm_sem_rate": round(nsem / nr, 4), "length_stop_rate": round(ntrunc / nr, 4),
        "mean_wall_s": round(sum(rwalls) / max(1, len(rwalls)), 3), "samples": rsamples,
    }
    log(f"repair: json={nj}/{nr} syn={nsyn}/{nr} sem={nsem}/{nr} mean_t={out['repair']['mean_wall_s']}s")
    return out
