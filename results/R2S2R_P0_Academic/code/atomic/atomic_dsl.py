# -*- coding: utf-8 -*-
"""Atomic-integer coordinate compact DSL: 1 Llama BPE integer token per 0.1 cm coordinate.
Grammar skeleton (25 structural symbols) reuses official p5_tokens grammar and evaluator 100%.
"""
import copy, re
import p5_tokens as T
import dsl_parser as P

BIAS = 500
STRUCT_SYMS = [s for s in T.SYMBOLS if not (s in ("<POS>", "<NEG>", "<DOT>") or (s.startswith("<D") and s.endswith(">") and len(s) == 4))]
assert len(STRUCT_SYMS) == 25


def build_maps(tok, sym_ids):
    u_to_tid = {}
    tid_to_u = {}
    for u in range(1000):
        ids = tok([str(u)], add_special_tokens=False)["input_ids"][0]
        assert len(ids) == 1, (u, ids)
        u_to_tid[u] = ids[0]
        tid_to_u[ids[0]] = u
    struct_t2s = {sym_ids[T.SYMBOLS.index(s)]: s for s in STRUCT_SYMS}
    struct_s2t = {s: sym_ids[T.SYMBOLS.index(s)] for s in STRUCT_SYMS}
    return dict(u_to_tid=u_to_tid, tid_to_u=tid_to_u, struct_t2s=struct_t2s, struct_s2t=struct_s2t)


def _num_tids(v, u_to_tid):
    u = int(round(float(v) * 10.0)) + BIAS
    assert 0 <= u < 1000, f"coordinate {v} out of atomic range"
    return [u_to_tid[u]]


def encode_dsl_atomic(dsl, maps, with_end=True):
    u_to_tid = maps["u_to_tid"]; s2t = maps["struct_s2t"]
    res = P.parse_dsl(dsl)
    assert res["ok"], "invalid DSL: %r" % dsl
    steps = res["steps"]
    out = []
    i = 0
    while i < len(steps):
        st = steps[i]
        arm, obj, grasp = st[1], st[2], int(st[3])
        holder = arm
        out += [s2t["<S>"], s2t[T.ARM_TOKENS[arm]], s2t[T.OBJ_TOKEN[obj]], s2t["<G%d>" % grasp]]
        i += 1
        if i < len(steps) and steps[i][0] == "HANDOFF":
            holder = steps[i][2]
            out.append(s2t["<HANDOFF_%s>" % holder])
            i += 1
        ps = steps[i]
        if ps[0] == "PLACE_IN":
            out += [s2t["<PLACE_IN>"], s2t[T.CONT_TOKEN[ps[2]]]]
        else:
            tgt = ps[3]
            out.append(s2t["<PLACE_AT>"])
            if tgt[0] == "OFFSET_FROM":
                ref = tgt[1]
                rt = T.OBJ_TOKEN.get(ref) or T.CONT_TOKEN.get(ref) or T.AREA_TOKEN.get(ref)
                out += [s2t["<OFFSET_FROM>"], s2t[rt]] + _num_tids(tgt[2], u_to_tid) + _num_tids(tgt[3], u_to_tid)
            elif tgt[0] == "ABS":
                out += [s2t["<ABS>"]] + _num_tids(tgt[1], u_to_tid) + _num_tids(tgt[2], u_to_tid)
            elif tgt[0] == "AREA":
                out += [s2t["<AREA>"], s2t[T.AREA_TOKEN[tgt[1]]]]
        i += 1
    if with_end:
        out.append(s2t["<E>"])
    return out


def expand_tids_to_syms(tids, maps):
    t2s = maps["struct_t2s"]; tid_to_u = maps["tid_to_u"]
    out = []
    for tid in tids:
        tid = int(tid)
        if tid in t2s:
            out.append(t2s[tid])
        elif tid in tid_to_u:
            u = tid_to_u[tid]
            v = round((u - BIAS) / 10.0, 1)
            out.extend(T.encode_num(v))
        else:
            # unknown token: break decoding via invalid marker
            out.append("<INVALID>")
    return out


def eval_atomic_tids(tids, teacher_dsl, tol=0.5):
    try:
        syms = expand_tids_to_syms(tids, maps_global)
    except Exception as e:
        return dict(syntax_ok=False, semantic_ok=False, exact_ok=False, dsl=None, error=str(e))
    return T.eval_symbols(syms, teacher_dsl, tol=tol)


maps_global = None


def eval_atomic(tids, teacher_dsl, maps, tol=0.5):
    syms = expand_tids_to_syms(tids, maps)
    return T.eval_symbols(syms, teacher_dsl, tol=tol)


class AtomicGrammar:
    """Streaming legality state machine for constrained decoding on model token IDs."""
    def __init__(self, maps):
        self.maps = maps
        self.dec = T.TokenDecoder()
        self.num_remaining = 0
        self.tids = []

    @property
    def done(self):
        return self.dec.done or bool(self.dec.error)

    @property
    def error(self):
        return self.dec.error

    @property
    def state(self):
        return "NUM" if self.num_remaining > 0 else self.dec.state

    def legal_tids(self):
        if self.done:
            return []
        if self.num_remaining > 0:
            return list(self.maps["u_to_tid"].values())
        out = []
        for s, tid in self.maps["struct_s2t"].items():
            d2 = copy.deepcopy(self.dec)
            try:
                d2.feed(s)
                if d2.error:
                    continue
                if self.dec.state in ("START",) and s != "<S>":
                    continue
                out.append(tid)
            except Exception:
                continue
        return out

    def feed(self, tid):
        tid = int(tid)
        self.tids.append(tid)
        if self.num_remaining > 0:
            u = self.maps["tid_to_u"][tid]
            v = round((u - BIAS) / 10.0, 1)
            for s in T.encode_num(v):
                self.dec.feed(s)
            self.num_remaining -= 1
        else:
            s = self.maps["struct_t2s"][tid]
            self.dec.feed(s)
            if not self.dec.error and self.dec.state == "NUM":
                self.num_remaining = 2


ABS_PAIR_RE = re.compile(r"[\(（]\s*(-?\d+(?:\.\d+)?)\s*[,，]\s*(-?\d+(?:\.\d+)?)\s*[\)）]")
DIST_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*(?:cm|厘米)")


def _dir_of_phrase(phrase):
    p = phrase.lower()
    cats = set()
    if "左" in phrase or "left" in p:
        cats.add("L")
    if "右" in phrase or "right" in p:
        cats.add("R")
    if any(k in phrase for k in ("正前", "前方", "往前", "向前", "前面")) or "in front" in p:
        cats.add("F")
    if any(k in phrase for k in ("正后", "后方", "往后", "向后", "后面")) or re.search(r"\bback\b", p):
        cats.add("B")
    if len(cats) != 1:
        return None
    return {"L": (-1, 0), "R": (1, 0), "F": (0, -1), "B": (0, 1)}[next(iter(cats))]


def apply_numeric_rules(instruction, tids, maps):
    """Conservative deterministic numeric post-verification on parsed canonical steps."""
    syms = expand_tids_to_syms(tids, maps)
    steps, complete, err = T.decode_symbols_to_steps(syms)
    if steps is None or not complete:
        return list(tids), False, 0
    changed = False
    n_changed_fields = 0
    place_idxs = [i for i, st in enumerate(steps) if st[0] == "PLACE_AT"]
    if not place_idxs:
        return list(tids), False, 0

    abs_idxs = [i for i in place_idxs if steps[i][3][0] == "ABS"]
    pairs = [(float(a), float(b)) for a, b in ABS_PAIR_RE.findall(instruction)]
    if abs_idxs and len(pairs) == len(abs_idxs):
        for pi, val in zip(abs_idxs, pairs):
            st = steps[pi]
            new_tgt = ("ABS", round(val[0], 1), round(val[1], 1))
            if new_tgt != st[3]:
                steps[pi] = (st[0], st[1], st[2], new_tgt)
                changed = True
                n_changed_fields += 2

    off_idxs = [i for i in place_idxs if steps[i][3][0] == "OFFSET_FROM"]
    dm = list(DIST_RE.finditer(instruction))
    if off_idxs and len(dm) == len(off_idxs):
        for k, (oi, m) in enumerate(zip(off_idxs, dm)):
            seg_start = max(0, m.start() - 60) if k == 0 else (dm[k - 1].end() + m.start()) // 2
            if k == len(dm) - 1:
                seg_end = min(len(instruction), m.end() + 38)
            else:
                seg_end = min((m.end() + dm[k + 1].start()) // 2 + 10, dm[k + 1].start() - 1) if dm[k + 1].start() > m.end() else m.end()
            sgn = _dir_of_phrase(instruction[seg_start:seg_end])
            d = abs(float(m.group(1)))
            if sgn is not None and d > 0:
                dx, dy = round(sgn[0] * d, 1), round(sgn[1] * d, 1)
                st = steps[oi]
                new_tgt = ("OFFSET_FROM", st[3][1], dx, dy)
                if new_tgt != st[3]:
                    steps[oi] = (st[0], st[1], st[2], new_tgt)
                    changed = True
                    n_changed_fields += 2

    if changed:
        dsl = T.steps_to_dsl(steps)
        res = P.parse_dsl(dsl)
        if res["ok"]:
            return encode_dsl_atomic(dsl, maps), True, n_changed_fields
    return list(tids), False, 0


def eval_corrected_steps(tids_corr, teacher_dsl, tol=0.5):
    syms = expand_tids_to_syms(tids_corr, maps_global)
    return T.eval_symbols(syms, teacher_dsl, tol=tol)
