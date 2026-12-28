# -*- coding: utf-8 -*-
"""P5 compact discrete token vocabulary for the tabletop planning DSL.

38 symbols (<=128 budget). Sequence layout (one <S> block per pick-and-place
unit, <E> ends the plan):

    <S> <ARM_a> <OBJ_o> <G0|G1>                       # PICK(a, o, g)  (implicit)
        [ <HANDOFF_R> | <HANDOFF_L> ]                 # HANDOFF_TO_dst(src,dst)
        ( <PLACE_IN> <CONT_c>                         # PLACE_IN(holder, c)
        | <PLACE_AT> ( <OFFSET_FROM> <REF> <NUM> <NUM>
                     | <ABS> <NUM> <NUM>
                     | <AREA> <AREA_token> )
        )
    ... <S> ... <E>

* The arm/object/grasp of PICK are tokens 2-4, so after token 3 the pair
  (arm, object) is fixed -> earliest actionable onset k_onset = 3.
* PLACE_* arm and object are implied by the unit (the parser enforces that
  placement arm == holder and PLACE_AT object == picked object), so they are
  not re-emitted.
* NUM = <POS|NEG> <D_d>... [<DOT> <D_d>...] encodes any 0.1 cm grid value
  losslessly (dsl_parser rounds coordinates to 1 decimal).
"""
import dsl_parser as P

SYMBOLS = [
    "<S>", "<E>",
    "<ARM_L>", "<ARM_R>",
    "<G0>", "<G1>",
    "<O_YELLOW_BLOCK>", "<O_ORANGE_BLOCK>", "<O_BLUE_BLOCK>", "<O_RED_BLOCK>",
    "<O_BREAD>", "<O_BLUE_BOX>",
    "<C_WHITE_BASKET>", "<C_YELLOW_BASKET>", "<C_WHITE_BAG>", "<C_ORANGE_BOX>",
    "<A_LEFT_AREA>", "<A_RIGHT_AREA>",
    "<PLACE_IN>", "<PLACE_AT>", "<HANDOFF_R>", "<HANDOFF_L>",
    "<OFFSET_FROM>", "<ABS>", "<AREA>",
    "<POS>", "<NEG>", "<DOT>",
    "<D0>", "<D1>", "<D2>", "<D3>", "<D4>", "<D5>", "<D6>", "<D7>", "<D8>", "<D9>",
]
assert len(SYMBOLS) == 38 and len(set(SYMBOLS)) == 38 and len(SYMBOLS) <= 128

SYM2IDX = {s: i for i, s in enumerate(SYMBOLS)}
DIGITS = ["<D%d>" % i for i in range(10)]
SIGNS = ("<POS>", "<NEG>")

OBJ_TOKEN = {
    "yellow_block": "<O_YELLOW_BLOCK>",
    "orange_block": "<O_ORANGE_BLOCK>",
    "blue_block": "<O_BLUE_BLOCK>",
    "red_block": "<O_RED_BLOCK>",
    "bread": "<O_BREAD>",
    "blue_box": "<O_BLUE_BOX>",
}
CONT_TOKEN = {
    "white_basket": "<C_WHITE_BASKET>",
    "yellow_basket": "<C_YELLOW_BASKET>",
    "white_bag": "<C_WHITE_BAG>",
    "orange_box": "<C_ORANGE_BOX>",
}
AREA_TOKEN = {"left_area": "<A_LEFT_AREA>", "right_area": "<A_RIGHT_AREA>"}
NAME_TOKENS = {}
for _d in (OBJ_TOKEN, CONT_TOKEN, AREA_TOKEN):
    for _k, _v in _d.items():
        NAME_TOKENS[_v] = _k
ARM_TOKENS = {"L": "<ARM_L>", "R": "<ARM_R>"}
TOKEN_ARMS = {"<ARM_L>": "L", "<ARM_R>": "R"}
HANDOFF_TOKENS = {"<HANDOFF_R>": "R", "<HANDOFF_L>": "L"}

# Human-readable token-format appendix appended to the original SYSTEM_PROMPT
# for the compact-token model (kept short; documents the output vocabulary).
TOKEN_APPENDIX = (
    "\n\nCompact token output (use ONLY these tokens, no spaces):\n"
    "<S> <ARM_L|ARM_R> <O_object> <G0|G1> [<HANDOFF_R|HANDOFF_L>] "
    "(<PLACE_IN> <C_container> | <PLACE_AT> <OFFSET_FROM> <ref> <NUM> <NUM> "
    "| <PLACE_AT> <ABS> <NUM> <NUM> | <PLACE_AT> <AREA> <A_area>) <E>\n"
    "One <S> block per PICK unit; omit the PICK keyword, the placement arm and the "
    "placement object (both are implied). <HANDOFF_R> means HANDOFF_TO_R(L, R). "
    "NUM = <POS|NEG> then one <D0..D9> per integer digit, then <DOT> and one <Dk> "
    "per decimal digit for 0.1 cm values (e.g. -5 -> <NEG><D5>, 35.9 -> "
    "<POS><D3><D5><DOT><D9>). ref is an <O_*> or <C_*> name token."
)
P5_SYSTEM_PROMPT = P.SYSTEM_PROMPT + TOKEN_APPENDIX


def encode_num(v):
    s = P.fmt_num(v)  # e.g. "-5", "35.9", "0"
    out = []
    neg = s.startswith("-")
    if neg:
        s = s[1:]
    out.append("<NEG>" if neg else "<POS>")
    if "." in s:
        ip, fp = s.split(".")
    else:
        ip, fp = s, ""
    for ch in ip:
        out.append("<D%s>" % ch)
    if fp and any(ch != "0" for ch in fp):
        out.append("<DOT>")
        for ch in fp:
            out.append("<D%s>" % ch)
    return out


def encode_dsl(dsl, with_end=True):
    """Canonical DSL text -> list of symbol strings."""
    res = P.parse_dsl(dsl)
    assert res["ok"], "invalid DSL: %r (%s)" % (dsl, res.get("error"))
    steps = res["steps"]
    out = []
    i = 0
    while i < len(steps):
        st = steps[i]
        assert st[0] == "PICK", st
        arm, obj, grasp = st[1], st[2], int(st[3])
        holder = arm
        out += ["<S>", ARM_TOKENS[arm], OBJ_TOKEN[obj], "<G%d>" % grasp]
        i += 1
        if i < len(steps) and steps[i][0] == "HANDOFF":
            hs = steps[i]
            assert hs[1] == holder
            holder = hs[2]
            out.append("<HANDOFF_%s>" % holder)
            i += 1
        ps = steps[i]
        assert ps[1] == holder, (ps, holder)
        if ps[0] == "PLACE_IN":
            out += ["<PLACE_IN>", CONT_TOKEN[ps[2]]]
        elif ps[0] == "PLACE_AT":
            assert ps[2] == obj
            tgt = ps[3]
            out.append("<PLACE_AT>")
            if tgt[0] == "OFFSET_FROM":
                ref = tgt[1]
                if ref in OBJ_TOKEN:
                    rt = OBJ_TOKEN[ref]
                elif ref in CONT_TOKEN:
                    rt = CONT_TOKEN[ref]
                elif ref in AREA_TOKEN:
                    rt = AREA_TOKEN[ref]
                else:
                    raise ValueError(ref)
                out += ["<OFFSET_FROM>", rt] + encode_num(tgt[2]) + encode_num(tgt[3])
            elif tgt[0] == "ABS":
                out += ["<ABS>"] + encode_num(tgt[1]) + encode_num(tgt[2])
            elif tgt[0] == "AREA":
                out += ["<AREA>", AREA_TOKEN[tgt[1]]]
            else:
                raise ValueError(tgt)
        else:
            raise ValueError(ps)
        i += 1
    if with_end:
        out.append("<E>")
    return out


def _parse_numbuf(toks):
    neg = toks[0] == "<NEG>"
    ds = []
    dot = False
    for t in toks[1:]:
        if t == "<DOT>":
            dot = True
            ds.append(".")
        else:
            ds.append(t[2])
    s = "".join(ds)
    if not s:
        raise ValueError("empty number")
    return round(float(("-" if neg else "") + s), 1)


class TokenDecoder:
    """Streaming decoder of the compact token sequence.

    feed(tok) consumes one symbol. `units` lists finalized units, `cur` is the
    in-progress unit (arm/obj may already be known while the rest is pending).
    """

    def __init__(self):
        self.raw = []
        self.units = []
        self.cur = None
        self.state = "START"
        self.done = False
        self.error = None
        self._holder = None
        self._numbuf = []
        self._num_fields = []
        self._num_idx = 0

    def actionable(self):
        """(arm, obj) of the first unit as soon as tokens 2-3 are in."""
        if self.units:
            u = self.units[0]
            return (u["arm"], u["obj"])
        if self.cur is not None and self.cur.get("arm") and self.cur.get("obj"):
            return (self.cur["arm"], self.cur["obj"])
        return None

    def _unit_to_steps(self, u):
        steps = [("PICK", u["arm"], u["obj"], int(u["grasp"]))]
        holder = u["arm"]
        if u.get("handoff"):
            steps.append(("HANDOFF", holder, u["handoff"]))
            holder = u["handoff"]
        if u["place"] == "PLACE_IN":
            steps.append(("PLACE_IN", holder, u["cont"]))
        else:
            k = u["target"]
            if k == "OFFSET_FROM":
                tgt = ("OFFSET_FROM", u["ref"], float(u["dx"]), float(u["dy"]))
            elif k == "ABS":
                tgt = ("ABS", float(u["x"]), float(u["y"]))
            else:
                tgt = ("AREA", u["area"])
            steps.append(("PLACE_AT", holder, u["obj"], tgt))
        return steps

    def _finish_unit(self):
        self.units.append(self.cur)
        self.cur = None
        self.state = "NEXT"

    def feed(self, tok):
        if self.done or self.error:
            return
        self.raw.append(tok)
        while tok is not None:
            s = self.state
            if s == "START":
                if tok == "<S>":
                    self.cur = dict(arm=None, obj=None, grasp=None, handoff=None,
                                    place=None, cont=None, target=None, ref=None,
                                    dx=None, dy=None, x=None, y=None, area=None)
                    self.state = "ARM"; tok = None
                else:
                    # tolerate stray token before first <S>
                    tok = None
            elif s == "ARM":
                if tok in TOKEN_ARMS:
                    self.cur["arm"] = TOKEN_ARMS[tok]; self.state = "OBJ"; tok = None
                else:
                    self.error = "expected ARM got %r" % tok; tok = None
            elif s == "OBJ":
                if tok in OBJ_TOKEN.values():
                    self.cur["obj"] = NAME_TOKENS[tok]; self.state = "GRASP"; tok = None
                else:
                    self.error = "expected OBJ got %r" % tok; tok = None
            elif s == "GRASP":
                if tok in ("<G0>", "<G1>"):
                    self.cur["grasp"] = int(tok[2]); self._holder = self.cur["arm"]
                    self.state = "PLACE_KIND"; tok = None
                else:
                    self.error = "expected G got %r" % tok; tok = None
            elif s == "PLACE_KIND":
                if tok == "<PLACE_IN>":
                    self.cur["place"] = "PLACE_IN"; self.state = "CONT"; tok = None
                elif tok == "<PLACE_AT>":
                    self.cur["place"] = "PLACE_AT"; self.state = "TARGET_KIND"; tok = None
                elif tok in HANDOFF_TOKENS:
                    if self.cur["handoff"] is not None or self.cur["place"] is not None:
                        self.error = "double handoff / handoff after place"; tok = None
                    else:
                        self.cur["handoff"] = HANDOFF_TOKENS[tok]
                        self._holder = HANDOFF_TOKENS[tok]
                        tok = None
                else:
                    self.error = "expected place/handoff got %r" % tok; tok = None
            elif s == "CONT":
                if tok in CONT_TOKEN.values():
                    self.cur["cont"] = NAME_TOKENS[tok]
                    self._finish_unit(); tok = None
                else:
                    self.error = "expected CONT got %r" % tok; tok = None
            elif s == "TARGET_KIND":
                if tok == "<OFFSET_FROM>":
                    self.cur["target"] = "OFFSET_FROM"; self.state = "REF"; tok = None
                elif tok == "<ABS>":
                    self.cur["target"] = "ABS"
                    self._num_fields = ["x", "y"]; self._num_idx = 0; self._numbuf = []
                    self.state = "NUM"; tok = None
                elif tok == "<AREA>":
                    self.cur["target"] = "AREA"; self.state = "AREA"; tok = None
                else:
                    self.error = "expected target kind got %r" % tok; tok = None
            elif s == "REF":
                if tok in NAME_TOKENS:
                    self.cur["ref"] = NAME_TOKENS[tok]
                    self._num_fields = ["dx", "dy"]; self._num_idx = 0; self._numbuf = []
                    self.state = "NUM"; tok = None
                else:
                    self.error = "expected ref name got %r" % tok; tok = None
            elif s == "NUM":
                if tok in DIGITS or tok == "<DOT>":
                    if tok == "<DOT>" and any(t == "<DOT>" for t in self._numbuf):
                        self.error = "double dot"
                        tok = None
                    else:
                        self._numbuf.append(tok); tok = None
                elif tok in SIGNS:
                    if self._numbuf:
                        # finish current number; next number starts with this sign
                        self._set_num(_parse_numbuf(self._numbuf))
                        self._numbuf = []
                        # tok stays to start next number
                    else:
                        self._numbuf.append(tok); tok = None
                else:
                    # terminator: finish last number, then reprocess tok
                    if not self._numbuf:
                        self.error = "unexpected %r in NUM" % tok; tok = None
                    else:
                        self._set_num(_parse_numbuf(self._numbuf))
                        self._numbuf = []
                        # _set_num finishes the unit on the last number;
                        # tok is reprocessed in NEXT (or NUM for an incomplete list)
            elif s == "AREA":
                if tok in AREA_TOKEN.values():
                    self.cur["area"] = NAME_TOKENS[tok]
                    self._finish_unit(); tok = None
                else:
                    self.error = "expected area got %r" % tok; tok = None
            elif s == "NEXT":
                if tok == "<S>":
                    self.cur = dict(arm=None, obj=None, grasp=None, handoff=None,
                                    place=None, cont=None, target=None, ref=None,
                                    dx=None, dy=None, x=None, y=None, area=None)
                    self.state = "ARM"; tok = None
                elif tok == "<E>":
                    self.done = True; self.state = "DONE"; tok = None
                else:
                    self.error = "expected <S> or <E> got %r" % tok; tok = None
            elif s == "DONE":
                self.error = "tokens after <E>"
                tok = None
            else:
                self.error = "bad state"
                tok = None

    def _set_num(self, val):
        f = self._num_fields[self._num_idx]
        self.cur[f] = val
        self._num_idx += 1
        if self._num_idx >= len(self._num_fields):
            self._finish_unit()


def decode_symbols_to_steps(symbols):
    """Symbols (without or with trailing <E>) -> canonical steps list + complete flag."""
    dec = TokenDecoder()
    for t in symbols:
        dec.feed(t)
    if dec.error:
        return None, False, dec.error
    if dec.cur is not None and dec.state not in ("NEXT", "DONE"):
        return None, False, "truncated sequence"
    steps = []
    for u in dec.units:
        steps += dec._unit_to_steps(u)
    return steps, dec.done, None


def steps_to_dsl(steps):
    lines = []
    for st in steps:
        if st[0] == "PICK":
            lines.append("PICK(%s, %s, %d)" % (st[1], st[2], int(st[3])))
        elif st[0] == "PLACE_IN":
            lines.append("PLACE_IN(%s, %s)" % (st[1], st[2]))
        elif st[0] == "HANDOFF":
            lines.append("HANDOFF_TO_%s(%s, %s)" % (st[2], st[1], st[2]))
        elif st[0] == "PLACE_AT":
            tgt = st[3]
            if tgt[0] == "OFFSET_FROM":
                ts = "OFFSET_FROM(%s, %s, %s)" % (tgt[1], P.fmt_num(tgt[2]), P.fmt_num(tgt[3]))
            elif tgt[0] == "ABS":
                ts = "ABS(%s, %s)" % (P.fmt_num(tgt[1]), P.fmt_num(tgt[2]))
            else:
                ts = "AREA(%s)" % tgt[1]
            lines.append("PLACE_AT(%s, %s, %s)" % (st[1], st[2], ts))
    return "\n".join(lines)


def decode_symbols(symbols):
    """Complete symbol list -> canonical DSL text (or None on error)."""
    steps, complete, err = decode_symbols_to_steps(symbols)
    if steps is None or not complete:
        return None
    return steps_to_dsl(steps)


def eval_symbols(symbols, teacher_dsl, tol=0.5):
    """Compare decoded compact output with teacher DSL using dsl_parser metrics."""
    steps, complete, err = decode_symbols_to_steps(symbols)
    teacher = P.parse_dsl(teacher_dsl)
    assert teacher["ok"]
    syntax_ok = bool(steps is not None and complete and err is None)
    semantic_ok = False
    exact_ok = False
    dsl_text = None
    if syntax_ok:
        dsl_text = steps_to_dsl(steps)
        res = P.parse_dsl(dsl_text)
        syntax_ok = bool(res["ok"])
        if syntax_ok:
            semantic_ok = bool(P.seq_semantic_equal(res["steps"], teacher["steps"], tol=tol))
            exact_ok = P.normalize_text(dsl_text) == P.normalize_text(teacher_dsl)
    return dict(syntax_ok=syntax_ok, semantic_ok=semantic_ok, exact_ok=exact_ok,
                dsl=dsl_text, error=err)
