"""F1D-v2 RUABench C-TR-01 numbered-parcel OCR + visual-servo policy.

Reuses kinematics/geometry primitives from the F1-D policy module
(/data/tangzh/f1d_ruabench/f1d_policy.py) without modifying it.

Policy `ctr01_ocr`:
  * parses the requested parcel number from observation["instruction"];
  * patrols the wrist camera over detected parcels on the conveyor and reads
    printed number labels (white decal with black digit) via template
    correlation against the 1..6 templates in ocr_templates.npz;
  * once the requested number is recognised (and projected to world
    coordinates through the wrist camera model), picks that parcel with the
    proven servo phases and places it in the basket;
  * if no target number has been recognised by the scan deadline, falls back
    to grabbing the leftmost unconfirmed parcel in reach (generic default when
    the printed numbers cannot be read).
"""

import atexit
import json
import math
import os
import re
import sys
import time

import cv2
import numpy as np

_F1D_DIR = "/data/tangzh/f1d_ruabench"
if _F1D_DIR not in sys.path:
    sys.path.insert(0, _F1D_DIR)

from f1d_policy import (  # noqa: E402
    EXT_F,
    EXT_POS,
    EXT_R,
    IMG_H,
    IMG_W,
    R_DOWN,
    WRIST_F,
    WRIST_POS_IN_HAND,
    WRIST_R_IN_HAND,
    PolicyBase,
    _safe_predict,
    detect_external_parcels,
    detect_wrist_parcel,
    ext_unproject,
    panda_ik_best,
    q2R,
)
from ruabench.runner.vla_adapter import VLAAdapter  # noqa: E402

TEMPLATE_PATH = os.environ.get("F1D_OCR_TEMPLATES", "/data/tangzh/f1d_ruabench_v2/ocr_templates.npz")
TEMPLATE_SIZE = 32


def _load_templates():
    d = np.load(TEMPLATE_PATH)
    return {int(k[1:]): d[k].astype(np.float32) for k in d.files}


def classify_digit_mask(mask, temps):
    """Correlation of a 32x32 binary digit mask vs templates, rotation search."""
    if mask is None:
        return None, None, []
    scores = []
    for rot in range(4):
        m = np.rot90(mask, rot).copy()
        a = m - m.mean()
        na = float(np.linalg.norm(a)) + 1e-6
        for n, t in temps.items():
            b = t - t.mean()
            s = float((a * b).sum() / (na * (np.linalg.norm(b) + 1e-6)))
            scores.append((s, n, rot))
    # best score per digit (over rotations)
    per_digit = {}
    for s, n, rot in scores:
        if n not in per_digit or s > per_digit[n][0]:
            per_digit[n] = (s, rot)
    ranked = sorted(((v[0], k, v[1]) for k, v in per_digit.items()), reverse=True)
    best_s, best_n, _ = ranked[0]
    second_s = ranked[1][0] if len(ranked) > 1 else 0.0
    return best_n, best_s, [(round(float(s), 3), int(n)) for s, n, _rot in ranked[:3]]


def extract_digit_mask(crop_rgb, size=TEMPLATE_SIZE):
    """Normalise a white-label RGB crop to a size x size binary digit mask."""
    g = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    h, w = g.shape
    if h < 8 or w < 8:
        return None
    thr = min(175.0, 0.66 * float(np.percentile(g, 90)))
    dark = (g < thr).astype(np.uint8)
    b = max(1, int(0.05 * min(h, w)))
    if h - 2 * b >= 6 and w - 2 * b >= 6:
        dark[:b] = 0
        dark[-b:] = 0
        dark[:, :b] = 0
        dark[:, -b:] = 0
    if int(dark.sum()) < 8:
        return None
    ys, xs = np.where(dark > 0)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    sub = dark[y0 : y1 + 1, x0 : x1 + 1]
    # connected components: keep the largest non-border component (digit)
    nlab, lab, stats, cent = cv2.connectedComponentsWithStats(sub, 8)
    if nlab <= 1:
        return None
    best = None
    for i in range(1, nlab):
        x, y, ww, hh, area = [int(v) for v in stats[i]]
        if best is None or area > best[0]:
            best = (area, x, y, ww, hh)
    area, x, y, ww, hh = best
    comp = (lab[y : y + hh, x : x + ww] == lab[y + hh // 2, x + ww // 2] if False else None)
    # component mask directly from label index
    idx = np.unique(lab[y : y + hh, x : x + ww])
    idx = idx[idx != 0]
    if len(idx) > 1:
        areas = [(int((lab == k).sum()), k) for k in idx]
        k = max(areas)[1]
    else:
        k = idx[0]
    comp = (lab == k).astype(np.uint8)[y : y + hh, x : x + ww]
    H, W = comp.shape
    S = max(H, W)
    pad = np.zeros((S, S), np.uint8)
    pad[(S - H) // 2 : (S - H) // 2 + H, (S - W) // 2 : (S - W) // 2 + W] = comp
    t = cv2.resize(pad.astype(np.float32), (size, size), interpolation=cv2.INTER_AREA)
    t = cv2.GaussianBlur(t, (3, 3), 0.6)
    return t


def find_white_labels(rgb, roi):
    """Return list of white-label candidate boxes inside roi=(x0,y0,x1,y1)."""
    x0, y0, x1, y1 = roi
    sub = rgb[y0:y1, x0:x1].astype(np.int16)
    mn = sub.min(axis=2)
    mx = sub.max(axis=2)
    sat = mx - mn
    mask = ((mn > 190) & (sat < 14)).astype(np.uint8)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask, 8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = [int(v) for v in stats[i]]
        if area < 90 or w < 9 or h < 9:
            continue
        if w > 180 or h > 180:
            continue
        if x <= 1 or y <= 1 or x + w >= (x1 - x0 - 1) or y + h >= (y1 - y0 - 1):
            continue
        fill = area / float(w * h)
        if fill < 0.45:
            continue
        out.append({"x": x + x0, "y": y + y0, "w": w, "h": h, "area": area,
                    "cx": float(cent[i][0] + x0), "cy": float(cent[i][1] + y0), "fill": fill})
    out.sort(key=lambda d: -d["area"])
    return out


from ocr_v2_core import classify_digit_mask, extract_digit_mask, find_white_labels  # noqa: E402


def wrist_pixel_to_world(u, v, obs, z_plane=0.887):
    robot = obs["robots"]["panda"]
    hp = np.array(robot["state"]["hand_position"], float)
    hq = np.array(robot["state"]["hand_quaternion"], float)
    Rwh = q2R(hq)
    if Rwh[2, 2] > -0.75:
        return None
    Rcam = Rwh @ WRIST_R_IN_HAND
    pcam = hp + Rwh @ WRIST_POS_IN_HAND
    d_cam = np.array([(u - IMG_W / 2.0) / WRIST_F, -(v - IMG_H / 2.0) / WRIST_F, -1.0])
    d_w = Rcam @ d_cam
    if d_w[2] >= -0.05:
        return None
    t = (z_plane - pcam[2]) / d_w[2]
    p = pcam + t * d_w
    return float(p[0]), float(p[1])


class CTR01OCRModel(PolicyBase):
    BASKET = np.array([-0.219, -0.0456])
    BELT_X = 0.100
    GRASP_Z = 0.952
    HOVER_Z = 1.035
    BELT_V = 0.022
    REACH_Y_MIN = -0.56
    REACH_Y_MAX = 0.38
    Y_MIN_CLAMP = -0.44
    Y_MAX_CLAMP = 0.42
    SCAN_DEADLINE_S = 14.6
    CONF_ACCEPT = 0.60
    MARGIN_MIN = 0.05

    def __init__(self, chunk=4):
        super().__init__(chunk)
        self.temps = _load_templates()
        self.target_num = None
        self.phase = "scan"
        self.phase_calls = 0
        self.attempts = 0
        # tracking
        self.tracks = []
        self.next_track_id = 0
        self.scan_target_id = None
        self.hover_dwell = 0
        self.hover_started_t = None
        # grab tracking (linked to CTR01Servo-style phases)
        self.locked = False
        self.grab_track_id = None
        self.y_est = None
        self.t_detect = None
        self.v_est = 0.04
        self.wrist_y = None
        self.wrist_t = None
        self.wrist_v = 0.05
        self.wrist_uses = 0
        self.last_ty = -0.40
        self.grab_started_t = None
        self.grab_label_num = None
        self.grab_label_conf = None
        self.fallback_used = False
        # logs
        self.reco_log = []
        self.dump_dir = os.environ.get("F1D_OCR_DUMP_DIR", "")
        self.annot_dir = os.environ.get("F1D_OCR_ANNOT_DIR", "")
        self.dump_all = os.environ.get("F1D_OCR_DUMP_ALL", "0") == "1"
        self._dump_count = 0
        self._annot_count = 0
        self._dbg_calls = set(
            int(x) for x in os.environ.get("F1D_OCR_DEBUG_CALLS", "").split(",") if x.strip()
        )

    # ------------------------------------------------------------------
    # stats
    # ------------------------------------------------------------------
    def _flush_stats(self):
        if not self._stats_file:
            return
        d = np.array(self.durations, dtype=float)
        summary = {
            "calls": int(len(d)),
            "mean_s": float(d.mean()) if len(d) else None,
            "p50_s": float(np.percentile(d, 50)) if len(d) else None,
            "p95_s": float(np.percentile(d, 95)) if len(d) else None,
            "max_s": float(d.max()) if len(d) else None,
            "phases": self.phase_log,
            "debug": self.debug[-400:],
            "target_num": self.target_num,
            "final_phase": self.phase,
            "fallback_used": self.fallback_used,
            "grab_label_num": self.grab_label_num,
            "grab_label_conf": self.grab_label_conf,
            "grab_started_t": self.grab_started_t,
            "attempts": self.attempts,
            "reco_events": self.reco_log,
            "tracks": [
                {k: tr.get(k) for k in ("id", "num", "conf", "src", "y_last", "t_last", "v", "hover_done_t")}
                for tr in self.tracks
            ],
        }
        try:
            os.makedirs(os.path.dirname(self._stats_file), exist_ok=True)
            with open(self._stats_file, "w") as f:
                json.dump(summary, f, indent=1)
        except Exception:
            pass

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def _set_phase(self, phase, sim_t):
        self.phase = phase
        self.phase_calls = 0
        self.phase_log.append({"phase": phase, "sim_s": round(float(sim_t), 2), "call": self.calls})

    def _track_y(self, tr, sim_t):
        return tr["y"] + tr["v"] * max(0.0, sim_t - tr["t"])

    def _find_track(self, tid):
        for tr in self.tracks:
            if tr["id"] == tid:
                return tr
        return None

    def _nearest_track(self, y, tol=0.09, sim_t=0.0):
        best = None
        for tr in self.tracks:
            d = abs(self._track_y(tr, sim_t) - y)
            if d < tol and (best is None or d < best[0]):
                best = (d, tr)
        return best[1] if best else None

    def _record_label(self, tr, digit, conf, src, sim_t):
        if tr is not None:
            if tr["num"] is None or conf > (tr.get("conf") or 0.0):
                tr["num"] = digit
                tr["conf"] = conf
                tr["src"] = src
                tr["read_t"] = sim_t
            tr["hover_done_t"] = sim_t

    def _update_tracks(self, parcels, sim_t):
        for tr in self.tracks:
            tr["y_pred"] = self._track_y(tr, sim_t)
        used = set()
        for p in parcels:
            y = p["y"]
            best = None
            for i, tr in enumerate(self.tracks):
                if i in used:
                    continue
                d = abs(tr["y_pred"] - y)
                if d < 0.11 and (best is None or d < best[0]):
                    best = (d, i)
            if best is not None:
                i = best[1]
                tr = self.tracks[i]
                dt = sim_t - tr["t"]
                if 0.05 < dt < 1.5:
                    v = (y - tr["y"]) / dt
                    if -0.02 <= v <= 0.20:
                        tr["v"] = 0.6 * tr["v"] + 0.4 * v
                tr["y"] = y
                tr["t"] = sim_t
                tr["miss"] = 0
                used.add(i)
            else:
                self.tracks.append(
                    {
                        "id": self.next_track_id,
                        "y": y,
                        "t": sim_t,
                        "v": self.BELT_V,
                        "num": None,
                        "conf": 0.0,
                        "src": None,
                        "read_t": None,
                        "hover_done_t": None,
                        "miss": 0,
                    }
                )
                used.add(len(self.tracks) - 1)
                self.next_track_id += 1
        # prune tracks that left the ROI for a while or were grabbed
        self.tracks = [
            tr for tr in self.tracks if (sim_t - tr["t"]) < 6.0
        ]

    # ------------------------------------------------------------------
    # wrist OCR
    # ------------------------------------------------------------------
    def _ocr_wrist(self, wrist, observation, sim_t, hand, allow_grab=True):
        """Detect/classify white number labels in wrist image.

        Returns list of detection dicts; may trigger target acquisition.
        """
        if wrist is None or hand[2] < 0.96 or hand[2] > 1.26:
            return []
        # ROI excludes near foreground (robot arm) and far background shelves
        roi = (15, 15, IMG_W - 15, IMG_H - 15)
        labels = find_white_labels(wrist, roi)
        outs = []
        for lb in labels[:6]:
            x, y, w, h = lb["x"], lb["y"], lb["w"], lb["h"]
            crop = wrist[y : y + h, x : x + w]
            mask = extract_digit_mask(crop)
            digit, conf, ranked = classify_digit_mask(mask, self.temps)
            if digit is None or conf is None:
                continue
            world = wrist_pixel_to_world(lb["cx"], lb["cy"], observation, z_plane=0.887)
            if world is None:
                continue
            wx, wy = world
            on_belt = (0.0 <= wx <= 0.22) and (-0.85 <= wy <= 0.75)
            margin = (ranked[0][0] - ranked[1][0]) if (ranked and len(ranked) > 1) else conf
            accepted = bool(conf >= self.CONF_ACCEPT and margin >= self.MARGIN_MIN and on_belt)
            ev = {
                "call": self.calls,
                "sim_s": round(float(sim_t), 2),
                "digit": int(digit),
                "conf": round(float(conf), 3),
                "ranked": ranked,
                "u": round(float(lb["cx"]), 1),
                "v": round(float(lb["cy"]), 1),
                "bw": int(w),
                "bh": int(h),
                "area": int(lb["area"]),
                "world_x": round(float(wx), 4),
                "world_y": round(float(wy), 4),
                "on_belt": bool(on_belt),
                "accepted": accepted,
                "hand_y": round(float(hand[1]), 3),
                "hand_z": round(float(hand[2]), 3),
            }
            outs.append(ev)
            if accepted:
                # associate with a track or create one at label world y
                tr = self._nearest_track(wy, tol=0.07, sim_t=sim_t)
                if tr is None:
                    tr = {
                        "id": self.next_track_id,
                        "y": wy,
                        "t": sim_t,
                        "v": self.BELT_V,
                        "num": None,
                        "conf": 0.0,
                        "src": None,
                        "read_t": None,
                        "hover_done_t": None,
                        "miss": 0,
                    }
                    self.tracks.append(tr)
                    self.next_track_id += 1
                else:
                    # refine track y with label position if label is near blob/center
                    if abs(wy - self._track_y(tr, sim_t)) < 0.05:
                        tr["y"] = wy
                        tr["t"] = sim_t
                self._record_label(tr, int(digit), float(conf), "label", sim_t)
                ev["track_id"] = tr["id"]
                self.reco_log.append(ev)
                # annotate evidence image
                if self.annot_dir:
                    self._annotate(wrist, lb, digit, conf, sim_t)
                # target acquisition
                if allow_grab and int(digit) == self.target_num and self.phase == "scan":
                    self._begin_grab(tr, wy, float(conf), int(digit), sim_t)
                elif allow_grab and int(digit) == self.target_num and self.phase == "track":
                    # refresh target y
                    self.y_est = wy
                    self.t_detect = sim_t
            else:
                if conf >= 0.45:
                    self.reco_log.append(ev)
        if self.dump_dir and (self.dump_all or self._dump_count < 12):
            self._dump(self.dump_dir, wrist, observation, sim_t, "wrist", outs)
        return outs

    def _annotate(self, wrist, lb, digit, conf, sim_t):
        if self._annot_count >= 30:
            return
        try:
            os.makedirs(self.annot_dir, exist_ok=True)
            img = cv2.cvtColor(wrist, cv2.COLOR_RGB2BGR).copy()
            x, y, w, h = lb["x"], lb["y"], lb["w"], lb["h"]
            cv2.rectangle(img, (x - 2, y - 2), (x + w + 2, y + h + 2), (0, 0, 255), 2)
            txt = "id=%d %.2f" % (int(digit), float(conf))
            cv2.putText(img, txt, (max(2, x - 30), max(14, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
            fn = os.path.join(self.annot_dir, "reco_call%04d_t%05.2f_d%d_c%.2f.png" % (self.calls, sim_t, int(digit), float(conf)))
            cv2.imwrite(fn, img)
            self._annot_count += 1
        except Exception:
            pass

    def _dump(self, d, img, observation, sim_t, tag, outs):
        try:
            os.makedirs(d, exist_ok=True)
            rgb = img
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            fn = os.path.join(d, "%s_call%04d_t%05.2f.png" % (tag, self.calls, sim_t))
            cv2.imwrite(fn, bgr)
            meta = {
                "call": self.calls,
                "sim_s": round(float(sim_t), 2),
                "tag": tag,
                "hand": [round(float(v), 4) for v in observation["robots"]["panda"]["state"]["hand_position"]],
                "hand_q": [round(float(v), 4) for v in observation["robots"]["panda"]["state"]["hand_quaternion"]],
                "phase": self.phase,
                "vertical": True,
            }
            with open(os.path.join(d, "%s_call%04d_meta.json" % (tag, self.calls)), "w") as f:
                json.dump(meta, f)
            self._dump_count += 1
        except Exception:
            pass

    # ------------------------------------------------------------------
    # grab transition
    # ------------------------------------------------------------------
    def _begin_grab(self, tr, wy, conf, digit, sim_t):
        self.grab_track_id = tr["id"]
        self.grab_label_num = digit
        self.grab_label_conf = conf
        self.grab_started_t = sim_t
        self.y_est = wy
        self.t_detect = sim_t
        self.locked = True
        self.wrist_y = wy
        self.wrist_t = sim_t
        self.wrist_v = self.BELT_V
        self._set_phase("track", sim_t)

    # ------------------------------------------------------------------
    # main predict
    # ------------------------------------------------------------------
    @_safe_predict
    def predict(self, observation):
        self._maybe_dump(observation)
        sim_t = float(observation.get("state_sim_time_s", 0.0))
        robot = self._robot(observation)
        hand = np.array(robot["state"]["hand_position"], float)
        gap = float(robot["state"].get("finger_gap", 0.079))
        ext = observation["images"].get("external")
        wrist = observation["images"].get("wrist")
        if self.target_num is None:
            instr = observation.get("instruction", "") or ""
            m = re.search(r"(?:parcel|package)\s*(\d+)", instr, re.I)
            self.target_num = int(m.group(1)) if m else 0
            self.phase_log.append({"phase": "init_target", "target_num": self.target_num,
                                   "instruction": instr[:120], "sim_s": round(sim_t, 2), "call": self.calls})
        n = self.chunk
        active_scan = self.phase in ("scan", "track", "descend", "grasp")
        parcels = detect_external_parcels(ext) if (ext is not None and active_scan) else []
        if self.phase == "scan":
            self._update_tracks(parcels, sim_t)
        self.phase_calls += 1
        # debug dump
        if self.dump_all and self.dump_dir and self.calls in self._dbg_calls:
            self._dump(self.dump_dir, wrist, observation, sim_t, "wrist", [])
            self._dump(self.dump_dir, ext, observation, sim_t, "ext", [])

        # wrist blob measurement (parcel under wrist camera)
        wy = None
        wblob = None
        if wrist is not None and active_scan and hand[2] < 1.25:
            w = detect_wrist_parcel(wrist, observation)
            if w is not None:
                wblob = w
                if abs(w["x"] - hand[0]) < 0.16 and abs(w["y"] - hand[1]) < 0.20:
                    if self.wrist_y is not None and self.wrist_t is not None:
                        dt = sim_t - self.wrist_t
                        if 0.05 < dt < 0.8:
                            v = min(0.20, max(0.0, (w["y"] - self.wrist_y) / dt))
                            self.wrist_v = 0.5 * self.wrist_v + 0.5 * v
                    self.wrist_y = w["y"]
                    self.wrist_t = sim_t
                    wy = w["y"]
                    self.wrist_uses += 1

        tgt = None
        grip = 0.08
        if self.phase == "scan":
            tgt, grip = self._scan_step(sim_t, hand, observation, wrist, parcels, wy)
        else:
            tgt, grip = self._grab_step(sim_t, hand, observation, wrist, parcels, wy, gap)

        self.debug.append(
            {
                "call": self.calls,
                "sim_s": round(sim_t, 2),
                "phase": self.phase,
                "n": len(parcels),
                "ntr": len(self.tracks),
                "tgt_tr": self.scan_target_id if self.phase == "scan" else self.grab_track_id,
                "wy": None if wy is None else round(wy, 3),
                "hand": [round(float(v), 3) for v in hand],
                "gap": round(gap, 3),
                "ty": round(self.last_ty, 3),
                "tgt": None if tgt is None else [round(float(v), 3) for v in tgt],
            }
        )
        return self.plan_to(observation, tgt, R_DOWN, grip, n, hold=(tgt is None))

    # ------------------------------------------------------------------
    # scan / patrol
    # ------------------------------------------------------------------
    def _pick_scan_target(self, sim_t):
        cands = []
        for tr in self.tracks:
            y = self._track_y(tr, sim_t)
            if y < self.REACH_Y_MIN or y > self.REACH_Y_MAX:
                continue
            if tr["num"] is not None and tr["num"] != self.target_num:
                continue
            if tr["hover_done_t"] is None:
                pri = 0
            else:
                age = sim_t - tr["hover_done_t"]
                if tr["num"] is None and age >= 1.5:
                    pri = 1
                else:
                    continue
            cands.append((pri, -y, tr["id"], tr))
        if not cands:
            return None
        cands.sort(key=lambda c: (c[0], c[1]))
        return cands[0][3]

    def _scan_step(self, sim_t, hand, observation, wrist, parcels, wy):
        # OCR whenever wrist is reasonably low (close enough to read labels)
        if wrist is not None and hand[2] < 1.24:
            outs = self._ocr_wrist(wrist, observation, sim_t, hand, allow_grab=True)
            if self.phase != "scan":
                # switched to grab during OCR
                return self._grab_target_cmd(sim_t, hand, wy)
        # select / maintain hover target
        tr = self._find_track(self.scan_target_id) if self.scan_target_id is not None else None
        changed = False
        if tr is not None:
            ytr = self._track_y(tr, sim_t)
            if (tr["hover_done_t"] is not None) or (ytr > self.REACH_Y_MAX + 0.03) or (ytr < self.REACH_Y_MIN - 0.04):
                tr = None
                self.scan_target_id = None
        if tr is None:
            tr = self._pick_scan_target(sim_t)
            if tr is not None:
                self.scan_target_id = tr["id"]
                self.hover_dwell = 0
                self.hover_started_t = sim_t
                changed = True
        if tr is None:
            # nothing to inspect: park/hold at hover station watching new arrivals
            y_cmd = -0.42
            if self.hover_dwell == 0:
                self.hover_started_t = sim_t
            self.hover_dwell += 1
            return np.array([self.BELT_X, y_cmd, self.HOVER_Z]), 0.08

        y_est = self._track_y(tr, sim_t)
        # closed-loop with wrist measurement when the blob is near this track
        if wy is not None and abs(wy - y_est) < 0.12:
            dt = sim_t - tr["t"]
            if 0.05 < dt < 1.5:
                v = (wy - tr["y"]) / dt
                if -0.02 <= v <= 0.20:
                    tr["v"] = 0.6 * tr["v"] + 0.4 * v
            tr["y"] = wy
            tr["t"] = sim_t
            tr["y_pred"] = wy
            y_est = wy
        v_use = tr["v"]
        lead = 0.32 if changed else 0.22
        y_cmd = max(self.REACH_Y_MIN - 0.06, min(self.REACH_Y_MAX, y_est + v_use * lead))
        at_hover = abs(hand[1] - y_cmd) < 0.035 and hand[2] < self.HOVER_Z + 0.04
        if at_hover:
            self.hover_dwell += 1
        # dwell: give rolling tubes time to expose a label
        if self.hover_dwell >= 4 and tr["hover_done_t"] is None:
            tr["hover_done_t"] = sim_t
            self.scan_target_id = None
        # deadline fallback
        if sim_t >= self.SCAN_DEADLINE_S:
            fb = self._pick_fallback(sim_t)
            if fb is not None:
                self.fallback_used = True
                self.phase_log.append({"phase": "fallback_pick", "track_id": fb["id"],
                                       "y": round(self._track_y(fb, sim_t), 3),
                                       "sim_s": round(sim_t, 2), "call": self.calls})
                self._begin_grab(fb, self._track_y(fb, sim_t), 0.0, 0, sim_t)
                return self._grab_target_cmd(sim_t, hand, wy)
        return np.array([self.BELT_X, y_cmd, self.HOVER_Z]), 0.08

    def _pick_fallback(self, sim_t):
        cands = []
        for tr in self.tracks:
            y = self._track_y(tr, sim_t)
            if y < -0.50 or y > 0.36:
                continue
            if tr["num"] is not None and tr["num"] != self.target_num:
                continue
            cands.append((y, tr["id"], tr))
        if not cands:
            return None
        cands.sort(key=lambda c: c[0])
        return cands[0][2]

    # ------------------------------------------------------------------
    # grab phases (adapted from CTR01ServoModel)
    # ------------------------------------------------------------------
    def _grab_target_cmd(self, sim_t, hand, wy):
        tr = self._find_track(self.grab_track_id) if self.grab_track_id is not None else None
        meas = None
        v_use = 0.0
        if tr is not None:
            meas = self._track_y(tr, sim_t)
            v_use = tr["v"]
        if self.y_est is not None and self.t_detect is not None:
            pred = self.y_est + self.v_est * max(0.0, sim_t - self.t_detect)
            meas = pred
        if wy is not None and meas is not None and abs(wy - meas) < 0.12:
            meas = wy
            v_use = self.wrist_v
        ty = max(self.Y_MIN_CLAMP, min(self.Y_MAX_CLAMP, (meas if meas is not None else -0.40) + v_use * 0.30))
        self.last_ty = ty
        return np.array([self.BELT_X, ty, 1.05]), 0.08

    def _grab_step(self, sim_t, hand, observation, wrist, parcels, wy, gap):
        # refresh grab track from external detections
        tr = self._find_track(self.grab_track_id) if self.grab_track_id is not None else None
        if tr is not None:
            for p in parcels:
                yp = p["y"]
                pred = self._track_y(tr, sim_t)
                if abs(yp - pred) < 0.09:
                    dt = sim_t - tr["t"]
                    if 0.05 < dt < 1.5:
                        v = (yp - tr["y"]) / dt
                        if -0.02 <= v <= 0.20:
                            tr["v"] = 0.6 * tr["v"] + 0.4 * v
                    tr["y"] = yp
                    tr["t"] = sim_t
            if tr["num"] == self.target_num or self.fallback_used:
                pred = self._track_y(tr, sim_t)
                if self.y_est is None or self.t_detect is None:
                    self.y_est, self.t_detect, self.v_est = pred, tr["t"], tr["v"]
                elif abs(self.y_est + self.v_est * max(0.0, sim_t - self.t_detect) - pred) < 0.09:
                    dt = sim_t - self.t_detect
                    if 0.05 < dt < 1.5:
                        v = (pred - self.y_est) / dt
                        if -0.02 <= v <= 0.20:
                            self.v_est = 0.5 * self.v_est + 0.5 * v
                    self.y_est, self.t_detect = pred, sim_t

        ext_y = None
        if self.y_est is not None and self.t_detect is not None:
            ext_y = self.y_est + self.v_est * max(0.0, sim_t - self.t_detect)
        # wrist blob gating: must be near predicted target y to avoid locking a neighbour
        meas_y = None
        v_use = 0.0
        lead_t = 0.45
        if wy is not None and (ext_y is None or abs(wy - ext_y) < 0.10):
            meas_y = wy
            v_use = self.wrist_v
            lead_t = 0.32
        elif ext_y is not None:
            meas_y = ext_y
            v_use = self.v_est
            lead_t = 0.45

        def y_target(extra=0.0):
            if meas_y is None:
                return -0.40
            return max(self.Y_MIN_CLAMP, min(self.Y_MAX_CLAMP, meas_y + v_use * (lead_t + extra)))

        tgt = None
        grip = 0.08
        if self.phase == "track":
            # opportunistic OCR refresh while tracking
            if wrist is not None and 0.97 < hand[2] < 1.24:
                self._ocr_wrist(wrist, observation, sim_t, hand, allow_grab=True)
                if self.y_est is not None and self.t_detect is not None and abs(self.y_est - (meas_y or self.y_est)) < 0.12:
                    ext_y = self.y_est + self.v_est * max(0.0, sim_t - self.t_detect)
                    meas_y = ext_y
            ty = y_target(0.05)
            self.last_ty = ty
            tgt = np.array([self.BELT_X, ty, 1.05])
            if meas_y is not None and meas_y >= -0.45 and self.phase_calls >= 2:
                self._set_phase("descend", sim_t)
        elif self.phase == "descend":
            ty = y_target(0.05)
            self.last_ty = ty
            tgt = np.array([self.BELT_X, ty, self.GRASP_Z])
            if (hand[2] < 0.978 and self.phase_calls >= 2) or self.phase_calls >= 6:
                self._set_phase("grasp", sim_t)
        elif self.phase == "grasp":
            ty = y_target(0.02)
            self.last_ty = ty
            tgt = np.array([self.BELT_X, ty, self.GRASP_Z])
            grip = 0.0
            if self.phase_calls >= 4:
                self._set_phase("lift", sim_t)
        elif self.phase == "lift":
            tgt = np.array([self.BELT_X, self.last_ty, 1.14])
            grip = 0.0
            if self.phase_calls >= 3:
                if gap < 0.014:
                    self.attempts += 1
                    if self.attempts < 2 and meas_y is not None and meas_y < 0.28:
                        self._set_phase("track", sim_t)
                    else:
                        self._set_phase("done", sim_t)
                else:
                    self._set_phase("carry", sim_t)
        elif self.phase == "carry":
            tx = self.BASKET[0] + float(np.clip(2.0 * (self.BASKET[0] - hand[0]), -0.03, 0.03))
            ty = self.BASKET[1] + float(np.clip(2.0 * (self.BASKET[1] - hand[1]), -0.03, 0.03))
            tgt = np.array([tx, ty, 1.14])
            grip = 0.0
            xy_err = float(np.hypot(hand[0] - self.BASKET[0], hand[1] - self.BASKET[1]))
            if (self.phase_calls >= 5 and xy_err < 0.008) or self.phase_calls >= 10:
                self._set_phase("place", sim_t)
        elif self.phase == "place":
            tx = self.BASKET[0] + float(np.clip(2.0 * (self.BASKET[0] - hand[0]), -0.03, 0.03))
            ty = self.BASKET[1] + float(np.clip(2.0 * (self.BASKET[1] - hand[1]), -0.03, 0.03))
            tgt = np.array([tx, ty, 0.955])
            grip = 0.0
            xy_err = float(np.hypot(hand[0] - self.BASKET[0], hand[1] - self.BASKET[1]))
            if (self.phase_calls >= 3 and hand[2] < 0.978 and xy_err < 0.008) or self.phase_calls >= 9:
                self._set_phase("release", sim_t)
        elif self.phase == "release":
            tx = self.BASKET[0] + float(np.clip(2.0 * (self.BASKET[0] - hand[0]), -0.03, 0.03))
            ty = self.BASKET[1] + float(np.clip(2.0 * (self.BASKET[1] - hand[1]), -0.03, 0.03))
            tgt = np.array([tx, ty, 0.955])
            grip = 0.08
            if self.phase_calls >= 4:
                self._set_phase("retreat", sim_t)
        elif self.phase == "retreat":
            tgt = np.array([self.BASKET[0], self.BASKET[1], 1.16])
            grip = 0.08
            if self.phase_calls >= 3:
                self._set_phase("done", sim_t)
        else:
            tgt = None
            grip = 0.08
        return tgt, grip


def _chunk_from_env(default=4):
    try:
        return int(os.environ.get("F1D_CHUNK", str(default)))
    except Exception:
        return default


def build_ctr01_ocr_policy(env_index):
    """Factory: C-TR-01 OCR + visual-servo policy (policy_label=ocr_servo)."""
    return VLAAdapter(CTR01OCRModel(chunk=_chunk_from_env(4)), action_kind="joint_abs", max_chunk_actions=256)
