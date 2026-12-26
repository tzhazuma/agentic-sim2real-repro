# -*- coding: utf-8 -*-
"""R2S2R 分级评测基准 (P3) —— MuJoCo 双臂 PiPER 场景 `07_put_block_inside_basket.xml`。

本模块提供:
  * BenchConfig           一次评测条件的全部旋钮（感知随机噪声 / 系统偏差 / 几何标定比例误差 /
                          初始摆放抖动 / 容器摆放偏移 / 观测延迟 / 动态滑动速度）
  * R2S2RBenchEnv         统一的任务评测环境类（reset / observe / move_to / pick_and_place /
                          servo_step / score），策略只依赖它的公开接口
  * run_trial             传入自定义 policy 回调（callable(env, task) -> dict）运行单次试验
  * LEVELS                L0–L3 四级难度档位配置（写进结果 JSON）
  * policy_expert_openloop / policy_expert_hover_reobserve
                          两套内置静态任务专家策略（单次感知开环 vs 悬停二次观测修正）
  * DynamicOpenLoopSlowPlanner / DynamicSlowPlanFastServo
                          动态移动目标任务的两种上层延迟架构（纯开环慢规划 vs 慢规划区域 +
                          底层高频局部视觉伺服）

约定:
  * 桌面 z=0；顶视相机 640x480，桌面上 1 px ≈ 1.2 mm（PX_TO_M）。
  * 观测误差模型: p_obs = (1 + geometry_error_ratio) * (p_true - c0) + c0 + bias + eps
        c0 = (0, 0)（标定原点）；bias 为每 trial 固定方向的系统偏差（大小 bias_magnitude_m）
        eps ~ N(0, (perception_noise_px * PX_TO_M)^2 I)，按 noise_mode 逐次或逐 trial 抽样。
  * 观测延迟: observe(..., latency_ms) 返回 latency 毫秒之前的历史真值再施加观测误差模型；
        latency_ms 取 env.cfg.latency_ms 的默认值。
"""
from __future__ import annotations

import math
import os
import sys
import time
from collections import deque, namedtuple
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import mujoco
import numpy as np

PIPER_LOCAL = r"C:\Users\tzh03\piper_extract_local"
if PIPER_LOCAL not in sys.path:
    sys.path.insert(0, PIPER_LOCAL)
from ik_controller import Q_HOME, DualPiperIK  # noqa: E402

SCENE_DIR = r"C:\Users\tzh03\Downloads\复现结果\PiPER_PiPER数据集建模\导出场景_待确认"
XML_PATH = os.path.join(SCENE_DIR, "07_put_block_inside_basket.xml")

PX_TO_M = 0.0012          # 1 px on table plane ≈ 1.2 mm (scene manifest: 1.21 mm/px)
TICK_SUBSTEPS = 15        # 15 x 2 ms = 0.03 s per control tick (33.3 Hz)
TICK_DT = 0.002 * TICK_SUBSTEPS
HOVER_Z = 0.20            # 与 ik_controller.pick_and_place 默认一致
GRASP_Z = 0.05
DROP_Z = 0.16

BLOCK_NAMES = ("yellow_block", "orange_block")
BASKET_NAME = "white_basket"
# 左臂负责黄块投篮内偏左 (-0.05 m)，右臂负责橙块投篮内偏右 (+0.05 m)
BLOCK_SLOTS = {
    "yellow_block": dict(side="L", place_offset=(-0.05, 0.0)),
    "orange_block": dict(side="R", place_offset=(+0.05, 0.0)),
}
TASK_BLOCKS = {
    "dual": ["yellow_block", "orange_block"],
    "single_yellow": ["yellow_block"],
    "single_orange": ["orange_block"],
}

# 动态任务 (Part 3): 移动目标 — 黄块沿桌面 -x 方向匀速滑向左臂（0.06 m/s），左臂要“抓中”
# 滑动中的物块并投入静止的白篮。抓取后到投放的搬运沿用基线 move_to（IK+关节插值）序列；
# 延迟代价只体现在对运动物块的抓取阶段（track & grasp）。
DYNAMIC_DEFAULT = dict(
    side="L",
    block="yellow_block",
    start_xy=(-0.14, 0.0),       # 篮子左外侧 4.5 cm 处，滑向臂基座方向（远离篮子）
    vel_xy=(-0.06, 0.0),         # m/s，落在 0.05–0.15 m/s 区间
    hover_z=0.13,
    grasp_z=0.05,
    region_radius=0.12,          # 上层慢规划给出的目标区域半径 R (m)
    low_latency_ms=33.3,         # 底层伺服观测延迟（1 tick）
    grasp_hold_s=0.25,           # 夹爪闭合保持时间
    x_fail=-0.335,               # 物块滑出可达区即判失败
    timeout_s=4.5,               # 抓取阶段超时
    place_offset=(-0.05, 0.0),   # 与 07 静态任务左臂的投篮落点一致
    speed_jitter=0.15,           # 每 trial 滑动速度 U(1±0.15) 倍（模拟传送带速度波动）
)


# --------------------------------------------------------------------------- #
# 配置
# --------------------------------------------------------------------------- #
@dataclass
class BenchConfig:
    name: str = "custom"
    perception_noise_px: float = 0.0        # 观测高斯噪声 sigma (px, 桌面平面)
    noise_mode: str = "per_observation"     # per_observation: 每次观测独立重抽; per_trial: 每 trial 一次
    init_jitter_m: float = 0.0              # 两个物块初始 xy 各自 U(-j, +j) 抖动
    geometry_error_ratio: float = 0.0       # 相机反投影/基座标定比例误差: p_obs=(1+r)(p-c0)+c0+...
    bias_magnitude_m: float = 0.0           # 系统偏差幅值，方向每 trial 随机（对块与篮统一施加）
    bias_xy_m: Tuple[float, float] = (0.0, 0.0)   # 显式固定方向的系统偏差（与上面叠加）
    target_container_offset_m: float = 0.0  # 篮子初始位置 U(-o, +o) 偏移
    latency_ms: float = 0.0                 # 默认观测延迟（静态任务下无影响，动态任务用）
    task: str = "dual"                      # dual / single_yellow / single_orange / dynamic
    dynamic: Optional[dict] = None          # 动态任务参数（None 表示静态）

    def to_dict(self) -> dict:
        return asdict(self)


# L0–L3 四级难度（组合所有旋钮；静态任务延迟在无运动场景里不产生代价，动态任务单列）
LEVELS: Dict[str, BenchConfig] = {
    "L0": BenchConfig(name="L0", perception_noise_px=0.0, init_jitter_m=0.005,
                      geometry_error_ratio=0.0, bias_magnitude_m=0.0,
                      target_container_offset_m=0.0, latency_ms=0.0),
    "L1": BenchConfig(name="L1", perception_noise_px=7.0, init_jitter_m=0.010,
                      geometry_error_ratio=0.010, bias_magnitude_m=0.005,
                      target_container_offset_m=0.010, latency_ms=50.0),
    "L2": BenchConfig(name="L2", perception_noise_px=13.0, init_jitter_m=0.020,
                      geometry_error_ratio=0.020, bias_magnitude_m=0.010,
                      target_container_offset_m=0.020, latency_ms=200.0),
    "L3": BenchConfig(name="L3", perception_noise_px=22.0, init_jitter_m=0.030,
                      geometry_error_ratio=0.030, bias_magnitude_m=0.016,
                      target_container_offset_m=0.035, latency_ms=500.0),
}

TrialEvent = namedtuple("TrialEvent", ["t", "pos"])


# --------------------------------------------------------------------------- #
# 环境
# --------------------------------------------------------------------------- #
class R2S2RBenchEnv:
    """统一任务评测环境（单进程 MuJoCo 仿真）。

    公开接口（策略可调用）:
        reset(cfg, seed, task=None)
        observe(names=None, latency_ms=None) -> {name: np.array([x, y])}   # 带噪声/偏差/延迟的感知坐标
        set_gripper(side, open_frac)
        move_to(side, target_xyz, jaw_angle_deg=0.0, grip_open=None, ...) -> (ok, err)  # 开环轨迹插值移动
        pick_and_place(side, pick_xy, place_xy, ...) -> dict
        settle(n_ticks), hold_home(side=None), step_ticks(n_ticks)
        servo_step(side, target_xyz, jaw_angle_deg=0.0, grip_open=None)  # 33Hz 底层 DLS 伺服一步
        tcp_pos(side), sim_time
    仅评测器/诊断使用:
        true_xy(name), true_pos(name), score(task)
    """

    def __init__(self, xml_path: str = XML_PATH):
        self.xml_path = xml_path
        self.m = mujoco.MjModel.from_xml_path(xml_path)
        self.d = mujoco.MjData(self.m)
        self.ik = DualPiperIK(self.m, self.d)
        self.nv = self.m.nv

        # 自由体（blocks + basket）地址
        self.free = {}
        for name in (*BLOCK_NAMES, BASKET_NAME):
            bid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, name)
            jid = self.m.body_jntadr[bid]
            self.free[name] = dict(
                bid=bid, qadr=int(self.m.jnt_qposadr[jid]), dadr=int(self.m.jnt_dofadr[jid]),
                nom_xy=np.array(self.m.qpos0[self.m.jnt_qposadr[jid]:self.m.jnt_qposadr[jid] + 2], dtype=float),
                nom_z=float(self.m.qpos0[self.m.jnt_qposadr[jid] + 2]),
            )
        # 机械臂关节范围 / 执行器 kp
        self.arm_qlo, self.arm_qhi, self.arm_kp = {}, {}, {}
        for side in ("L", "R"):
            p = "L_" if side == "L" else "R_"
            lo, hi = [], []
            for i in range(1, 7):
                jid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, f"{p}joint{i}")
                lo.append(self.m.jnt_range[jid][0]); hi.append(self.m.jnt_range[jid][1])
            self.arm_qlo[side] = np.array(lo); self.arm_qhi[side] = np.array(hi)
            self.arm_kp[side] = np.array([self.m.actuator_gainprm[a][0] for a in self.ik.aid[side][:6]])

        self.cfg: Optional[BenchConfig] = None
        self.task = "dual"
        self.history: deque = deque(maxlen=4000)
        self._max_z: Dict[str, float] = {}
        self._jitter = {n: np.zeros(2) for n in (*BLOCK_NAMES, BASKET_NAME)}
        self._slide_cfg = None       # (block, vxy)
        self._slide_active = False
        self._slide_rest_z = 0.0
        self._bias = np.zeros(2)
        self._sigma_m = 0.0
        self._trial_noise: Dict[str, np.ndarray] = {}
        self._rng_obs = np.random.default_rng(0)
        self.init_pose: Dict[str, np.ndarray] = {}

    # ------------------------------ reset ------------------------------ #
    def reset(self, cfg: BenchConfig, seed: int, task: Optional[str] = None,
              trajectory: Optional[Iterable[Tuple[int, int]]] = None,
              init_pose: Optional[dict] = None) -> dict:
        """重置场景并随机化。trajectory / init_pose 仅用于同一起点配对比较（延迟实验）。"""
        self.cfg = cfg
        self.task = task or cfg.task
        rng_pose = np.random.default_rng(seed * 100003 + 17)
        self._rng_obs = np.random.default_rng(seed * 100003 + 29)

        self.ik.init_home()
        self._slide_cfg = None
        self._slide_active = False

        j = cfg.init_jitter_m
        off = cfg.target_container_offset_m
        self._jitter = {
            "yellow_block": rng_pose.uniform(-j, j, 2) if j > 0 else np.zeros(2),
            "orange_block": rng_pose.uniform(-j, j, 2) if j > 0 else np.zeros(2),
            BASKET_NAME: rng_pose.uniform(-off, off, 2) if off > 0 else np.zeros(2),
        }

        # 动态任务：覆写起始位姿、篮子位置、滑动速度
        dyn = cfg.dynamic
        if dyn is not None:
            dn = {**DYNAMIC_DEFAULT, **(dyn if isinstance(dyn, dict) else {})}
            v = np.array(dn["vel_xy"], dtype=float)
            sj = float(dn.get("speed_jitter", 0.0))
            if sj > 0:
                v = v * rng_pose.uniform(1.0 - sj, 1.0 + sj)
            self._slide_cfg = (dn["block"], v)
            self._jitter[dn["block"]] = np.array(dn["start_xy"], dtype=float) - self.free[dn["block"]]["nom_xy"]
            if dn.get("basket_xy") is not None:
                self._jitter[BASKET_NAME] = np.array(dn["basket_xy"], dtype=float) - self.free[BASKET_NAME]["nom_xy"]
            # 动态任务下不叠加随机抖动/偏移（若用户同时设置，则叠加在上面）
            if j > 0:
                self._jitter[dn["block"]] += rng_pose.uniform(-j, j, 2)
            if off > 0 and dn.get("basket_xy") is None:
                self._jitter[BASKET_NAME] += rng_pose.uniform(-off, off, 2)
        elif init_pose is not None:
            for n, xy in init_pose.items():
                self._jitter[n] = np.array(xy, dtype=float) - self.free[n]["nom_xy"]

        # 写入自由体 qpos
        for name, f in self.free.items():
            xy = f["nom_xy"] + self._jitter[name]
            z = f["nom_z"] + 0.0005
            self.d.qpos[f["qadr"]:f["qadr"] + 2] = xy
            self.d.qpos[f["qadr"] + 2] = z
            self.d.qpos[f["qadr"] + 3:f["qadr"] + 7] = [1.0, 0.0, 0.0, 0.0]
        self.d.qvel[:] = 0.0
        self.d.xfrc_applied[:] = 0.0
        mujoco.mj_forward(self.m, self.d)
        self._advance(TICK_SUBSTEPS)   # 让物体落稳在桌面
        if self._slide_cfg is not None:
            name, _ = self._slide_cfg
            self._slide_rest_z = self.free[name]["nom_z"] + 0.0005
            self._slide_active = True

        # 每 trial 固定系统偏差（方向随机）
        self._bias = np.array(cfg.bias_xy_m, dtype=float)
        if cfg.bias_magnitude_m > 0:
            th = rng_pose.uniform(0.0, 2.0 * np.pi)
            self._bias = self._bias + cfg.bias_magnitude_m * np.array([math.cos(th), math.sin(th)])

        # 观测噪声表（per_trial 模式预抽一次）
        sigma_m = cfg.perception_noise_px * PX_TO_M
        self._sigma_m = sigma_m
        self._trial_noise = {}
        if cfg.noise_mode == "per_trial":
            for n in (*BLOCK_NAMES, BASKET_NAME):
                self._trial_noise[n] = self._rng_obs.normal(0.0, sigma_m, 2) if sigma_m > 0 else np.zeros(2)

        # 记录初始真值 & 历史
        self.init_pose = {n: self.true_pos(n) for n in self.free}
        self._max_z = {n: float(self.init_pose[n][2]) for n in self.free}
        self.history.clear()
        self.history.append(self._snapshot())
        return {"init_pose": {k: v.copy() for k, v in self.init_pose.items()},
                "bias_xy_m": self._bias.copy()}

    # ------------------------------ 感知 ------------------------------ #
    def observe(self, names: Optional[Sequence[str]] = None,
                latency_ms: Optional[float] = None) -> Dict[str, np.ndarray]:
        names = list(names) if names is not None else [*BLOCK_NAMES, BASKET_NAME]
        lat = self.cfg.latency_ms if latency_ms is None else float(latency_ms)
        if lat > 0:
            tq = float(self.d.time) - lat / 1000.0
            snap = self.history[0]
            for ev in reversed(self.history):
                if ev.t <= tq + 1e-9:
                    snap = ev
                    break
        else:
            snap = self.history[-1]
        out = {}
        r = self.cfg.geometry_error_ratio
        for n in names:
            p_true = snap.pos[n]
            p = (1.0 + r) * p_true + self._bias
            if self._sigma_m > 0:
                if self.cfg.noise_mode == "per_trial":
                    p = p + self._trial_noise[n]
                else:
                    p = p + self._rng_obs.normal(0.0, self._sigma_m, 2)
            out[n] = p
        return out

    def true_pos(self, name: str) -> np.ndarray:
        f = self.free[name]
        return self.d.qpos[f["qadr"]:f["qadr"] + 3].copy()

    def true_xy(self, name: str) -> np.ndarray:
        return self.true_pos(name)[:2]

    def _snapshot(self) -> TrialEvent:
        return TrialEvent(t=float(self.d.time),
                          pos={n: self.true_pos(n)[:2].copy() for n in self.free})

    # ------------------------------ 步进 ------------------------------ #
    @property
    def sim_time(self) -> float:
        return float(self.d.time)

    def _advance(self, substeps: int = TICK_SUBSTEPS):
        m, d = self.m, self.d
        if self._slide_cfg is not None and self._slide_active:
            name, v = self._slide_cfg
            f = self.free[name]
            q0, v0 = f["qadr"], f["dadr"]
            dt = m.opt.timestep
            rest_z = self._slide_rest_z
            for _ in range(substeps):
                # 运动学传送带：每子步推进 qpos，不叠加 qvel 积分（避免双倍速度）
                d.qpos[q0] += v[0] * dt
                d.qpos[q0 + 1] += v[1] * dt
                d.qpos[q0 + 2] = rest_z
                d.qpos[q0 + 3:q0 + 7] = [1.0, 0.0, 0.0, 0.0]
                d.qvel[v0:v0 + 6] = 0.0
                mujoco.mj_step(m, d)
        else:
            for _ in range(substeps):
                mujoco.mj_step(m, d)

    def step_ticks(self, n_ticks: int = 1, substeps: int = TICK_SUBSTEPS):
        for _ in range(n_ticks):
            self._advance(substeps)
            self.history.append(self._snapshot())
            for n in BLOCK_NAMES:
                z = float(self.d.qpos[self.free[n]["qadr"] + 2])
                if z > self._max_z.get(n, 0.0):
                    self._max_z[n] = z

    # ------------------------------ 控制原语 ------------------------------ #
    def set_gripper(self, side: str, open_frac: float):
        self.ik.set_gripper(side, open_frac)
        # 动态任务：夹爪开始闭合时，把物块从“传送带”释放为物理自由体
        if self._slide_cfg is not None and self._slide_active and open_frac < 0.5:
            name, v = self._slide_cfg
            self._slide_active = False
            f = self.free[name]
            self.d.qvel[f["dadr"]:f["dadr"] + 2] = v

    def move_to(self, side: str, target_pos: Sequence[float], jaw_angle_deg: float = 0.0,
                grip_open: Optional[float] = None, tol: float = 0.01, substeps: int = TICK_SUBSTEPS):
        """与 DualPiperIK.move_to 完全同轨迹：IK 求关节目标 + 3.5°/tick 关节插值 + 8 tick 停留。"""
        if grip_open is not None:
            self.set_gripper(side, grip_open)
        q_goal, _, _ = self.ik.solve_ik(side, target_pos, jaw_angle_deg)
        q_start = np.array([self.d.qpos[a] for a in self.ik.qadr[side][:6]])
        max_dj = float(np.max(np.abs(q_goal - q_start)))
        n_interp = max(8, int(math.ceil(math.degrees(max_dj) / 3.5)))
        for k in range(1, n_interp + 1):
            alpha = k / n_interp
            qk = q_start * (1 - alpha) + q_goal * alpha
            for i in range(6):
                self.d.ctrl[self.ik.aid[side][i]] = qk[i]
            self.step_ticks(1, substeps)
        self.step_ticks(8, substeps)
        p_err = float(np.linalg.norm(np.array(target_pos) - self.d.site_xpos[self.ik.sid[side]]))
        return p_err < tol, p_err

    def settle(self, n_ticks: int = 20):
        self.step_ticks(n_ticks)

    def hold_home(self, side: Optional[str] = None):
        for s in ([side] if side else ["L", "R"]):
            for i in range(6):
                self.d.ctrl[self.ik.aid[s][i]] = Q_HOME[s][i]
            self.set_gripper(s, 1.0)
        self.step_ticks(20, 15)

    def pick_and_place(self, side: str, pick_xy: Sequence[float], place_xy: Sequence[float],
                       grasp_z: float = GRASP_Z, drop_z: float = DROP_Z,
                       jaw_angle_deg: float = 0.0, hover_z: float = HOVER_Z) -> dict:
        """与 DualPiperIK.pick_and_place 相同的部长机械臂抓放序列（专家基线策略的动作原语）。"""
        px, py = pick_xy
        tx, ty = place_xy
        _, e1 = self.move_to(side, [px, py, hover_z], jaw_angle_deg, grip_open=1.0)
        _, e2 = self.move_to(side, [px, py, grasp_z], jaw_angle_deg, grip_open=1.0)
        self.set_gripper(side, 0.0)
        self.settle(18)
        self.move_to(side, [px, py, hover_z], jaw_angle_deg)
        self.move_to(side, [tx, ty, hover_z], jaw_angle_deg)
        self.move_to(side, [tx, ty, drop_z], jaw_angle_deg)
        self.set_gripper(side, 1.0)
        self.settle(15)
        self.move_to(side, [tx, ty, 0.22], jaw_angle_deg)
        self.hold_home(side)
        return {"hover_err_m": round(e1, 4), "grasp_err_m": round(e2, 4),
                "sim_time_s": round(float(self.d.time), 2)}

    def tcp_pos(self, side: str) -> np.ndarray:
        return self.d.site_xpos[self.ik.sid[side]].copy()

    def servo_step(self, side: str, target_xyz: Sequence[float], jaw_angle_deg: float = 0.0,
                   grip_open: Optional[float] = None, kp: float = 0.8, boost: float = 3.0,
                   w_rot: float = 0.35, lam: float = 0.04, max_dq: float = 0.10):
        """33 Hz 底层阻尼最小二乘（DLS）位置/姿态伺服一步（不推进时间，由调用者 step_ticks）。

        带重力/科氏前馈（qfrc_bias/kp）与执行器滞后补偿 boost，任务空间跟踪残差 ~1 mm。
        """
        if grip_open is not None:
            self.set_gripper(side, grip_open)
        m, d = self.m, self.d
        sid = self.ik.sid[side]
        dadr = self.ik.dadr[side][:6]
        aids = self.ik.aid[side][:6]
        phi = math.radians(jaw_angle_deg)
        cy = np.array([math.cos(phi), math.sin(phi), 0.0])
        cz = np.array([0.0, 0.0, -1.0])
        R_des = np.column_stack([np.cross(cy, cz), cy, cz])
        target = np.asarray(target_xyz, dtype=float)
        ep = target - d.site_xpos[sid]
        Rc = d.site_xmat[sid].reshape(3, 3)
        Re = R_des @ Rc.T
        c = min(1.0, max(-1.0, (float(np.trace(Re)) - 1.0) / 2.0))
        ang = math.acos(c)
        if ang < 1e-6:
            er = np.zeros(3)
        else:
            er = np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]]) \
                / (2.0 * math.sin(ang) + 1e-9) * ang
        e = np.concatenate([ep, w_rot * er])
        jacp = np.zeros((3, self.nv)); jacr = np.zeros((3, self.nv))
        mujoco.mj_jacSite(m, d, jacp, jacr, sid)
        J = np.vstack([jacp[:, dadr], w_rot * jacr[:, dadr]])
        dq = J.T @ np.linalg.solve(J @ J.T + lam * lam * np.eye(6), e) * kp
        dq = np.clip(dq * boost, -max_dq, max_dq)
        tau = d.qfrc_bias[dadr].copy()
        d.ctrl[aids] = np.clip(d.qpos[dadr] + dq + tau / self.arm_kp[side],
                               self.arm_qlo[side], self.arm_qhi[side])
        return float(np.linalg.norm(ep))

    # ------------------------------ 评分 ------------------------------ #
    def block_in_basket(self, block: str) -> bool:
        """物块是否位于篮内（按真实位姿判定：中心在篮内区且高度低于篮沿以下）。"""
        p = self.true_pos(block)
        b = self.true_pos(BASKET_NAME)
        dx, dy = p[0] - b[0], p[1] - b[1]
        # 篮内宽 0.325 x 深 0.385，壁厚 5 mm；留出物块自身半宽的余量
        return bool(abs(dx) < 0.135 and abs(dy) < 0.160 and p[2] < 0.115)

    def score(self, task: Optional[str] = None) -> dict:
        task = task or self.task
        if task == "dynamic":
            targets = [self._slide_cfg[0] if self._slide_cfg else "yellow_block"]
        else:
            targets = TASK_BLOCKS["dual"] if task == "dual" else TASK_BLOCKS[task]
        in_basket = {n: self.block_in_basket(n) for n in BLOCK_NAMES}
        lifted = {n: bool(self._max_z.get(n, 0.0) > self.init_pose[n][2] + 0.06) for n in BLOCK_NAMES}
        disp = {n: float(np.linalg.norm(self.true_xy(n) - self.init_pose[n][:2])) for n in BLOCK_NAMES}
        basket_disp = float(np.linalg.norm(self.true_xy(BASKET_NAME) - self.init_pose[BASKET_NAME][:2]))
        non_targets = [n for n in BLOCK_NAMES if n not in targets]
        res = {
            "targets": targets,
            "in_basket": {n: in_basket[n] for n in BLOCK_NAMES},
            "lifted": {n: lifted[n] for n in BLOCK_NAMES},
            "disp_m": {n: round(disp[n], 4) for n in BLOCK_NAMES},
            "basket_disp_m": round(basket_disp, 4),
            "block_final_xy": {n: [round(float(v), 4) for v in self.true_xy(n)] for n in BLOCK_NAMES},
            "block_final_z": {n: round(float(self.true_pos(n)[2]), 4) for n in BLOCK_NAMES},
            "success": bool(all(in_basket[n] for n in targets)),
            "single_block_in_basket_rate": float(np.mean([in_basket[n] for n in targets])),
            "dropped": bool(any(lifted[n] and not in_basket[n] for n in targets)),
            "knocked_basket": bool(basket_disp > 0.015),
            "moved_non_target_block": bool(any(disp[n] > 0.015 for n in non_targets)),
            "pushed_target_block": bool(any((not lifted[n]) and disp[n] > 0.02 and not in_basket[n]
                                            for n in targets)),
        }
        res["disturbance"] = bool(res["knocked_basket"] or res["moved_non_target_block"]
                                  or res["pushed_target_block"])
        return res


# --------------------------------------------------------------------------- #
# 试验运行器
# --------------------------------------------------------------------------- #
def run_trial(env: R2S2RBenchEnv, cfg: BenchConfig, seed: int, policy: Callable,
              task: Optional[str] = None, **reset_kwargs) -> dict:
    """运行单次试验。policy 为回调 callable(env, task) -> dict（或带 .run 的对象）。"""
    t0 = time.time()
    env.reset(cfg, seed, task, **reset_kwargs)
    policy_fn = policy if callable(policy) else policy.run
    info = policy_fn(env, task or cfg.task) or {}
    res = env.score(task or cfg.task)
    name = getattr(policy, "name", getattr(policy, "__name__", "custom_policy"))
    res.update({
        "seed": int(seed), "config": cfg.name, "policy": name,
        "task": task or cfg.task, "wall_time_s": round(time.time() - t0, 3),
        "sim_time_s": round(float(env.sim_time), 3),
        "final_bias_xy_m": [round(float(v), 5) for v in env._bias],
        "policy_info": info,
    })
    return res


def summarize(trials: Sequence[dict]) -> dict:
    n = len(trials)
    if n == 0:
        return {"n": 0}
    def rate(key): return float(sum(bool(t.get(key)) for t in trials) / n)
    return {
        "n": n,
        "dual_success_rate": rate("success"),
        "single_block_in_basket_rate": float(np.mean([t["single_block_in_basket_rate"] for t in trials])),
        "dropped_rate": rate("dropped"),
        "disturbance_rate": rate("disturbance"),
        "knocked_basket_rate": rate("knocked_basket"),
        "pushed_target_block_rate": rate("pushed_target_block"),
        "mean_sim_time_s": round(float(np.mean([t["sim_time_s"] for t in trials])), 3),
        "mean_wall_time_s": round(float(np.mean([t["wall_time_s"] for t in trials])), 3),
        "success": [bool(t["success"]) for t in trials],
        "seeds": [int(t["seed"]) for t in trials],
    }


# --------------------------------------------------------------------------- #
# 内置策略（静态任务 07: 双臂顺序把黄块/橙块投入白篮）
# --------------------------------------------------------------------------- #
def _slots_for_task(task: str):
    if task == "dual":
        return ["yellow_block", "orange_block"]
    if task == "single_yellow":
        return ["yellow_block"]
    if task == "single_orange":
        return ["orange_block"]
    if task == "dynamic":
        return ["yellow_block"]
    raise ValueError(f"unknown task {task}")


def policy_expert_openloop(env: R2S2RBenchEnv, task: str = "dual") -> dict:
    """专家基线：任务开始时对全部物体做一次感知，之后开环执行 pick_and_place（双臂顺序）。"""
    obs = env.observe()
    basket = obs[BASKET_NAME]
    for block in _slots_for_task(task):
        slot = BLOCK_SLOTS[block]
        pick = obs[block]
        place = basket + np.array(slot["place_offset"])
        env.pick_and_place(slot["side"], pick, place)
    return {"nr_observations": 1, "obs_blocks": {k: [round(float(x), 5) for x in v] for k, v in obs.items()}}


policy_expert_openloop.name = "expert_openloop"


def policy_expert_hover_reobserve(env: R2S2RBenchEnv, task: str = "dual") -> dict:
    """鲁棒对照：同样一次初始感知，但在悬停于物块/篮子正上方后各做一次二次观测并均值融合。"""
    obs = env.observe()
    basket1 = obs[BASKET_NAME]
    n_obs = 1
    for block in _slots_for_task(task):
        slot = BLOCK_SLOTS[block]
        side = slot["side"]
        off = np.array(slot["place_offset"])
        p1 = obs[block]
        # 1) 悬停到 (首次观测的) 物块上方 -> 二次观测修正
        env.move_to(side, [p1[0], p1[1], HOVER_Z], 0.0, grip_open=1.0)
        p2 = env.observe([block])[block]; n_obs += 1
        p = 0.5 * (p1 + p2)
        # 2) 下降抓取 -> 抬起
        env.set_gripper(side, 1.0)
        env.move_to(side, [p[0], p[1], GRASP_Z], 0.0, grip_open=1.0)
        env.set_gripper(side, 0.0)
        env.settle(18)
        env.move_to(side, [p[0], p[1], HOVER_Z], 0.0)
        # 3) 移动到篮子悬停位 -> 二次观测篮子 -> 均值融合 -> 投放
        b1 = basket1 + off
        env.move_to(side, [b1[0], b1[1], HOVER_Z], 0.0)
        b2 = env.observe([BASKET_NAME])[BASKET_NAME] + off; n_obs += 1
        b = 0.5 * (b1 + b2)
        env.move_to(side, [b[0], b[1], DROP_Z], 0.0)
        env.set_gripper(side, 1.0)
        env.settle(15)
        env.move_to(side, [b[0], b[1], 0.22], 0.0)
        env.hold_home(side)
    return {"nr_observations": n_obs}


policy_expert_hover_reobserve.name = "expert_hover_reobserve"


# --------------------------------------------------------------------------- #
# 动态任务策略：慢上层 + 快底层 vs 纯开环慢规划
# --------------------------------------------------------------------------- #
def _dyn_cfg(dyn: Optional[dict]) -> dict:
    return {**DYNAMIC_DEFAULT, **(dyn or {})}


def _dynamic_deliver(env: R2S2RBenchEnv, dn: dict):
    """抓中后的搬运/投放阶段：沿用静态专家基线已验证的 move_to(IK+关节插值) 序列。

    篮子静止且动态任务噪声为 0，此阶段不引入延迟差异；延迟代价集中在“抓中移动目标”。
    """
    side = dn["side"]
    bc = env.observe([BASKET_NAME])[BASKET_NAME] + np.array(dn["place_offset"])
    tcp = env.tcp_pos(side)
    env.move_to(side, [tcp[0], tcp[1], HOVER_Z])          # 抬起
    env.move_to(side, [bc[0], bc[1], HOVER_Z])            # 移至篮上方（07 左臂投篮位）
    env.move_to(side, [bc[0], bc[1], DROP_Z])             # 下降至投放高度
    env.set_gripper(side, 1.0)                             # 松爪
    env.settle(15)
    env.move_to(side, [bc[0], bc[1], 0.22])               # 抬离
    env.hold_home(side)


class DynamicOpenLoopSlowPlanner:
    """架构 (a) 纯开环慢规划。

    上层每 T_plan 秒“思考”一次，且思考产出的观测本身已延迟 T_plan（大模型推理耗时）：
    t 时刻发出的目标点 = 物块在 t - T_plan 时的位置。两次思考之间底层按旧目标盲走
    （不知道物块继续运动）；悬停→下降→闭合→抓取 的阶段切换也只在思考时刻发生。
    """

    def __init__(self, T_plan: float, dyn: Optional[dict] = None):
        self.T_plan = float(T_plan)
        self.dyn = _dyn_cfg(dyn)
        self.name = f"openloop_slow_T{T_plan:g}"

    def __call__(self, env: R2S2RBenchEnv, task: str = "dynamic") -> dict:
        dn = self.dyn
        side, block = dn["side"], dn["block"]
        period = max(1, int(round(self.T_plan / TICK_DT)))
        stage = "HOVER"
        tgt = None
        grip = 1.0
        tick = 0
        t_start = env.sim_time
        clipped_ticks = 0
        while env.sim_time - t_start < dn["timeout_s"] and stage not in ("CLOSE", "FAIL"):
            if env.true_xy(block)[0] < dn["x_fail"]:
                stage = "FAIL"
                break
            # 上层首次“思考”耗时 T_plan：第一份规划在 t = T_plan 才给出（对 t=0 的观测）
            if tick >= period and (tick - period) % period == 0:
                obs = env.observe([block], latency_ms=self.T_plan * 1000.0)
                blk = obs[block]
                tcp = env.tcp_pos(side)
                if stage == "HOVER":
                    tgt = np.array([blk[0], blk[1], dn["hover_z"]])
                    if np.linalg.norm(tcp - tgt) < 0.025:
                        stage = "DESCEND"
                elif stage == "DESCEND":
                    tgt = np.array([blk[0], blk[1], dn["grasp_z"]])
                    if abs(tcp[2] - dn["grasp_z"]) < 0.012 and np.linalg.norm(tcp[:2] - tgt[:2]) < 0.02:
                        stage = "CLOSE"
                        grip = 0.0
                        env.set_gripper(side, 0.0)
            if tgt is not None:
                env.servo_step(side, tgt, grip_open=grip)
            env.step_ticks(1)
            tick += 1

        grasped = stage == "CLOSE"
        if grasped:
            # 闭合期间保持原位（盲保持）；随后夹爪已夹住/夹空，进入公共搬运阶段
            for _ in range(max(1, int(round(dn["grasp_hold_s"] / TICK_DT)))):
                env.servo_step(side, tgt, grip_open=grip)
                env.step_ticks(1)
            _dynamic_deliver(env, dn)
        return {"T_plan": self.T_plan, "stage": stage, "arch": "openloop_slow",
                "clipped_frac": round(clipped_ticks / max(1, tick), 3)}


class DynamicSlowPlanFastServo:
    """架构 (b) 上层慢规划给目标区域 + 底层高频（33 Hz）局部视觉伺服修正。

    * 上层（每 T_plan 秒，观测延迟 T_plan）：只输出物块“目标区域”中心 c（VLM 粗定位）。
    * 底层规则引擎/快解码器（每 tick，观测延迟 low_latency_ms = 1 tick）取最新物块坐标
      p_fresh，伺服目标 = c + clip(p_fresh - c, ±region_radius)。只要物块漂移不超过区域半径 R，
      底层完全跟踪；漂出后伺服被钳在区域边界而落后。阶段切换全部由底层规则完成。
    * 物块以速度 v 滑动、上层观测平均陈旧 1.5 T_plan ⇒ 可容忍延迟阈值 T* ≈ R / (1.5 v)。
    """

    def __init__(self, T_plan: float, dyn: Optional[dict] = None):
        self.T_plan = float(T_plan)
        self.dyn = _dyn_cfg(dyn)
        self.name = f"slowplan_fastservo_T{T_plan:g}"

    def __call__(self, env: R2S2RBenchEnv, task: str = "dynamic") -> dict:
        dn = self.dyn
        side, block = dn["side"], dn["block"]
        R = float(dn["region_radius"])
        period = max(1, int(round(self.T_plan / TICK_DT)))
        region_blk = None
        stage = "HOVER"
        grip = 1.0
        tick = 0
        clipped_ticks = 0
        t_start = env.sim_time
        while env.sim_time - t_start < dn["timeout_s"] and stage not in ("CLOSE", "FAIL"):
            if env.true_xy(block)[0] < dn["x_fail"]:
                stage = "FAIL"
                break
            # 上层首次“思考”耗时 T_plan：第一份区域在 t = T_plan 才给出；等待期间底层原地保持
            if tick >= period and (tick - period) % period == 0:
                region_blk = env.observe([block], latency_ms=self.T_plan * 1000.0)[block].copy()
            if region_blk is None:
                env.servo_step(side, env.tcp_pos(side), grip_open=grip)
                env.step_ticks(1)
                tick += 1
                continue
            p_fresh = env.observe([block], latency_ms=dn["low_latency_ms"])[block]
            tgt_blk = region_blk + np.clip(p_fresh - region_blk, -R, R)
            if np.linalg.norm(tgt_blk - p_fresh) > 0.004:
                clipped_ticks += 1
            tcp = env.tcp_pos(side)
            if stage == "HOVER":
                tgt = np.array([tgt_blk[0], tgt_blk[1], dn["hover_z"]])
                if np.linalg.norm(tcp - tgt) < 0.02:
                    stage = "DESCEND"
            elif stage == "DESCEND":
                tgt = np.array([tgt_blk[0], tgt_blk[1], dn["grasp_z"]])
                if abs(tcp[2] - dn["grasp_z"]) < 0.012 and np.linalg.norm(tcp[:2] - tgt[:2]) < 0.015:
                    stage = "CLOSE"
                    grip = 0.0
                    env.set_gripper(side, 0.0)
            env.servo_step(side, tgt, grip_open=grip)
            env.step_ticks(1)
            tick += 1

        grasped = stage == "CLOSE"
        if grasped:
            # 闭合期间底层伺服继续跟踪滑动中的物块（这是架构 b 相对 a 的关键差异）
            hold_ticks = max(1, int(round(dn["grasp_hold_s"] / TICK_DT)))
            for _ in range(hold_ticks):
                p_fresh = env.observe([block], latency_ms=dn["low_latency_ms"])[block]
                tgt_blk = region_blk + np.clip(p_fresh - region_blk, -R, R)
                tgt = np.array([tgt_blk[0], tgt_blk[1], dn["grasp_z"]])
                env.servo_step(side, tgt, grip_open=grip)
                env.step_ticks(1)
            _dynamic_deliver(env, dn)
        return {"T_plan": self.T_plan, "stage": stage, "arch": "slowplan_fastservo",
                "clipped_frac": round(clipped_ticks / max(1, tick), 3)}
