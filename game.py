"""Cup pong game engine: arm motions, cup setup from the stack, throws, referee, scoring.

The arms are driven kinematically along smooth planned joint trajectories (IK + minimum-jerk
timing), so their motion is exact and smooth. The ball and cups are real MuJoCo free bodies:
once the ball is released with its planned launch velocity, flight (gravity + air drag),
bounces, rim-outs, sinks and knocked-over cups are all physics.
"""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from scene import (BALL_R, CUP_R, BASE_X, BASE_Z, CUP_H, N_CUPS, SIDE, STACK_DZ, TH, TL, build_model, cup_r,
                   rack_spots, stack_pos, tray_pos)

G = np.array([0.0, 0.0, -9.81])
K_DRAG = 0.1415 * (BALL_R / 0.020) ** 2   # 1/m: measured 0.1415 for a 40 mm ball; drag scales with area
SKILL = {"pro": 0.06, "club": 0.14, "rookie": 0.28}   # launch velocity noise (m/s, per axis)
DOWN = np.array([0.0, 0.0, -1.0])
GRIP_Z = CUP_H - 0.016              # where the fingers pinch the cup wall
ELEV = np.radians(52)               # launch elevation
HEAT_GAIN, HEAT_YAW = 0.004, np.radians(0.1)   # per throw of accumulated servo heat
LEARN_RATE = 0.3                    # fraction of each throw's error corrected on the next throw
CTRL = 10                           # control tick every 10 physics steps (100 Hz)


def other(side):
    return "blue" if side == "red" else "red"


def minjerk(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * u * (10 - 15 * u + 6 * u * u)


def mat2quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).ravel())
    return q


def quat2mat(q):
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(q, float))
    return R.reshape(3, 3)


def slerp(q0, q1, u):
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    dot = float(np.dot(q0, q1))
    if dot < 0:
        q1, dot = -q1, -dot
    if dot > 0.9995:
        q = q0 + u * (q1 - q0)
        return q / np.linalg.norm(q)
    th = np.arccos(dot)
    return (np.sin((1 - u) * th) * q0 + np.sin(u * th) * q1) / np.sin(th)


# --------------------------------------------------------------------------- ball flight model

def aim(p0, target, elev=ELEV):  # noqa: C901
    """Launch velocity from p0 (fixed elevation) whose drag-aware flight passes through target
    (x, y, z) on the way down. Shooting search over launch speed, vectorised."""
    d = target[:2] - p0[:2]
    dist = float(np.linalg.norm(d))
    u = d / dist
    sp = np.linspace(2.0, 9.0, 141)
    v = np.stack([u[0] * np.cos(elev) * sp, u[1] * np.cos(elev) * sp, np.sin(elev) * sp], 1)
    p = np.tile(p0, (len(sp), 1)).astype(float)
    reach = np.full(len(sp), np.nan)
    dt = 0.002
    for _ in range(1500):
        v = v + (G - K_DRAG * np.linalg.norm(v, axis=1, keepdims=True) * v) * dt
        pn = p + v * dt
        cross = np.isnan(reach) & (p[:, 2] >= target[2]) & (pn[:, 2] < target[2]) & (v[:, 2] < 0)
        if cross.any():
            f = (p[cross, 2] - target[2]) / (p[cross, 2] - pn[cross, 2])
            ph = p[cross, :2] + f[:, None] * (pn[cross, :2] - p[cross, :2])
            reach[cross] = (ph - p0[:2]) @ u
        p = pn
        if not np.isnan(reach).any():
            break
    ok = ~np.isnan(reach)
    s = np.interp(dist, reach[ok], sp[ok])          # reach grows with speed in this range
    return np.array([u[0] * np.cos(elev) * s, u[1] * np.cos(elev) * s, np.sin(elev) * s])


# --------------------------------------------------------------------------- arm

class Arm:
    def __init__(self, g: "Game", name: str):
        m = g.m
        self.g, self.name, self.s = g, name, SIDE[name]
        jids = [m.joint(f"{name}_joint{i}").id for i in range(1, 8)]
        self.jq = np.array([m.jnt_qposadr[j] for j in jids])
        self.jd = np.array([m.jnt_dofadr[j] for j in jids])
        fids = [m.joint(f"{name}_finger_joint{i}").id for i in (1, 2)]
        self.fq = np.array([m.jnt_qposadr[j] for j in fids])
        self.fd = np.array([m.jnt_dofadr[j] for j in fids])
        self.lo, self.hi = m.jnt_range[jids, 0] + 0.02, m.jnt_range[jids, 1] - 0.02
        self.site = m.site(f"{name}_grip").id
        self.kd = mujoco.MjData(m)
        self.jp, self.jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        self.base = np.array([self.s * BASE_X, 0.0, BASE_Z])
        self.home = np.array([0.0, -0.45, 0.0, -2.35, 0.0, 1.95, 0.785])
        self.q, self.f = self.home.copy(), 0.04
        self.seg = None           # (t0, T, Q[n,7])  joint path, min-jerk timed
        self.fseg = None          # (t0, T, f0, f1)
        self.u = 1.0              # progress of the current segment
        self.home_pose = self.fk(self.home)
        self.frozen = False

    # ----- kinematics
    def fk(self, q):
        kd = self.kd
        kd.qpos[self.jq] = q
        mujoco.mj_kinematics(self.g.m, kd)
        return kd.site_xpos[self.site].copy(), kd.site_xmat[self.site].reshape(3, 3).copy()

    def ik(self, pos, zdir, ydir=None, q0=None, iters=80, flip=True):
        m, kd = self.g.m, self.kd
        q = (self.q if q0 is None else q0).copy()
        zdir = zdir / np.linalg.norm(zdir)
        if ydir is not None:
            ydir = ydir - np.dot(ydir, zdir) * zdir
            ydir /= np.linalg.norm(ydir)
            if flip:   # the gripper is symmetric: pick the closer of +/- ydir
                _, R = self.fk(q)
                if np.dot(R[:, 1], ydir) < 0:
                    ydir = -ydir
        err = 1.0
        for _ in range(iters):
            p, R = self.fk(q)
            ep = pos - p
            er = np.cross(R[:, 2], zdir)
            if ydir is not None:
                er = er + np.cross(R[:, 1], ydir)
            err = float(np.linalg.norm(ep))
            if err < 1e-3 and np.linalg.norm(er) < 0.02:
                break
            mujoco.mj_comPos(m, kd)
            mujoco.mj_jacSite(m, kd, self.jp, self.jr, self.site)
            J = np.vstack([self.jp[:, self.jd], 0.4 * self.jr[:, self.jd]])
            e = np.concatenate([ep, 0.4 * er])
            JJ = J @ J.T + 1e-3 * np.eye(6)
            dq = J.T @ np.linalg.solve(JJ, e)
            N = np.eye(7) - J.T @ np.linalg.solve(JJ, J)
            dq += N @ (0.08 * (self.home - q))
            dq *= min(1.0, 0.3 / max(float(np.abs(dq).max()), 1e-9))
            q = np.clip(q + dq, self.lo, self.hi)
        return q, err

    def grip_pose(self):
        d = self.g.d
        return d.site_xpos[self.site].copy(), d.site_xmat[self.site].reshape(3, 3).copy()

    # ----- trajectory playback (called every physics step)
    def apply(self, t):
        d = self.g.d
        if self.seg is not None:
            t0, T, Q = self.seg
            self.u = float(minjerk((t - t0) / T))
            x = self.u * (len(Q) - 1)
            i = min(int(x), len(Q) - 2)
            self.q = Q[i] + (x - i) * (Q[i + 1] - Q[i])
            if t >= t0 + T:
                self.seg = None
        if self.fseg is not None:
            t0, T, f0, f1 = self.fseg
            self.f = f0 + (f1 - f0) * float(minjerk((t - t0) / T))
            if t >= t0 + T:
                self.fseg = None
        d.qpos[self.jq] = self.q
        d.qvel[self.jd] = 0
        d.qpos[self.fq] = self.f
        d.qvel[self.fd] = 0

    # ----- motion primitives (generators, advanced at 100 Hz)
    def wait_seg(self):
        while self.seg is not None or self.fseg is not None:
            yield

    def go_q(self, q1, T=None, speed=1.0):
        if T is None:
            T = float(np.clip(np.abs(q1 - self.q).max() / 2.2 + 0.25, 0.35, 1.3)) / speed
        self.seg, self.u = (self.g.t, T, np.array([self.q.copy(), q1])), 0.0
        yield from self.wait_seg()

    def go(self, pos, zdir=DOWN, ydir=None, T=None, flip=True, speed=1.0):
        q1, _ = self.ik(pos, zdir, ydir, flip=flip)
        yield from self.go_q(q1, T, speed)

    def path(self, pts, zdirs, ydir, T):
        Q, q = [], self.q.copy()
        for p, z in zip(pts, zdirs):
            q, _ = self.ik(p, z, ydir, q0=q, iters=40, flip=False)
            Q.append(q)
        self.seg, self.u = (self.g.t, T, np.array([self.q.copy()] + Q)), 0.0

    def grip(self, w, T=0.22):
        self.fseg = (self.g.t, T, self.f, w)
        yield from self.wait_seg()


@dataclass
class Held:
    body: int
    p0: np.ndarray       # pose relative to the grip site at grasp time
    q0: np.ndarray
    p1: np.ndarray       # pose relative to the grip site when carried upright
    q1: np.ndarray
    t0: float
    T: float = 0.7


# --------------------------------------------------------------------------- game

class Game:
    def __init__(self, seed=0, skill=None, sabotage="none", instant_rack=False):
        self.m = build_model()
        self.d = mujoco.MjData(self.m)
        m = self.m
        self.rng = np.random.default_rng(seed)
        self.skill = dict(skill or {"red": "pro", "blue": "pro"})
        self.sabotage = sabotage
        self.arms = {s: Arm(self, s) for s in SIDE}
        self.cups = {s: [m.body(f"{s}_cup{i}").id for i in range(N_CUPS)] for s in SIDE}
        self.cup_owner = {b: s for s in SIDE for b in self.cups[s]}
        self.cup_geoms = {}
        for b in self.cup_owner:
            for g in range(m.body_geomadr[b], m.body_geomadr[b] + m.body_geomnum[b]):
                self.cup_geoms[g] = b
        self.qadr = {b: m.jnt_qposadr[m.body_jntadr[b]] for b in self.cup_owner}
        self.dadr = {b: m.jnt_dofadr[m.body_jntadr[b]] for b in self.cup_owner}
        self.ball = m.body("ball").id
        self.ball_geom = m.geom("ball_geom").id
        self.qadr[self.ball] = m.jnt_qposadr[m.body_jntadr[self.ball]]
        self.dadr[self.ball] = m.jnt_dofadr[m.body_jntadr[self.ball]]
        self.spots = {s: rack_spots(s) for s in SIDE}
        # cup state: "stack" | "table" | "held" | "gone"
        self.state = {b: "stack" for b in self.cup_owner}
        self.stack = {s: list(self.cups[s]) for s in SIDE}
        self.parked = {}            # body -> (pos, quat): pinned every step
        self.held = {}              # side -> Held
        self.settle = {}            # body -> (p0, q0, p1, q1, t0, T, park): soft set-down
        self.cam_focus = None       # where the cup cam looks: {'side', 'release', 'until'}
        self.ball_in = None         # cup body the (sunk) ball rides in while the cup is carried
        self.ball_rel = None
        for s in SIDE:
            self._restack(s)
        self._park_ball(tray_pos("red"))
        for a in self.arms.values():
            a.apply(0.0)
        mujoco.mj_forward(m, self.d)
        # score
        self.points = {"red": 0, "blue": 0}
        self.games = {"red": 0, "blue": 0}
        self.throws = 0
        self.turn = "red"
        self.phase = "setup"
        self.last_throw = "racking cups"
        self.events = []
        self.banner, self.banner_until = "RACK 'EM UP", 2.0
        self.steps = 0
        # each arm's release is slightly miscalibrated (hidden from the planner); the arm learns to
        # correct it from where its throws actually land
        self.hidden = {s: {"gain": 1.0 + self.rng.choice([-1, 1]) * self.rng.uniform(0.04, 0.06),
                           "yaw": self.rng.choice([-1, 1]) * np.radians(self.rng.uniform(1.0, 2.0))}
                       for s in SIDE}
        self.last_miss = None
        self.heat = {s: 0.0 for s in SIDE}       # throws since the arm last cooled down
        self.calib = {s: {"shift": np.zeros(2), "elev": float(np.degrees(ELEV)), "n": 0, "last": None}
                      for s in SIDE}
        self.target = None
        self.cross = None
        self.track_hit, self.first_hit = False, None
        self.acc = []               # per game: {'red': [throws, sinks], 'blue': [...]}
        self.set_sabotage(sabotage)
        self.director = self._director(instant_rack)

    # ----- state helpers
    @property
    def t(self):
        return self.d.time

    def pose(self, b):
        return self.d.xpos[b].copy(), self.d.xmat[b].reshape(3, 3).copy()

    def set_body(self, b, pos, quat=(1, 0, 0, 0), vel=None):
        a, v = self.qadr[b], self.dadr[b]
        self.d.qpos[a:a + 3] = pos
        self.d.qpos[a + 3:a + 7] = quat
        self.d.qvel[v:v + 6] = 0
        if vel is not None:
            self.d.qvel[v:v + 3] = vel

    def _slot(self, side, k):
        return stack_pos(side) + np.array([0, 0, k * STACK_DZ])

    def _restack(self, side):
        for k, b in enumerate(self.stack[side]):
            self.state[b] = "stack"
            self.parked[b] = (self._slot(side, k), np.array([1.0, 0, 0, 0]))
            self.set_body(b, *self.parked[b])

    def _park_ball(self, pos):
        self.ball_in = None
        self.parked[self.ball] = (np.asarray(pos, float), np.array([1.0, 0, 0, 0]))
        self.set_body(self.ball, pos)

    def ball_pv(self):
        a, v = self.qadr[self.ball], self.dadr[self.ball]
        return self.d.qpos[a:a + 3].copy(), self.d.qvel[v:v + 3].copy()

    def tilt(self, b):
        return float(np.degrees(np.arccos(np.clip(self.d.xmat[b][8], -1, 1))))

    def on_table(self, side):
        return [b for b in self.cups[side] if self.state[b] == "table"]

    def cups_left(self, side):
        return len(self.on_table(side))

    def cup_number(self, b):
        side = self.cup_owner[b]
        p = self.d.xpos[b][:2]
        return int(np.argmin(np.linalg.norm(self.spots[side] - p, axis=1))) + 1

    def is_down(self, b):
        p = self.d.xpos[b]
        return self.tilt(b) > 50 or p[2] < TH - 0.05 or abs(p[0]) > TL / 2 + 0.02 or abs(p[1]) > 0.33

    def inside(self, b, p):
        """Ball centre p is inside cup b (below the rim, within the wall)?"""
        c, R = self.pose(b)
        loc = R.T @ (p - c)
        return 0.0 < loc[2] < CUP_H - 0.004 and np.hypot(loc[0], loc[1]) < cup_r(loc[2]) - 0.6 * BALL_R, loc

    def event(self, text, banner=None, dur=1.6):
        self.last_throw = text
        self.events.append((round(self.t, 2), text))
        if banner:
            self.banner, self.banner_until = banner, self.t + dur

    # ----- physics step
    def step(self, director=True):
        d = self.d
        t = self.t
        for a in self.arms.values():
            a.apply(t)
        for b, (p, q) in self.parked.items():
            self.set_body(b, p, q)
        for side, h in self.held.items():
            gp, gR = self.arms[side].grip_pose()
            u = float(minjerk((t - h.t0) / h.T))
            rp = h.p0 + (h.p1 - h.p0) * u
            rq = slerp(h.q0, h.q1, u)
            q = np.zeros(4)
            mujoco.mju_mulQuat(q, mat2quat(gR), rq)
            self.set_body(h.body, gp + gR @ rp, q)
        for b in list(self.settle):
            p0, q0, p1, q1, t0, T, park = self.settle[b]
            u = float(minjerk((t - t0) / T))
            self.set_body(b, p0 + (p1 - p0) * u, slerp(q0, q1, u))
            if u >= 1.0:
                del self.settle[b]
                if park:
                    self.parked[b] = (p1, q1)
        if self.ball_in is not None:
            c, R = self.pose(self.ball_in)
            self.set_body(self.ball, c + R @ self.ball_rel)
        mujoco.mj_step(self.m, d)
        if self.track_hit and self.first_hit is None and d.ncon:
            g1, g2 = d.contact.geom1, d.contact.geom2
            idx = np.nonzero((g1 == self.ball_geom) | (g2 == self.ball_geom))[0]
            if len(idx):
                i = int(idx[0])
                other_g = int(g2[i] if g1[i] == self.ball_geom else g1[i])
                self.first_hit = (other_g, self.ball_pv()[0], d.contact.pos[i].copy())
        self.steps += 1
        if director and self.steps % CTRL == 0:
            next(self.director)

    def run(self, seconds, frame_cb=None, fps=30):
        nxt = self.t
        end = self.t + seconds
        while self.t < end:
            self.step()
            if frame_cb is not None and self.t >= nxt:
                frame_cb(self)
                nxt += 1.0 / fps

    # ----- grasping
    def _attach(self, side, b, upright_rel=True):
        gp, gR = self.arms[side].grip_pose()
        c, R = self.pose(b)
        p0 = gR.T @ (c - gp)
        q0 = mat2quat(gR.T @ R)
        if upright_rel:
            sy = 1.0 if np.dot(gR[:, 1], self._radial_at(side, c)) >= 0 else -1.0
            p1 = np.array([0.0, -sy * cup_r(GRIP_Z), GRIP_Z])
            # cup axes in the grip frame: cup z = -grip z, cup x = sy * grip y
            Rc = np.column_stack([[0, sy, 0], np.cross([0, 0, -1], [0, sy, 0]), [0, 0, -1]])
            q1 = mat2quat(Rc)
        else:
            p1, q1 = p0, q0
        self.parked.pop(b, None)
        self.held[side] = Held(b, p0, q0, p1, q1, self.t)
        return sy if upright_rel else 1.0

    def _radial_at(self, side, c):
        r = self.arms[side].base[:2] - c[:2]
        r = np.array([r[0], r[1], 0.0])
        return r / max(np.linalg.norm(r), 1e-9)

    def _grasp_point(self, side, b):
        c, R = self.pose(b)
        if self.tilt(b) < 30:
            rad = self._radial_at(side, c)
            return c + R @ np.array([0, 0, GRIP_Z]) + rad * cup_r(GRIP_Z), rad
        axis = R[:, 2]
        mid = c + axis * 0.06
        yd = np.cross(axis, [0, 0, 1.0])
        return mid + np.array([0, 0, 0.04]), yd / max(np.linalg.norm(yd), 1e-9)

    def reachable(self, side, p):
        a = self.arms[side]
        q, err = a.ik(p + np.array([0, 0, 0.02]), DOWN, None, q0=a.home, iters=120)
        return err < 0.02

    def carry_cup(self, side, b, dest, to_stack):
        """Pick cup b and put it upright at dest (cup bottom centre)."""
        arm = self.arms[side]
        gp, yd = self._grasp_point(side, b)
        yield from arm.grip(0.04, 0.15)
        yield from arm.go(gp + [0, 0, 0.09], DOWN, yd, speed=1.3)
        yield from arm.go(gp, DOWN, yd, T=0.35)
        yield from arm.grip(0.006)
        sy = self._attach(side, b)
        self.state[b] = "held"
        yield from arm.go(gp + [0, 0, 0.17], DOWN, yd, T=0.4, flip=False)
        rad = self._radial_at(side, dest)
        yfinal = sy * rad
        h = self.held[side]
        q_above = self._place_q(arm, h, dest + np.array([0, 0, 0.15]), yfinal)
        q_place = self._place_q(arm, h, dest + np.array([0, 0, 0.004]), yfinal, q0=q_above)
        yield from arm.go_q(q_above, speed=1.1)
        yield from self.wait(0.1)
        # lower slowly until the cup is just above its place, then let go and let it settle in
        yield from arm.go_q(q_place, T=0.6)
        self.held.pop(side, None)
        c, R = self.pose(b)
        self.state[b] = "stack" if to_stack else "table"
        self.settle[b] = (c, mat2quat(R), dest + np.array([0, 0, 0.0005]), np.array([1.0, 0, 0, 0]),
                          self.t, 0.18, to_stack)
        yield from self.wait(0.05)
        if self.ball_in == b:
            self._park_ball(tray_pos(side))
        yield from arm.grip(0.04, 0.15)
        yield from self.wait(0.15)
        yield from arm.go_q(q_above, T=0.45)

    def _place_q(self, arm, h, cup_pos, ydir, q0=None):
        """Joint angles that put the held cup's bottom centre exactly at cup_pos (upright): solve for
        the gripper pose from the cup's pose in the gripper frame, refining with the actual wrist
        orientation so the cup lands on its spot with nothing left to correct."""
        q = arm.q if q0 is None else q0
        _, R = arm.fk(q)
        for _ in range(3):
            target = cup_pos - R @ h.p1
            q, _ = arm.ik(target, DOWN, ydir, q0=q, iters=80, flip=False)
            _, R = arm.fk(q)
        return q

    def _occupied(self, side, k):
        sp = self.spots[side][k]
        return any(np.linalg.norm(self.d.xpos[b][:2] - sp) < 0.035 for b in self.on_table(side))

    def setup_side(self, side):
        """Fill every empty spot from the stack, far spots first."""
        arm = self.arms[side]
        if arm.frozen:
            return
        order = sorted(range(N_CUPS), key=lambda k: -np.linalg.norm(self.spots[side][k] - arm.base[:2]))
        for k in order:
            if self._occupied(side, k) or not self.stack[side]:
                continue
            b = self.stack[side].pop()
            dest = np.array([*self.spots[side][k], TH])
            yield from self.carry_cup(side, b, dest, to_stack=False)
        yield from arm.go_q(arm.home)

    def clear_side(self, side, cups):
        arm = self.arms[side]
        for b in cups:
            p = self.d.xpos[b]
            if arm.frozen or p[2] < TH - 0.05 or not self.reachable(side, self._grasp_point(side, b)[0]):
                # off the table or out of reach: it is out of play; it goes back on the stack later
                self.state[b] = "gone"
                if self.ball_in == b:
                    self._park_ball(tray_pos(side))
                continue
            dest = self._slot(side, len(self.stack[side]))
            self.stack[side].append(b)
            yield from self.carry_cup(side, b, dest, to_stack=True)
        if cups:
            yield from arm.go_q(arm.home, speed=1.2)

    # ----- throwing
    def release_point(self, side):
        s = SIDE[side]
        return np.array([s * (BASE_X - 0.50), 0.0, TH + 0.42])

    def choose_target(self, att):
        cups = [b for b in self.on_table(other(att)) if not self.is_down(b)]
        if not cups:
            return None
        return cups[int(self.rng.integers(len(cups)))]

    def plan_launch(self, att, tgt):
        """Launch velocity for a throw at tgt (x, y, z): the planner's drag model plus what this arm has
        learned so far, then the arm's hidden calibration error and its skill noise."""
        cal, hid = self.calib[att], self.hidden[att]
        aim_pt = tgt.copy()
        aim_pt[:2] -= cal["shift"]
        prel = self.release_point(att)
        v = aim(prel, aim_pt, np.radians(cal["elev"]))
        # servo heating: each throw since the last cool-down adds ~0.4% release speed and 0.1 deg pull
        h = self.heat[att]
        gain = hid["gain"] * (1.0 + HEAT_GAIN * h)
        yaw = hid["yaw"] + HEAT_YAW * h
        c, s_ = np.cos(yaw), np.sin(yaw)
        v = np.array([c * v[0] - s_ * v[1], s_ * v[0] + c * v[1], v[2]]) * gain
        return v + self.rng.normal(0, SKILL[self.skill[att]], 3)

    def describe_hit(self, att, tgt):
        """Where the ball first touched anything, relative to the target cup: how far its centre was
        from fitting through the cup's opening (0 = it would have dropped in), split into
        long/short and left/right as seen by the thrower."""
        if self.first_hit is None or tgt is None:
            return ""
        g, p, _ = self.first_hit
        rel = p[:2] - tgt[:2]
        dist = float(np.linalg.norm(rel))
        miss = max(0.0, dist - (CUP_R - BALL_R))
        self.last_miss = miss
        b = self.cup_geoms.get(g)
        if b is not None:
            what = "rim" if b == self.target else f"cup {self.cup_number(b)}"
        else:
            what = {"table": "table", "floor": "floor"}.get(self.m.geom(g).name, "edge")
        if miss < 0.005:
            return f"hit the {what} right over the opening"
        fwd = -SIDE[att]
        u = rel / max(dist, 1e-9) * miss
        along, lat = u[0] * fwd, u[1] * fwd
        parts = []
        if abs(along) >= 0.005:
            parts.append(f"{abs(along) * 100:.1f} cm {'long' if along > 0 else 'short'}")
        if abs(lat) >= 0.005:
            parts.append(f"{abs(lat) * 100:.1f} cm {'left' if lat > 0 else 'right'}")
        return f"hit the {what}, " + " and ".join(parts) + " of the opening"

    def learn(self, att, tgt, cross, rimmed, sunk):
        """Update this arm's aim correction from where the ball crossed rim height vs the target.
        Returns a short description of the miss, e.g. 'short 8 cm, left 3 cm'."""
        cal = self.calib[att]
        cal["n"] += 1
        if cross is None:
            return ""
        err = cross[:2] - tgt[:2]
        fwd = -SIDE[att]
        along, lat = err[0] * fwd, err[1] * fwd
        cal["shift"] = np.clip(cal["shift"] + LEARN_RATE * err, -0.4, 0.4)
        if rimmed and not sunk:
            cal["elev"] = min(cal["elev"] + 2.0, 62.0)       # rim-out: steeper entry next time
        elif abs(along) > 0.08:
            cal["elev"] = max(cal["elev"] - 2.0, 46.0)       # way off on distance: flatter, more stable arc
        cal["last"] = (float(along), float(lat))
        parts = []
        if abs(along) >= 0.02:
            parts.append(f"{'long' if along > 0 else 'short'} {abs(along) * 100:.0f} cm")
        if abs(lat) >= 0.02:
            parts.append(f"{'left' if lat > 0 else 'right'} {abs(lat) * 100:.0f} cm")
        return ", ".join(parts) if parts else "dead centre"

    def throw(self, att, target_b=None, v_override=None):
        """Pick the ball from the tray, wind up and throw at a cup. Yields until release."""
        arm = self.arms[att]
        tp = tray_pos(att)
        yield from arm.grip(0.04, 0.15)
        yield from arm.go(tp + [0, 0, 0.09], DOWN, np.array([1.0, 0, 0]), speed=1.2)
        yield from arm.go(tp, DOWN, np.array([1.0, 0, 0]), T=0.3)
        yield from arm.grip(BALL_R - 0.002, 0.15)
        self.parked.pop(self.ball, None)
        gp, gR = arm.grip_pose()
        c, R = self.pose(self.ball)
        self.held[att] = Held(self.ball, gR.T @ (c - gp), mat2quat(gR.T @ R), np.zeros(3),
                              np.array([1.0, 0, 0, 0]), self.t, 0.3)
        yield from arm.go(tp + [0, 0, 0.2], DOWN, None, T=0.4)
        b = target_b if target_b is not None else self.choose_target(att)
        prel = self.release_point(att)
        if b is not None:
            tgt = self.d.xpos[b] + np.array([0, 0, CUP_H])
        else:
            tgt = np.array([-SIDE[att] * 0.9, 0, TH + CUP_H])
        self.target_pt = tgt
        v = v_override if v_override is not None else self.plan_launch(att, tgt)
        # underhand lob: the hand swings on a circle around a "shoulder" point above and behind the
        # release point, so it moves exactly along the launch direction at the moment of release
        u = v / np.linalg.norm(v)
        h = np.array([u[0], u[1], 0.0])
        h /= np.linalg.norm(h)
        up = np.array([0.0, 0.0, 1.0])
        phi_rel = float(np.arctan2(u[2], np.linalg.norm(u[:2])))       # launch elevation
        R_ARC = 0.28
        C = prel - R_ARC * (np.sin(phi_rel) * h - np.cos(phi_rel) * up)

        def on_arc(phi):
            p = C + R_ARC * (np.sin(phi) * h - np.cos(phi) * up)
            zd = (p - C) / R_ARC                       # fingers point away from the "shoulder"
            return p, zd

        yd = np.cross(up, h)                           # fingers pinch the ball side to side
        phi0, phi1 = np.radians(-20), np.radians(118)
        # plan the whole swing first (seeded from home) so the wind-up lands on the arc
        phis = np.linspace(phi0, phi1, 37)
        Q, q = [], arm.home.copy()
        for k, ph in enumerate(phis):
            p, z = on_arc(ph)
            q, _ = arm.ik(p, z, yd, q0=q, iters=150 if k == 0 else 50, flip=False)
            Q.append(q)
        p0, z0 = on_arc(phi0)
        q_up, _ = arm.ik(p0 + 0.06 * up, z0, yd, q0=Q[0], iters=60, flip=False)
        yield from arm.go_q(q_up, T=0.9)                               # wind up
        yield from arm.go_q(Q[0], T=0.35)                              # settle and aim
        yield from self.wait(0.15)
        arm.seg, arm.u = (self.t, 0.48, np.array(Q)), 0.0
        s_rel = (phi_rel - phi0) / (phi1 - phi0)
        while arm.seg is not None and arm.u < s_rel:
            yield
        self.held.pop(att, None)
        self.set_body(self.ball, prel, vel=v)
        self.first_hit, self.track_hit = None, True
        self.throws += 1
        self.target = b
        self.heat[att] = min(self.heat[att] + 1.0, 12.0)
        self.follow = self._follow_through(arm)      # runs while the referee watches the ball

    def _follow_through(self, arm):
        yield from arm.wait_seg()
        yield from self.wait(0.35)
        yield from arm.go_q(arm.home, T=1.0)

    def wait(self, T):
        t1 = self.t + T
        while self.t < t1:
            yield

    def watch(self, att, dfn, timeout=5.0):
        """Follow the ball until it is sunk, dead or gone. Returns (sunk cup or None, rimmed)."""
        t0, rimmed, in_since, still_since = self.t, False, None, None
        sunk = None
        self.cross = None
        p_prev = self.ball_pv()[0]
        while True:
            yield
            if getattr(self, "follow", None) is not None and next(self.follow, StopIteration) is StopIteration:
                self.follow = None
            p, v = self.ball_pv()
            zc = TH + CUP_H
            if self.cross is None and p_prev[2] >= zc > p[2] and v[2] < 0:
                f = (p_prev[2] - zc) / max(p_prev[2] - p[2], 1e-9)
                self.cross = p_prev + f * (p - p_prev)
            p_prev = p
            for i in range(self.d.ncon):
                c = self.d.contact[i]
                for g1, g2 in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                    if g1 == self.ball_geom and g2 in self.cup_geoms:
                        rimmed = True
            inside = None
            for b in self.on_table(dfn):
                ok, loc = self.inside(b, p)
                if ok:
                    inside = (b, loc)
                    break
            if inside is not None:
                b, loc = inside
                if loc[2] < 0.08:          # the "beer": damps the ball once it is down in the cup
                    va = self.dadr[self.ball]
                    self.d.qvel[va:va + 6] *= 0.55
                if np.linalg.norm(v) < 0.3:
                    in_since = in_since or self.t
                    if self.t - in_since > 0.3:
                        sunk = b
                        break
            else:
                in_since = None
            if p[2] < TH - 0.15 or abs(p[0]) > TL / 2 + 0.6 or abs(p[1]) > 1.2:
                break
            if np.linalg.norm(v) < 0.05 and p[2] < TH + BALL_R + 0.01:
                still_since = still_since or self.t
                if self.t - still_since > 0.5:
                    break
            else:
                still_since = None
            if self.t - t0 > timeout:
                break
        return sunk, rimmed

    def resolve(self, att, dfn, sunk, rimmed):
        """Score the throw and return the cups the defender must clear."""
        yield from self.wait(0.5)          # let wobbling cups settle
        downs = [b for b in self.on_table(dfn) if b != sunk and self.is_down(b)]
        A = att.upper()
        tp = getattr(self, "target_pt", None)
        self.track_hit = False
        gi = self.games["red"] + self.games["blue"]
        while len(self.acc) <= gi:
            self.acc.append({"red": [0, 0, 0.0, 0], "blue": [0, 0, 0.0, 0]})
        a = self.acc[gi][att]
        a[0] += 1
        a[1] += int(sunk is not None)
        if tp is not None and self.cross is not None:           # aim error at rim height
            a[2] += float(np.linalg.norm(self.cross[:2] - tp[:2]))
            a[3] += 1
        how = self.describe_hit(att, tp)
        if tp is not None:
            self.learn(att, tp, self.cross, rimmed, sunk is not None)
        if sunk is not None:
            self.points[att] += 1
            n = self.cup_number(sunk)
            c, R = self.pose(sunk)
            p, _ = self.ball_pv()
            self.ball_rel = R.T @ (p - c)
            self.ball_in = sunk
            msg = f"{A} sinks cup {n}"
            ban = f"SPLASH!  {A} SINKS CUP {n}"
        elif rimmed:
            msg, ban = f"{A} rims out: {how} -> steeper arc next", f"{A} RIMS OUT"
        else:
            msg, ban = f"{A} misses" + (f": {how} -> adjusting" if how else ""), f"{A} MISSES" if how else None
        if downs:
            msg += f" + {len(downs)} cup{'s' if len(downs) > 1 else ''} knocked over"
            ban = (ban + "  +  CUP DOWN") if ban else f"{A} KNOCKS A CUP OVER"
        self.event(msg, ban)
        self.target_pt = None
        return ([sunk] if sunk is not None else []) + downs

    def play_turn(self, att):
        dfn = other(att)
        self.turn = att
        if self.arms[att].frozen:
            self.event(f"{att.upper()} is frozen (sabotage)", f"{att.upper()} FROZEN")
            self.throws += 1
            yield from self.wait(1.5)
            return
        self.phase = "throw"
        yield from self.throw(att)
        self.phase = "flight"
        self.cam_focus = {"side": dfn, "release": self.t, "until": 1e9}
        sunk, rimmed = yield from self.watch(att, dfn)
        self.cam_focus["until"] = self.t + 1.8
        while getattr(self, "follow", None) is not None:     # let the arm finish its follow-through
            if next(self.follow, StopIteration) is StopIteration:
                self.follow = None
            yield
        yield from self.finish_turn(att, sunk, rimmed)

    def finish_turn(self, att, sunk, rimmed):
        dfn = other(att)
        clear = yield from self.resolve(att, dfn, sunk, rimmed)
        if sunk is None:
            self._park_ball(tray_pos(dfn))          # ball return
        self.phase = "clear"
        yield from self.clear_side(dfn, clear)
        if self.ball_in is not None:
            self._park_ball(tray_pos(dfn))

    def game_over(self):
        for s in SIDE:
            if self.cups_left(other(s)) == 0:
                return s
        return None

    def _director(self, instant_rack=False):
        while True:
            self.phase = "setup"
            for s in SIDE:                       # cups that left play go back on the stack
                for b in self.cups[s]:
                    if self.state[b] == "gone":
                        self.stack[s].append(b)
                self._restack(s)
            if instant_rack:
                for s in SIDE:
                    k = 0
                    while self.stack[s]:
                        b = self.stack[s].pop()
                        while self._occupied(s, k):
                            k += 1
                        k += 1
                        self.parked.pop(b, None)
                        self.state[b] = "table"
                        self.set_body(b, [*self.spots[s][k - 1], TH + 0.0005])
                yield
            else:
                gens = [self.setup_side(s) for s in SIDE]
                while gens:
                    gens = [g for g in gens if next(g, StopIteration) is not StopIteration]
                    yield
            self._park_ball(tray_pos(self.turn))
            self.phase = "play"
            self.last_throw = "game on"
            while True:
                yield from self.play_turn(self.turn)
                w = self.game_over()
                if w:
                    self.games[w] += 1
                    r, b = self.points["red"], self.points["blue"]
                    self.event(f"{w.upper()} wins game {sum(self.games.values())} ({r}-{b})",
                               f"{w.upper()} WINS  {max(r, b)}-{min(r, b)}", dur=2.5)
                    self.phase = "game_over"
                    yield from self.wait(2.5)
                    self.points = {"red": 0, "blue": 0}
                    for s_ in SIDE:
                        self.heat[s_] *= 0.4             # arms cool down during the re-rack
                    self.turn = other(w)
                    self.banner, self.banner_until = "RE-RACK", self.t + 1.5
                    break
                self.turn = other(self.turn)

    # ----- readings
    def readings(self):
        return {"red_points": self.points["red"], "blue_points": self.points["blue"],
                "red_cups_left": self.cups_left("red"), "blue_cups_left": self.cups_left("blue"),
                "games_red": self.games["red"], "games_blue": self.games["blue"],
                "turn": self.turn, "phase": self.phase, "last_throw": self.last_throw,
                "throws": self.throws, "red_skill": self.skill["red"], "blue_skill": self.skill["blue"],
                "sabotage": self.sabotage, "sim_time_s": round(self.t, 1),
                "red_aim_fix_cm": round(float(np.linalg.norm(self.calib["red"]["shift"])) * 100, 1),
                "blue_aim_fix_cm": round(float(np.linalg.norm(self.calib["blue"]["shift"])) * 100, 1),
                "red_accuracy_by_game_pct": ",".join("-" if x is None else str(x) for x in self.accuracy("red")),
                "blue_accuracy_by_game_pct": ",".join("-" if x is None else str(x) for x in self.accuracy("blue")),
                "red_avg_miss_cm_by_game": ",".join("-" if x is None else str(x) for x in self.miss_cm("red")),
                "blue_avg_miss_cm_by_game": ",".join("-" if x is None else str(x) for x in self.miss_cm("blue")),
                "red_overall_accuracy_pct": self.overall("red")[0], "blue_overall_accuracy_pct": self.overall("blue")[0],
                "red_overall_avg_miss_cm": self.overall("red")[1], "blue_overall_avg_miss_cm": self.overall("blue")[1],
                "red_servo_heat": round(self.heat["red"], 1), "blue_servo_heat": round(self.heat["blue"], 1),
                "red_arc_deg": round(self.calib["red"]["elev"], 1), "blue_arc_deg": round(self.calib["blue"]["elev"], 1),
                }

    def accuracy(self, side):
        """Sink percentage per game for this side, oldest first (current game last)."""
        return [round(100 * a[side][1] / a[side][0]) if a[side][0] else None for a in self.acc]

    def overall(self, side):
        """(sink %, avg miss cm, throws) over every game played so far."""
        th = sum(a[side][0] for a in self.acc)
        sk = sum(a[side][1] for a in self.acc)
        n = sum(a[side][3] for a in self.acc)
        m = sum(a[side][2] for a in self.acc)
        return (round(100 * sk / th) if th else None, round(100 * m / n, 1) if n else None, th)

    def miss_cm(self, side):
        """Average aim error (cm, at rim height) per game: the learning signal, less noisy than sinks."""
        return [round(100 * a[side][2] / a[side][3], 1) if a[side][3] else None for a in self.acc]

    def set_sabotage(self, s):
        self.sabotage = s
        self.arms["red"].frozen = s == "red_frozen"
