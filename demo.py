"""PASS/FAIL test for robot cup pong.  python demo.py [--sabotage red_frozen] [--video out.mp4]

1. ball physics: dropped from 30.5 cm onto the table it bounces to 23-26 cm (ITTF)
2. cup physics: a ball dropped into a cup stays in; a cup pushed sideways tips and is detected as down
3. skill: a pro thrower sinks >= 25% of seeded throws; a rookie sinks fewer than the pro
4. referee: a sink scores +1 and the cup is cleared; a knocked-over cup is cleared; clearing all
   cups wins the game
5. sabotage: --sabotage red_frozen freezes the red arm, so red cannot score and the test FAILs
"""
from __future__ import annotations

import argparse
import sys
import time

import mujoco
import numpy as np

from game import Game, aim, other
from scene import BALL_R, CUP_H, SIDE, TH


def drive(g, gen):
    """Run a game generator to completion with physics only (no director)."""
    while True:
        for _ in range(10):
            g.step(director=False)
        try:
            next(gen)
        except StopIteration as e:
            return e.value


def rack(g):
    next(g.director)                                   # rack the cups instantly
    mujoco.mj_forward(g.m, g.d)


def check(name, ok, detail):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    return ok


def test_ball():
    g = Game(instant_rack=True)
    m, d = g.m, g.d
    g.parked.pop(g.ball, None)
    g.set_body(g.ball, [0.0, -0.15, TH + BALL_R + 0.305])
    mujoco.mj_forward(m, d)
    top, up = 0.0, False
    for _ in range(1500):
        mujoco.mj_step(m, d)
        p, v = g.ball_pv()
        up = up or v[2] > 0
        if up:
            top = max(top, p[2] - TH - BALL_R)
    return check("ball bounce", 0.23 <= top <= 0.26, f"30.5 cm drop -> {top * 100:.1f} cm")


def test_cups():
    g = Game(instant_rack=True)
    rack(g)
    m, d = g.m, g.d
    b = g.on_table("blue")[0]
    c = d.xpos[b].copy()
    g.parked.pop(g.ball, None)
    g.set_body(g.ball, c + [0.004, 0.0, 0.35])
    for _ in range(2000):
        mujoco.mj_step(m, d)
    ok1, loc = g.inside(b, g.ball_pv()[0])
    r1 = check("ball stays in cup", bool(ok1), f"ball rests {loc[2] * 100:.1f} cm above the cup bottom")
    b2 = g.on_table("red")[0]
    F = np.array([0.0, 0.3, 0.0])                      # 0.3 N sideways at the rim for 0.15 s
    for _ in range(150):
        rim = d.xpos[b2] + d.xmat[b2].reshape(3, 3)[:, 2] * CUP_H
        d.xfrc_applied[b2, :3] = F
        d.xfrc_applied[b2, 3:] = np.cross(rim - d.xipos[b2], F)
        mujoco.mj_step(m, d)
    d.xfrc_applied[b2] = 0
    for _ in range(1000):
        mujoco.mj_step(m, d)
    r2 = check("cup tips", g.is_down(b2), f"0.3 N push at the rim -> tilt {g.tilt(b2):.0f} deg, down={g.is_down(b2)}")
    return r1 and r2


def sink_rate(skill, n, side="red", sabotage="none"):
    sinks = 0
    for k in range(n):
        g = Game(seed=100 + k, skill={side: skill, other(side): skill}, sabotage=sabotage, instant_rack=True)
        rack(g)
        if g.arms[side].frozen:
            continue
        dfn = other(side)
        tgt = g.on_table(dfn)[k % len(g.on_table(dfn))]
        prel = g.release_point(side)
        v = aim(prel, g.d.xpos[tgt] + np.array([0, 0, CUP_H]))
        from game import SKILL
        v = v + g.rng.normal(0, SKILL[skill], 3)
        g.parked.pop(g.ball, None)
        g.set_body(g.ball, prel, vel=v)
        sunk, _ = drive(g, g.watch(side, dfn))
        sinks += sunk is not None
    return sinks / n


def test_skill(sabotage, n=12):
    pro = sink_rate("pro", n, sabotage=sabotage)
    rookie = sink_rate("rookie", n, sabotage="none")
    r1 = check("pro accuracy", pro >= 0.25, f"red pro sinks {pro:.0%} of {n} throws (need >= 25%)")
    r2 = check("rookie worse", rookie < pro, f"rookie sinks {rookie:.0%} vs pro {pro:.0%}")
    return r1 and r2


def test_learning(sabotage, n=10):
    """An arm with a miscalibrated release (6% too strong, 1.5 deg off) learns from where its throws
    land: the miss distance of its last throws is well below its first throw's."""
    g = Game(seed=5, instant_rack=True, sabotage=sabotage, skill={"red": "pro", "blue": "pro"})
    rack(g)
    if g.arms["red"].frozen:
        return check("learning", False, "red arm is frozen: no throws to learn from")
    g.hidden["red"] = {"gain": 1.06, "yaw": np.radians(1.5)}
    tgt = g.d.xpos[g.on_table("blue")[0]] + np.array([0, 0, CUP_H])
    errs = []
    for k in range(n):
        v = g.plan_launch("red", tgt)
        g.parked.pop(g.ball, None)
        g.set_body(g.ball, g.release_point("red"), vel=v)
        drive(g, g.watch("red", "blue", timeout=3.0))
        if g.cross is not None:
            errs.append(float(np.linalg.norm(g.cross[:2] - tgt[:2])))
        g.learn("red", tgt, g.cross, False, False)
    first, last = errs[0], float(np.mean(errs[-4:]))
    return check("learning", last < 0.5 * first and last < 0.06,
                 f"miss {first * 100:.0f} cm on throw 1 -> {last * 100:.0f} cm avg over the last 4")


def test_referee(sabotage):
    g = Game(instant_rack=True, sabotage=sabotage)
    rack(g)
    ok = True
    # scripted sink: red's ball lands in a blue cup
    for i in range(3):
        cups = g.on_table("blue")
        if not cups:
            break
        b = cups[0]
        if i == 1:      # scripted knock-over: the cup is lying on its side
            c = g.d.xpos[b].copy()
            q = np.zeros(4)
            mujoco.mju_axisAngle2Quat(q, np.array([1.0, 0, 0]), np.pi / 2)
            g.set_body(b, c + [0, 0, 0.045], q)
            g._park_ball([0, -2.0, 0.05])
            mujoco.mj_forward(g.m, g.d)
            before = g.points["red"]
            drive(g, g.finish_turn("red", None, False))
            ok &= check("knock-over cleared", g.state[b] in ("stack", "gone") and g.points["red"] == before,
                        f"cup {g.state[b]}, red points {g.points['red']}")
            continue
        if g.arms["red"].frozen:
            ok &= check("referee sink", False, "red arm is frozen: it cannot throw, so it cannot score")
            return ok
        g.parked.pop(g.ball, None)
        g.set_body(g.ball, g.d.xpos[b] + [0, 0, 0.03])
        before = g.points["red"]
        sunk, rim = drive(g, g.watch("red", "blue"))
        drive(g, g.finish_turn("red", sunk, rim))
        ok &= check("referee sink", sunk == b and g.points["red"] == before + 1 and g.state[b] == "stack",
                    f"red points {before} -> {g.points['red']}, cup {g.state[b]}")
    ok &= check("game win", g.game_over() == "red", f"blue cups left {g.cups_left('blue')} -> winner {g.game_over()}")
    return ok


def video(path, seconds=60.0, sabotage="none"):
    import os
    os.environ.setdefault("MUJOCO_GL", "egl")
    import imageio
    from render import SceneRenderer
    g = Game(seed=7, sabotage=sabotage)
    r = SceneRenderer(g.m, 1280, 720)
    w = imageio.get_writer(path, fps=30, quality=7, macro_block_size=8)
    g.run(seconds, lambda g: w.append_data(r.frame(g)))
    w.close()
    print(f"wrote {path} ({seconds:.0f} s)")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sabotage", default="none", choices=["none", "red_frozen"])
    ap.add_argument("--video", default=None)
    ap.add_argument("--seconds", type=float, default=60.0)
    a = ap.parse_args(argv)
    t0 = time.time()
    if a.video:
        video(a.video, a.seconds, a.sabotage)
    print(f"cup pong test  (sabotage={a.sabotage})")
    ok = test_ball()
    ok &= test_cups()
    ok &= test_skill(a.sabotage)
    ok &= test_learning(a.sabotage)
    ok &= test_referee(a.sabotage)
    print(f"{'PASS' if ok else 'FAIL'}  ({time.time() - t0:.1f} s)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
