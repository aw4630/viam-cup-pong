"""Cup pong scene: a long table, two racks of hollow cups, a ping pong ball and two
Franka Panda arms (MuJoCo Menagerie, Apache-2.0) facing each other across the table.

Cups are hollow: a bottom disc plus a ring of thin box staves (MuJoCo collides meshes as
convex hulls, so a mesh cup would be solid). Each cup is a free body, so it can wobble
and tip over when the ball hits it.
"""
from __future__ import annotations

import os

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PANDA_XML = os.path.join(HERE, "sim_panda", "panda_cup.xml")

# table (metres): an 8 ft x 2 ft beer pong table at standard height
TL, TW, TH = 2.44, 0.61, 0.76
BASE_X = TL / 2 + 0.30             # arm base distance from the centre line
BASE_Z = TH                        # arm base height (pedestal top)
SIDE = {"red": -1.0, "blue": +1.0}  # red plays from -x, blue from +x
COL = {"red": [0.92, 0.16, 0.2, 1], "blue": [0.15, 0.42, 1.0, 1]}

# ball: 2.7 g
BALL_R, BALL_M = 0.022, 0.0027      # 44 mm (10% over regulation, easier to see on camera)

# cup: a Solo cup
CUP_R, CUP_RB, CUP_H, CUP_M = 0.047, 0.032, 0.12, 0.012
N_STAVES = 14
STACK_DZ = 0.014                   # nesting offset in a stack
N_CUPS = 3                         # 2-1 triangle per side, rims almost touching
CUP_WATER = 0.08                   # ~80 ml of water in each cup (as in real cup pong): a ball can rattle it, rarely tip it

SHELF_Y = 0.43                     # side table with the cup stack (+y) and ball tray (-y)
SHELF_X = TL / 2 - 0.02
TRAY_Y = -0.40

WORLD, CUP, BALL = 1, 2, 4         # contact bits


def cup_r(z):
    """Wall radius at height z above the cup bottom."""
    return CUP_RB + (CUP_R - CUP_RB) * np.clip(z / CUP_H, 0, 1)


def rack_spots(side: str):
    """(x, y) of the cup spots for this side, back row first (back row is nearest the arm).
    Rims are ~2 mm apart, so a ball that rims out of one cup can drop into its neighbour."""
    s = SIDE[side]
    xb = s * (TL / 2 - 0.075)
    pitch = 2 * CUP_R + 0.002
    dx, dy = pitch * np.sqrt(3) / 2, pitch
    out = []
    for row, n in enumerate((2, 1)):
        for k in range(n):
            out.append((xb - s * row * dx, (k - (n - 1) / 2) * dy))
    return np.array(out)


def stack_pos(side: str):
    return np.array([SIDE[side] * SHELF_X, SHELF_Y, TH])


def tray_pos(side: str):
    return np.array([SIDE[side] * SHELF_X, TRAY_Y, TH + 0.012 + BALL_R])


def _quat(axis_angle):
    q = np.zeros(4)
    mujoco.mju_axisAngle2Quat(q, np.array(axis_angle[:3], float), axis_angle[3])
    return q


def _add_cup(w, name, rgba, pos):
    b = w.add_body(name=name, pos=pos)
    b.add_freejoint(name=name + "_free")
    tilt = np.arctan2(CUP_R - CUP_RB, CUP_H)
    rmid = 0.5 * (CUP_R + CUP_RB)
    half_w = np.pi * CUP_R / N_STAVES * 1.08
    half_l = 0.5 * CUP_H / np.cos(tilt)
    white = [0.97, 0.97, 0.97, 1]
    for i in range(N_STAVES):
        phi = 2 * np.pi * i / N_STAVES
        q = np.zeros(4)
        qz, qy = _quat([0, 0, 1, phi]), _quat([0, 1, 0, tilt])
        mujoco.mju_mulQuat(q, qz, qy)
        g = b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.0012, half_w, half_l],
                       pos=[rmid * np.cos(phi), rmid * np.sin(phi), CUP_H / 2 + 0.002], quat=q,
                       rgba=rgba, mass=0.0006)
        g.contype, g.conaffinity = CUP, WORLD | BALL
        g.solref, g.friction = [0.006, 1.0], [0.6, 0.005, 0.0001]
        g.group = 3                           # collision only; drawn by the visual mesh below
    d = b.add_geom(name=name + "_bottom", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[CUP_RB, 0.002, 0],
                   pos=[0, 0, 0.004], rgba=[r * 0.6 for r in rgba[:3]] + [1], mass=0.003 + CUP_WATER)
    d.contype, d.conaffinity = CUP, BALL
    d.solref = [0.006, 1.0]
    d.group = 3
    for mesh, c in (("cupmesh", rgba), ("rimmesh", white)):
        b.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh, rgba=c, contype=0, conaffinity=0,
                   group=1, density=0)
    for k in range(4):                     # small feet: cheap, stable contact with the table
        a = np.pi / 4 + k * np.pi / 2
        f = b.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.003, 0, 0],
                       pos=[0.029 * np.cos(a), 0.029 * np.sin(a), 0.003], rgba=rgba, mass=0.0001)
        f.contype, f.conaffinity = 0, WORLD
        f.friction = [0.7, 0.005, 0.0001]
        f.group = 3
    return b


def _shell(r0, r1, z0, z1, th, bottom, n=28):
    """Thin conical shell (outer + inner surfaces + top lip, optional bottom) as vertex/face lists."""
    V, F = [], []
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    for r, z in ((r0, z0), (r1, z1), (r0 - th, z0 + (th if bottom else 0)), (r1 - th, z1)):
        V += [[r * np.cos(t), r * np.sin(t), z] for t in a]
    for i in range(n):
        j = (i + 1) % n
        F += [[i, j, n + j], [i, n + j, n + i]]                       # outer wall
        F += [[2 * n + i, 3 * n + j, 2 * n + j], [2 * n + i, 3 * n + i, 3 * n + j]]  # inner wall
        F += [[n + i, n + j, 3 * n + j], [n + i, 3 * n + j, 3 * n + i]]  # lip
        if not bottom:
            F += [[i, 2 * n + j, j], [i, 2 * n + i, 2 * n + j]]
    if bottom:
        c0 = len(V); V.append([0, 0, z0]); c1 = len(V); V.append([0, 0, z0 + th])
        for i in range(n):
            j = (i + 1) % n
            F += [[c0, j, i], [c1, 2 * n + i, 2 * n + j]]
    return np.array(V, float).ravel().tolist(), np.array(F, int).ravel().tolist()


def build_model():
    spec = mujoco.MjSpec()
    o = spec.option
    o.timestep = 0.001
    o.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    o.density = 1.2           # air: drag on the ball via MuJoCo's fluid model
    o.viscosity = 1.8e-5
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 720
    spec.visual.headlight.ambient = [0.35, 0.35, 0.38]
    spec.visual.headlight.diffuse = [0.45, 0.45, 0.45]
    spec.visual.headlight.specular = [0.1, 0.1, 0.1]
    spec.visual.quality.shadowsize = 0
    spec.visual.quality.offsamples = 0
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT, rgb1=[0.03, 0.035, 0.05],
                     rgb2=[0.03, 0.035, 0.05], width=256, height=256)
    spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER, rgb1=[0.07, 0.075, 0.09],
                     rgb2=[0.10, 0.105, 0.125], width=256, height=256, mark=mujoco.mjtMark.mjMARK_EDGE,
                     markrgb=[0.18, 0.2, 0.26])
    mat = spec.add_material(name="floor", texrepeat=[10, 10], reflectance=0.0)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
    for name, args in (("cupmesh", (CUP_RB, CUP_R, 0.0, CUP_H, 0.0015, True)),
                       ("rimmesh", (cup_r(CUP_H - 0.016) + 0.0007, CUP_R + 0.0007, CUP_H - 0.016, CUP_H + 0.0004,
                                    0.0006, False))):
        v, f = _shell(*args)
        mm = spec.add_mesh(name=name, uservert=v, userface=f)
        mm.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
    w = spec.worldbody
    w.add_light(pos=[0, -1.0, 3.5], dir=[0, 0.3, -1], diffuse=[0.55, 0.55, 0.55], castshadow=False)
    w.add_light(pos=[0, 1.5, 3.0], dir=[0, -0.4, -1], diffuse=[0.25, 0.25, 0.3], castshadow=False)

    def world(g):
        g.contype, g.conaffinity = WORLD, 0
        g.friction = [0.6, 0.005, 0.0001]
        return g

    world(w.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[5, 5, 0.05], material="floor"))
    world(w.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, size=[TL / 2, TW / 2, 0.015],
                     pos=[0, 0, TH - 0.015], rgba=[0.07, 0.09, 0.14, 1]))
    vis = dict(contype=0, conaffinity=0, type=mujoco.mjtGeom.mjGEOM_BOX)
    # glowing edge lines and centre line
    for y in (-TW / 2 + 0.008, TW / 2 - 0.008):
        w.add_geom(size=[TL / 2, 0.006, 0.0005], pos=[0, y, TH + 0.002], rgba=[0.9, 0.9, 0.95, 1], **vis)
    w.add_geom(size=[0.006, TW / 2, 0.0005], pos=[0, 0, TH + 0.002], rgba=[0.9, 0.9, 0.95, 1], **vis)
    for name, s in SIDE.items():
        c = COL[name]
        w.add_geom(size=[0.006, TW / 2, 0.0005], pos=[s * (TL / 2 - 0.006), 0, TH + 0.002], rgba=c, **vis)
        # cup spots: a coloured ring on the table for each cup
        for x, y in rack_spots(name):
            w.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.046, 0.001, 0], pos=[x, y, TH + 0.001],
                       rgba=c, contype=0, conaffinity=0)
            w.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.038, 0.001, 0], pos=[x, y, TH + 0.0013],
                       rgba=[0.07, 0.09, 0.14, 1], contype=0, conaffinity=0)
        # legs
        for x in (s * 0.2, s * (TL / 2 - 0.08)):
            for y in (-TW / 2 + 0.05, TW / 2 - 0.05):
                w.add_geom(size=[0.025, 0.025, (TH - 0.03) / 2], pos=[x, y, (TH - 0.03) / 2],
                           rgba=[0.12, 0.12, 0.14, 1], **vis)
        # side table for the cup stack, and the ball-return tray on the other side
        sp = stack_pos(name)
        world(w.add_geom(name=f"{name}_shelf", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.12, 0.11, 0.015],
                         pos=[sp[0], sp[1], TH - 0.015], rgba=[0.08, 0.085, 0.1, 1]))
        w.add_geom(size=[0.12, 0.11, 0.0006], pos=[sp[0], sp[1], TH + 0.0006 - 0.002],
                   rgba=[c[0] * 0.35, c[1] * 0.35, c[2] * 0.35, 1], **vis)
        w.add_geom(size=[0.03, 0.03, (TH - 0.03) / 2], pos=[sp[0], sp[1], (TH - 0.03) / 2],
                   rgba=[0.12, 0.12, 0.14, 1], **vis)
        tp = tray_pos(name)
        world(w.add_geom(name=f"{name}_tray", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.06, 0.06, 0.006],
                         pos=[tp[0], tp[1], TH + 0.006], rgba=[0.1, 0.1, 0.12, 1]))
        for dx, dy, sx, sy in ((0.06, 0, 0.004, 0.064), (-0.06, 0, 0.004, 0.064),
                               (0, 0.06, 0.064, 0.004), (0, -0.06, 0.064, 0.004)):
            w.add_geom(size=[sx, sy, 0.012], pos=[tp[0] + dx, tp[1] + dy, TH + 0.018], rgba=c, **vis)
        w.add_geom(size=[0.07, 0.07, (TH - 0.03) / 2], pos=[tp[0], tp[1] - 0.0, (TH - 0.03) / 2],
                   rgba=[0.12, 0.12, 0.14, 1], **vis)
        # pedestal
        w.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.11, BASE_Z / 2, 0],
                   pos=[s * BASE_X, 0, BASE_Z / 2], rgba=[0.13, 0.13, 0.15, 1], contype=0, conaffinity=0)
        w.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.115, 0.012, 0],
                   pos=[s * BASE_X, 0, BASE_Z - 0.03], rgba=c, contype=0, conaffinity=0)

    # cups start nested in each side's stack
    for name in SIDE:
        sp = stack_pos(name)
        for i in range(N_CUPS):
            _add_cup(w, f"{name}_cup{i}", COL[name], [sp[0], sp[1], sp[2] + i * STACK_DZ])

    # ball (contacts with table/floor are explicit pairs below so they can use the ITTF bounce)
    b = w.add_body(name="ball", pos=[0, 0, TH + 0.4])
    b.add_freejoint(name="ball_free")
    bg = b.add_geom(name="ball_geom", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[BALL_R, 0, 0], mass=BALL_M,
                    rgba=[1, 1, 1, 1])
    bg.contype, bg.conaffinity = BALL, CUP
    bg.fluid_ellipsoid = 1
    bg.fluid_coefs = [0.25, 0.25, 1.5, 1.0, 1.0]
    bg.solref = [0.006, 1.0]
    bg.friction = [0.25, 0.005, 0.0001]
    for gname in ["table", "floor"] + [f"{n}_{k}" for n in SIDE for k in ("shelf", "tray")]:
        p = spec.add_pair(geomname1="ball_geom", geomname2=gname)
        p.solref = [-20000, -4]       # ITTF bounce: 30.5 cm drop -> ~24 cm
        p.solimp = [0.98, 0.99, 0.001, 0.5, 2]
        p.friction = [0.25, 0.25, 0.005, 0.0001, 0.0001]
        p.condim = 3

    # arms
    for name, s in SIDE.items():
        yaw = 0.0 if s < 0 else np.pi
        child = mujoco.MjSpec.from_file(PANDA_XML)
        for g in child.geoms:
            g.contype = 0
            g.conaffinity = 0
        for m_ in child.materials:
            if m_.name == "light_blue":
                m_.rgba = COL[name]
        child.body("hand").add_site(name="grip", pos=[0, 0, 0.1034])
        frame = w.add_frame(pos=[s * BASE_X, 0, BASE_Z], quat=list(_quat([0, 0, 1, yaw])))
        spec.attach(child, prefix=f"{name}_", frame=frame)
    return spec.compile()


if __name__ == "__main__":
    import time
    m = build_model()
    d = mujoco.MjData(m)
    print("nq", m.nq, "nv", m.nv, "ngeom", m.ngeom)
    t = time.time()
    for _ in range(2000):
        mujoco.mj_step(m, d)
    print("ms/step", (time.time() - t) / 2)
