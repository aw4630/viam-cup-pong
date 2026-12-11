"""Scene camera + scoreboard overlay, and a 2D top-down fallback for machines without OpenGL."""
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scene import CUP_R, N_CUPS, SIDE, TH, TL, TW, rack_spots

RED, BLUE, WHITE, GREY = (255, 75, 85), (80, 150, 255), (240, 240, 245), (150, 155, 170)
TEAM = {"red": RED, "blue": BLUE}


import os

FONT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts", "DejaVuSans-Bold.ttf")


def _font(size):
    for f in (FONT, "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              "/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/System/Library/Fonts/Helvetica.ttc"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default()


class Overlay:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.big = _font(int(h * 0.075))
        self.mid = _font(int(h * 0.05))
        self.small = _font(int(h * 0.036))
        self.tiny = _font(int(h * 0.027))

    def draw(self, img, g):
        W, H = self.w, self.h
        dr = ImageDraw.Draw(img, "RGBA")
        bh = int(H * 0.165)
        dr.rectangle([0, 0, W, bh], fill=(8, 9, 14, 215))
        dr.line([0, bh, W, bh], fill=(60, 64, 80, 255), width=1)
        for side, x0, anchor in (("red", 14, "la"), ("blue", W - 14, "ra")):
            col = TEAM[side]
            pts = g.points[side]
            name = f"{side.upper()}"
            txt = f"{name}  {pts}"
            dr.text((x0, 6), txt, fill=col, font=self.big, anchor=anchor)
            cal = g.calib[side]
            sub = (f"games {g.games[side]}  \u00b7  {g.skill[side]}  \u00b7  arc {cal['elev']:.0f}\u00b0  \u00b7  "
                   f"aim fix {np.linalg.norm(cal['shift']) * 100:.0f} cm")
            dr.text((x0, int(H * 0.09)), sub, fill=GREY, font=self.tiny, anchor=anchor)
            mc = g.miss_cm(side)
            acc = [(i + 1, p, mc[i] if i < len(mc) else None)
                   for i, p in enumerate(g.accuracy(side)) if p is not None][-2:]
            if acc:
                op, om, ot = g.overall(side)
                line = (f"all {op}% \u00b7 {om:.0f} cm ({ot})   " if om is not None else f"all {op}% ({ot})   ") + \
                    "   ".join(f"G{n} {p}%" + (f" \u00b7 {m:.0f} cm" if m is not None else "") for n, p, m in acc)
                dr.text((x0, int(H * 0.125)), line, fill=col, font=self.tiny, anchor=anchor)
            # cups-left pips (cups of this side still standing)
            n = g.cups_left(side)
            r = int(H * 0.014)
            tw = dr.textlength(txt, font=self.big)
            for k in range(N_CUPS):
                cx = (x0 + tw + 26 + k * (2 * r + 6)) if side == "red" else (x0 - tw - 26 - k * (2 * r + 6))
                cy = int(H * 0.045)
                fill = col if k < n else (40, 42, 52)
                dr.ellipse([cx - r, cy - r, cx + r, cy + r], fill=fill)
        title = "CUP PONG"
        dr.text((W / 2, 5), title, fill=WHITE, font=self.mid, anchor="ma")
        if g.phase in ("setup",):
            st = "racking cups"
        elif g.phase == "game_over":
            st = "game over"
        elif g.phase == "clear":
            st = f"{('BLUE' if g.turn == 'red' else 'RED')} clearing cups"
        else:
            st = f"{g.turn.upper()} to throw"
        dr.text((W / 2, int(H * 0.075)), st, fill=TEAM.get(g.turn, WHITE) if "throw" in st else GREY,
                font=self.small, anchor="ma")
        # announcements live in the lower-left corner, never over the middle of the table
        if g.banner and g.t < g.banner_until:
            msg = g.banner
            col = RED if "RED" in msg else BLUE if "BLUE" in msg else WHITE
            tw = dr.textlength(msg, font=self.mid)
            y = H - int(H * 0.155)
            dr.rectangle([10, y - 6, 30 + tw, y + int(H * 0.062)], fill=(8, 9, 14, 210))
            dr.rectangle([10, y - 6, 15, y + int(H * 0.062)], fill=col)
            dr.text((22, y), msg, fill=col, font=self.mid)
        lt = g.last_throw
        if lt:
            tw = dr.textlength(lt, font=self.small)
            y = H - int(H * 0.065)
            dr.rectangle([10, y - 4, 22 + tw, y + int(H * 0.045)], fill=(8, 9, 14, 190))
            dr.text((16, y), lt, fill=(200, 202, 210), font=self.small)
        return img


class SceneRenderer:
    """Main view: 3/4 from above and to the side, rendered at SS x the output size without MSAA and
    downsampled (cheap anti-aliasing on CPU-only machines). Cup cam: a close-up inset of the target
    rack (bottom right) while the ball comes down and lands."""
    SS = 1.25

    def __init__(self, m, width=1280, height=720):
        rw, rh = int(width * self.SS), int(height * self.SS)
        self.iw, self.ih = int(width * 0.31), int(height * 0.31)
        m.vis.global_.offwidth = max(m.vis.global_.offwidth, rw)
        m.vis.global_.offheight = max(m.vis.global_.offheight, rh)
        m.vis.quality.offsamples = 0
        self.r = mujoco.Renderer(m, rh, rw)
        self.ri = mujoco.Renderer(m, int(self.ih * 1.3), int(self.iw * 1.3))
        self.w, self.h = width, height
        self.cam = mujoco.MjvCamera()
        self.cam.lookat[:] = [-0.08, 0.05, TH + 0.05]
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 3.25, 62, -38
        self.icam = mujoco.MjvCamera()
        self.icam.distance, self.icam.elevation = 0.62, -24
        self.ilook = None
        self.ov = Overlay(width, height)
        self.lab = _font(int(height * 0.026))

    def _render(self, r, d, cam):
        r.update_scene(d, cam)
        # shadows/reflections cost ~70% of render time on GPU-less cloud machines
        r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
        r.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
        return Image.fromarray(r.render())

    def _inset_on(self, g, d, t):
        f = g.cam_focus
        if not f or t > f["until"]:
            return None
        bx = d.xpos[g.ball]
        s = SIDE[f["side"]]
        if bx[0] * s > 0.15 or t - f["release"] > 0.9:
            return f["side"]
        return None

    def frame(self, g, d=None, t=None):
        d = g.d if d is None else d
        t = g.t if t is None else t
        self.cam.azimuth = 62 + 2.5 * np.sin(t * 0.1)
        img = self._render(self.r, d, self.cam).resize((self.w, self.h), Image.BILINEAR)
        side = self._inset_on(g, d, t)
        if side:
            spots = rack_spots(side)
            look = np.array([spots[:, 0].mean(), spots[:, 1].mean(), TH + 0.07])
            b = d.xpos[g.ball]
            if np.linalg.norm(b[:2] - look[:2]) < 0.35 and b[2] < TH + 0.35:
                look = 0.55 * look + 0.45 * np.array([b[0], b[1], max(b[2], TH + 0.04)])
            self.ilook = look if self.ilook is None else 0.75 * self.ilook + 0.25 * look
            self.icam.lookat[:] = self.ilook
            # look at the rack from the thrower's side, slightly off-axis
            self.icam.azimuth = 25.0 if SIDE[side] > 0 else 155.0
            inset = self._render(self.ri, d, self.icam).resize((self.iw, self.ih), Image.BILINEAR)
            x0, y0 = self.w - self.iw - 14, self.h - self.ih - 14
            dr = ImageDraw.Draw(img, "RGBA")
            col = TEAM[side]
            dr.rectangle([x0 - 3, y0 - 3, x0 + self.iw + 2, y0 + self.ih + 2], fill=col)
            img.paste(inset, (x0, y0))
            dr.rectangle([x0, y0, x0 + 92, y0 + int(self.h * 0.038)], fill=(8, 9, 14, 200))
            dr.text((x0 + 8, y0 + 3), "CUP CAM", fill=WHITE, font=self.lab)
        else:
            self.ilook = None
        return np.asarray(self.ov.draw(img, g))


class TopDownRenderer:
    """2D fallback when the machine has no OpenGL: the table seen from above."""

    def __init__(self, m, width=640, height=360):
        self.w, self.h = width, height
        self.ov = Overlay(width, height)

    def frame(self, g, d=None, t=None):
        W, H = self.w, self.h
        img = Image.new("RGB", (W, H), (14, 15, 22))
        dr = ImageDraw.Draw(img)
        s = W * 0.8 / (TL + 0.9)
        cx, cy = W / 2, H * 0.58

        def P(x, y):
            return cx + x * s, cy - y * s

        x0, y0 = P(-TL / 2, TW / 2)
        x1, y1 = P(TL / 2, -TW / 2)
        dr.rectangle([x0, y0, x1, y1], fill=(18, 23, 36), outline=(230, 230, 240), width=2)
        dr.line([P(0, TW / 2), P(0, -TW / 2)], fill=(230, 230, 240), width=2)
        for side in SIDE:
            for x, y in rack_spots(side):
                a, b = P(x, y)
                rr = 0.046 * s
                dr.ellipse([a - rr, b - rr, a + rr, b + rr], outline=TEAM[side], width=1)
            for b in g.cups[side]:
                x, y, z = g.d.xpos[b]
                a, c = P(x, y)
                rr = CUP_R * s
                fill = TEAM[side] if g.state[b] in ("table", "held") else tuple(v // 3 for v in TEAM[side])
                dr.ellipse([a - rr, c - rr, a + rr, c + rr], fill=fill, outline=WHITE)
            a = g.arms[side]
            for site_xy in (a.base[:2], g.d.site_xpos[a.site][:2]):
                p, q = P(*site_xy)
                dr.ellipse([p - 6, q - 6, p + 6, q + 6], fill=(200, 200, 210))
            p, q = P(*a.base[:2])
            r_, t_ = P(*g.d.site_xpos[a.site][:2])
            dr.line([p, q, r_, t_], fill=(200, 200, 210), width=4)
        bx, by, bz = g.d.xpos[g.ball]
        a, c = P(bx, by)
        rr = 3 + max(0.0, bz - TH) * 8
        dr.ellipse([a - rr, c - rr, a + rr, c + rr], fill=WHITE)
        dr.text((8, H - 50), "top-down view (no 3D graphics on this machine)", fill=GREY, font=_font(12))
        return np.asarray(self.ov.draw(img, g))
