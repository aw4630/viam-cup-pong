"""Viam module for robot cup pong.

  camera  simjam:cup-pong:scene-cam   live render of the game with a scoreboard
  sensor  simjam:cup-pong:referee     points, cups left, games won, turn, last throw

Referee DoCommand:
  {"skill": {"red": "pro", "blue": "rookie"}}   skills: pro | club | rookie
  {"sabotage": "red_frozen" | "none"}
  {"run_test": true}                           run the PASS/FAIL test and return it
"""
import asyncio
import io
import os
import sys
import threading
import time
from typing import Any, ClassVar, Dict, Mapping, Optional, Sequence, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def _pick_gl():
    """Find an offscreen OpenGL backend that works here; None means use the 2D view."""
    import subprocess
    if sys.platform == "darwin":
        return "cgl"
    probe = ("import mujoco; m = mujoco.MjModel.from_xml_string('<mujoco/>'); "
             "mujoco.Renderer(m, 32, 32).render()")
    for gl in ([os.environ["MUJOCO_GL"]] if os.environ.get("MUJOCO_GL") else []) + ["egl", "osmesa"]:
        try:
            r = subprocess.run([sys.executable, "-c", probe], env=dict(os.environ, MUJOCO_GL=gl, PYOPENGL_PLATFORM=gl),
                               capture_output=True, timeout=60)
            if r.returncode == 0:
                return gl
        except Exception:
            pass
    return None


GL = _pick_gl()
if GL and GL != "cgl":
    os.environ["MUJOCO_GL"] = GL
    os.environ["PYOPENGL_PLATFORM"] = GL

from PIL import Image  # noqa: E402
from viam.components.camera import Camera  # noqa: E402
from viam.components.sensor import Sensor  # noqa: E402
from viam.logging import getLogger  # noqa: E402
from viam.media.video import CameraMimeType, NamedImage  # noqa: E402
from viam.module.module import Module  # noqa: E402
from viam.proto.common import ResponseMetadata  # noqa: E402
from viam.proto.component.camera import GetPropertiesResponse  # noqa: E402
from viam.resource.easy_resource import EasyResource  # noqa: E402
from viam.services.generic import Generic  # noqa: E402

from game import SKILL, Game  # noqa: E402
from render import SceneRenderer, TopDownRenderer  # noqa: E402

LOGGER = getLogger(__name__)
LOGGER.info("rendering backend: %s", GL or "2D top-down fallback")
FPS = 30
W, H = 1280, 720


class Table:
    """One shared game running forever in a background thread."""
    _inst = None

    @classmethod
    def get(cls):
        if cls._inst is None:
            cls._inst = Table()
        return cls._inst

    def __init__(self):
        self.lock = threading.Lock()
        self.jpeg: Optional[bytes] = None
        self.readings: Dict[str, Any] = {"phase": "starting"}
        self.pending: Dict[str, Any] = {}
        self.sabotage = "none"
        self.last_run: Dict[str, Any] = {"status": "no run yet"}
        self.fps = 0.0
        threading.Thread(target=self._loop, daemon=True).start()

    def _renderer(self, m):
        if GL:
            try:
                return SceneRenderer(m, W, H)
            except Exception as e:
                LOGGER.warning("3D rendering unavailable (%s); using the top-down view", e)
        return TopDownRenderer(m, W, H)

    def _loop(self):
        while True:
            try:
                self._run()
            except Exception as e:
                LOGGER.exception("game crashed, restarting: %s", e)
                time.sleep(1)

    def _run(self):
        """Physics runs in real time in this thread; frames are rendered in a second thread from
        snapshots, so a slow frame never stalls the game (MuJoCo releases the GIL while rendering)."""
        with self.lock:
            sab = self.sabotage
        g = Game(seed=int(time.time()) % 10000, sabotage=sab)
        snap = {"qpos": g.d.qpos.copy(), "t": g.t, "n": 0}
        stop = threading.Event()
        rt = threading.Thread(target=self._render_loop, args=(g, snap, stop), daemon=True)
        rt.start()
        wall0, sim0 = time.time(), g.t
        try:
            while True:
                with self.lock:
                    pend, self.pending = self.pending, {}
                if pend.get("reset"):
                    return                            # _loop starts a fresh game
                if "skill" in pend:
                    g.skill.update(pend["skill"])
                if "sabotage" in pend:
                    g.set_sabotage(pend["sabotage"])
                target = sim0 + (time.time() - wall0)
                if target - g.t > 0.25:               # fell behind: drop the backlog, stay live
                    wall0 = time.time() - (g.t - sim0)
                    target = g.t + 0.25
                while g.t < target:
                    g.step()
                with self.lock:
                    snap["qpos"] = g.d.qpos.copy()
                    snap["t"] = g.t
                    snap["n"] += 1
                    rd = g.readings()
                    rd["render_fps"] = round(self.fps, 1)
                    self.readings = rd
                if not rt.is_alive():
                    raise RuntimeError("render thread died")
                ahead = g.t - (sim0 + (time.time() - wall0))
                time.sleep(max(ahead, 0.002))
        finally:
            stop.set()

    def _render_loop(self, g, snap, stop):
        import mujoco
        rdata = mujoco.MjData(g.m)
        r = self._renderer(g.m)
        frames, fps_t0, last_n = 0, time.time(), -1
        while not stop.is_set():
            t0 = time.time()
            with self.lock:
                n = snap["n"]
                if n != last_n:
                    rdata.qpos[:] = snap["qpos"]
                    t = snap["t"]
            if n == last_n:
                time.sleep(0.003)
                continue
            last_n = n
            mujoco.mj_kinematics(g.m, rdata)
            try:
                img = r.frame(g, rdata, t)
            except TypeError:
                img = r.frame(g)
            buf = io.BytesIO()
            Image.fromarray(img).save(buf, format="JPEG", quality=85)
            with self.lock:
                self.jpeg = buf.getvalue()
            frames += 1
            if time.time() - fps_t0 > 2:
                self.fps = frames / (time.time() - fps_t0)
                frames, fps_t0 = 0, time.time()
            time.sleep(max(0.0, 1.0 / FPS - (time.time() - t0)))

    def get_readings(self):
        with self.lock:
            return dict(self.readings)

    def queue(self, **kw):
        with self.lock:
            self.pending.update(kw)


def _run_test(sabotage: str) -> Dict[str, Any]:
    """Run demo.py's PASS/FAIL checks headless (about 6 s) and package the result."""
    import contextlib
    import demo
    out = io.StringIO()
    t0 = time.time()
    with contextlib.redirect_stdout(out):
        code = demo.main(["--sabotage", sabotage])
    lines = out.getvalue().strip().splitlines()
    checks = [ln for ln in lines if ln.startswith("[")]
    failed = [ln for ln in checks if ln.startswith("[FAIL]")]
    passed = code == 0
    summary = ("PASS: ball physics, hollow cups, accuracy, self-calibration and referee all check out"
               if passed else "FAIL: " + "; ".join(f.replace("[FAIL] ", "") for f in failed[:2]))
    return {"passed": passed, "summary": summary,
            "metrics": {"run_time_s": round(time.time() - t0, 2), "checks_passed": len(checks) - len(failed),
                        "checks_total": len(checks), "sabotage": sabotage},
            "report": out.getvalue()}


class SimjamTest(Generic, EasyResource):
    """Judging service. {"command": "reset"} / {"command": "run"} / {"command": "status"},
    plus {"command": "sabotage", "mode": "red_frozen" | "none"} to make the next run fail."""
    MODEL: ClassVar = "simjam:cup-pong:simjam-test"

    @classmethod
    def new(cls, config, dependencies):
        self = super().new(config, dependencies)
        Table.get()
        return self

    async def do_command(self, command, *, timeout=None, **kwargs):
        t = Table.get()
        cmd = str(command.get("command", ""))
        if cmd == "reset":
            with t.lock:
                t.sabotage = "none"
                t.last_run = {"status": "no run yet"}
            t.queue(reset=True)
            return {"reset": True}
        if cmd == "sabotage":
            mode = str(command.get("mode", "red_frozen"))
            if mode not in ("red_frozen", "none"):
                return {"error": 'mode is "red_frozen" or "none"'}
            with t.lock:
                t.sabotage = mode
            t.queue(sabotage=mode)
            return {"sabotage": mode, "note": "the next run will FAIL" if mode != "none" else "back to normal"}
        if cmd == "run":
            with t.lock:
                sab = t.sabotage
            res = await asyncio.to_thread(_run_test, sab)
            res["live_game"] = t.get_readings()
            with t.lock:
                t.last_run = res
            return {k: v for k, v in res.items() if k != "report"} | {"report": res["report"]}
        if cmd == "status":
            with t.lock:
                last = dict(t.last_run)
            last["live_game"] = t.get_readings()
            return last
        return {"error": 'use {"command": "reset"}, {"command": "run"}, {"command": "status"} '
                         'or {"command": "sabotage", "mode": "red_frozen"}'}


class SceneCam(Camera, EasyResource):
    MODEL: ClassVar = "simjam:cup-pong:scene-cam"

    @classmethod
    def new(cls, config, dependencies):
        self = super().new(config, dependencies)
        Table.get()
        return self

    async def get_images(self, *, filter_source_names: Optional[Sequence[str]] = None,
                         extra: Optional[Dict[str, Any]] = None, timeout: Optional[float] = None,
                         **kwargs) -> Tuple[Sequence[NamedImage], ResponseMetadata]:
        t = Table.get()
        jpg = None
        for _ in range(200):
            with t.lock:
                jpg = t.jpeg
            if jpg:
                break
            await asyncio.sleep(0.05)
        if not jpg:
            buf = io.BytesIO()
            Image.new("RGB", (W, H), (14, 15, 22)).save(buf, format="JPEG")
            jpg = buf.getvalue()
        return [NamedImage(self.name, jpg, CameraMimeType.JPEG)], ResponseMetadata()

    async def get_point_cloud(self, *, extra=None, timeout=None, **kwargs):
        raise NotImplementedError("color video only")

    async def get_properties(self, *, timeout=None, **kwargs):
        return GetPropertiesResponse(supports_pcd=False, mime_types=[CameraMimeType.JPEG])


class Referee(Sensor, EasyResource):
    MODEL: ClassVar = "simjam:cup-pong:referee"

    @classmethod
    def new(cls, config, dependencies):
        self = super().new(config, dependencies)
        Table.get()
        return self

    async def get_readings(self, *, extra=None, timeout=None, **kwargs) -> Mapping[str, Any]:
        return Table.get().get_readings()

    async def do_command(self, command, *, timeout=None, **kwargs):
        t = Table.get()
        if "skill" in command:
            sk = {k: str(v) for k, v in dict(command["skill"]).items() if k in ("red", "blue")}
            bad = [v for v in sk.values() if v not in SKILL]
            if bad or not sk:
                return {"error": f'use {{"skill": {{"red": "pro", "blue": "rookie"}}}}; skills: {list(SKILL)}'}
            t.queue(skill=sk)
            return {"skill": sk}
        if "sabotage" in command:
            s = str(command["sabotage"])
            if s not in ("red_frozen", "none"):
                return {"error": 'sabotage is "red_frozen" or "none"'}
            t.queue(sabotage=s)
            return {"sabotage": s}
        if command.get("run_test"):
            import contextlib
            import demo
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = await asyncio.to_thread(demo.main, [])
            return {"result": "PASS" if code == 0 else "FAIL", "report": out.getvalue()}
        return {"error": 'try {"skill": {"red": "pro", "blue": "rookie"}}, {"sabotage": "red_frozen"}, '
                         'or {"run_test": true}'}


if __name__ == "__main__":
    asyncio.run(Module.run_from_registry())
