# Robot Cup Pong (Viam Robot Sim Jam)

![Robot cup pong running live on Viam](docs/cup_pong_demo.gif)

> [!IMPORTANT]
> ## Judges: quick Q&A
>
> **How do I test it?** On the machine's **simjam-test** card: `{"command": "reset"}` then `{"command": "run"}` -> `passed: true`, 10/10 checks (~8 s).
> Then `{"command": "sabotage", "mode": "red_frozen"}` + `{"command": "run"}` -> `passed: false`. `reset` restores it.
>
> **Is the self-adjusting "cheating"?** No, it's feedback, like a player watching where their miss went. The arm never
> sees its own hidden release error; it only sees where each throw went and infers the correction. The one simulator
> shortcut: it reads the ball's position from the physics engine; a real robot would need a camera to track it.
>
> **Is it reinforcement learning?** No, it's **self-calibration from feedback** (adaptive / iterative learning control).
> Each throw yields a precise miss vector (e.g. 4 cm short, 2 cm right); the arm shifts its next aim by 30% of it,
> throws steeper after a rim-out and flatter after a big distance miss. RL only gets "sank it or not" and needs
> thousands of tries; this converges in a handful.
>
> **Does it keep getting better?** It improves fast, then plateaus. Game 1 misses by ~8-13 cm on average; once the
> systematic error is learned it settles around 3-6 cm and ~40-45% sinks. What remains is fresh random variation every
> throw (launch noise ~6 cm/s for "pro"), which no correction can remove. Servo heat drift keeps moving the target, so
> the arm keeps correcting just to hold steady. A few points up or down over ~60 throws is chance, not decline.
>
> **Why the randomness?** It stands in for real arm variability: grip slip, servo tracking error, timing jitter,
> vibration. Tests use fixed seeds, so `run` is repeatable.
>
> **Limitations:** arms follow planned trajectories exactly (no torque limits or motor dynamics; servo heat is a simple
> drift model); the ball is released kinematically with a planned velocity, not flung by finger contact; no ball spin;
> water in cups is extra mass plus damping, not a fluid; CPU-only rendering; the ball is 44 mm (10% over regulation)
> for visibility.
>
> **Next steps for realism:** physics-driven joint control with torque limits, a per-joint thermal model, ball spin,
> and a vision-based ball tracker instead of ground truth.


Two Franka Emika Panda arms, **RED** and **BLUE**, play cup pong across an 8 ft table in MuJoCo.

- Before every game each arm takes cups off its **nested stack** on the side shelf and sets them on the
  **circled spots** on the table (a tight 3-cup triangle, rims ~2 mm apart, so a rim-out can drop into
  the next cup).
- The arms take turns. The thrower picks the ball out of its return tray, winds up and throws. The launch
  velocity comes from a drag-aware shooting search aimed at a standing cup, plus skill noise
  (`pro` / `club` / `rookie`).
- From release on, everything is physics: gravity, air drag (MuJoCo fluid model, k ~ 0.14 1/m), an
  ITTF-calibrated bounce (30.5 cm drop -> 25.7 cm), hollow cups built from 14 thin staves + a bottom
  disc, rim-outs, and cups that wobble or tip over.
- A sunk ball scores a point. The cup owner's arm carries the sunk cup (and any knocked-over cup) back
  onto its stack. First to clear the other side's cups wins the game; then the empty spots are re-racked
  and the next game starts, forever.

## For judges: reset, run, pass and fail

On the machine's **simjam-test** card (CONTROL tab), send these DoCommands:

| DoCommand | What happens |
|---|---|
| `{"command": "reset"}` | Restarts the live game (fresh racks, scores, learning) and clears sabotage. Returns `{"reset": true}` |
| `{"command": "run"}` | Runs the PASS/FAIL test (~8 s, headless, the live game keeps playing). Returns `passed`, a one-line `summary`, `metrics` (run time, checks passed) and the full report |
| `{"command": "status"}` | The last run's result plus the live game's referee readings |
| `{"command": "sabotage", "mode": "red_frozen"}` | Freezes the red arm, in the live game and the next run: red can't throw, so the next `run` **FAILS**. `reset` undoes it |

Expected: `reset` -> `run` gives `passed: true` (10/10 checks). `sabotage` -> `run` gives `passed: false`.
`reset` -> `run` passes again. Watch **scene-cam** with the stream set to **Live**.

What a passing run checks:
1. Ball physics: a 30.5 cm drop bounces to 23-26 cm (ITTF).
2. Cups: a ball dropped in stays in; a 0.3 N push at the rim tips a cup and the referee sees it down.
3. Skill: a pro thrower sinks at least 25% of 12 seeded throws; a rookie sinks fewer.
4. Self-calibration: an arm with a 6% / 1.5 deg release error cuts its miss distance by more than half in 10 throws.
5. Referee: a sink scores +1 and the cup is cleared; a knocked-over cup is cleared; clearing all cups wins.

## Run it

```bash
pip install -r requirements.txt
python demo.py                          # PASS/FAIL test, ~5 s, exit code 0/1
python demo.py --sabotage red_frozen    # red arm frozen -> red can't score -> FAIL
python demo.py --video cup_pong.mp4 --seconds 60   # also record a video (needs EGL/OSMesa or macOS)
```

## Learning from every throw

Each arm's release is slightly miscalibrated (a hidden speed gain and aim yaw error, as on a real robot),
so the planner's first throws miss in a consistent direction. After every throw the arm measures where
the ball crossed rim height relative to the cup it aimed at (long/short, left/right) and shifts its next
aim point by 55% of that error. A rim-out makes it throw a steeper arc next time; a big distance miss
flattens the arc again. The scoreboard shows each arm's current arc and learned aim correction, and the
ticker explains each miss from the ball's first contact with anything (cup, table, floor): how far the ball's
centre was from fitting through the target cup's opening, e.g. "RED rims out: hit the rim, 2.5 cm long of the opening". `demo.py` checks that a
deliberately miscalibrated arm cuts its miss distance by more than half within 10 throws.

### Accuracy by game

The scoreboard shows each arm's sink rate and average aim error per game (`G1 33% · 10 cm`), and the
referee reports `red_accuracy_by_game_pct` / `red_avg_miss_cm_by_game` (and blue). Typical run: game 1
misses by 8-13 cm on average and sinks 15-40%; once calibrated the arm settles at about 3-6 cm and
50-75%, limited by its skill noise. It improves fast, then plateaus; it does not get better forever.

## Overall accuracy and servo heat

The scoreboard also shows each arm's overall sink % and average aim error over all games (`all 52% · 5 cm (48)`).
Each throw heats the arm's servos a little (+0.4% release speed and 0.1 deg pull per throw since the
last cool-down, up to 12); the arms cool down by 60% while the cups are re-racked. The self-calibration
has to keep tracking that drift, the way a real arm's calibration wanders as its motors warm up.

## Viam module `simjam:cup-pong`

| model | API | what it does |
|---|---|---|
| `simjam:cup-pong:scene-cam` | camera | live 1280x720 anti-aliased JPEG stream: 3/4 view from above + "cup cam" close-up inset of the target rack of the game with a scoreboard (use **Live** in CONTROL) |
| `simjam:cup-pong:referee` | sensor | `red_points`, `blue_points`, `red_cups_left`, `blue_cups_left`, `games_red`, `games_blue`, `turn`, `last_throw`, `throws`, `phase`, `red_arc_deg`, `red_aim_fix_cm` (and blue), `render_fps` |

Referee `DoCommand`:

```json
{"skill": {"red": "pro", "blue": "rookie"}}
{"sabotage": "red_frozen"}      // or "none"
{"run_test": true}              // returns PASS/FAIL and the report
```

Machine config (also in `machine-configs/cup-pong.json`):

```json
{
  "modules": [{ "type": "registry", "name": "hackathons_cup-pong", "module_id": "hackathons:cup-pong", "version": "latest" }],
  "components": [
    { "name": "scene-cam", "api": "rdk:component:camera", "model": "hackathons:cup-pong:scene-cam", "attributes": {} },
    { "name": "referee",   "api": "rdk:component:sensor", "model": "hackathons:cup-pong:referee",   "attributes": {} }
  ],
  "services": [
    { "name": "simjam-test", "api": "rdk:service:generic", "model": "hackathons:cup-pong:simjam-test", "attributes": {} }
  ]
}
```

## Files

- `scene.py` – table, cup spots, hollow cups, ball, two Pandas (`MjSpec.attach`)
- `game.py` – arm motion (DLS IK + minimum-jerk joint trajectories), throw planner, rack setup,
  referee, scoring, endless game loop
- `render.py` – camera + scoreboard overlay (shadows/reflections off for GPU-less machines), 2D fallback
- `demo.py` – PASS/FAIL test
- `src/main.py` – Viam module (camera + sensor), `run.sh` entrypoint
- `fonts/` – DejaVu Sans Bold for the scoreboard (free license, see `fonts/LICENSE-DejaVu.txt`)
- `sim_panda/` – Franka Panda from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)
  (Apache-2.0, see `sim_panda/LICENSE`); collision meshes removed and visual meshes decimated for
  CPU rendering

## Design notes

- The throw is an underhand lob: the hand swings on a circular arc around a "shoulder" point and releases
  the ball when the arc's tangent matches the planned launch direction, then follows through.
- The arms are driven kinematically along planned trajectories (they don't collide with anything), which
  keeps their motion smooth and exact; held cups and the held ball are attached kinematically to the
  gripper. The ball and cups are free bodies the rest of the time.
- Cups hold ~50 ml of water (as in real cup pong), modelled as extra mass in the cup bottom, plus damping
  once the ball is down in the cup. Empty 12 g cups fell over at almost every touch.
- Ball in cup = ball centre inside the cup wall, below the rim, nearly at rest for 0.3 s. Cup down =
  tilted more than 50 deg or off the table.

License: Apache-2.0.
