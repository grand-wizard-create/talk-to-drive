# Talk to Drive

Tell your iRobot Create 2 (iRobot's educational robot) or your Pepper where to go in plain words, for example
"go to the kitchen door and stop". Each step it looks with a camera, a vision model picks one short, slow move,
and the robot does it and stops before it looks again. It can remember named places during a run and head back
to them. Preview: tested only with a stand-in model and simulated robots, not yet run on a real robot.

It is Scout plus named places: Scout's step loop and limits (speeds, move lengths, leash, step, time and turn
limits), with a few more actions. Where it differs from Scout, "Safety" says so.

## What it does

1. You type a mission. The robot is still.
2. The app takes one picture from the camera and sends it, with the mission, the places saved so far and the
   last four steps, to a vision model (Claude Opus via OpenRouter, at low reasoning effort; Claude Haiku if Opus
   fails). While the model thinks (seconds per step) the robot stands still and the log says "Looking...".
3. The model answers with exactly one of these actions, as JSON:

   | Action | What the app does |
   |---|---|
   | `observe` | takes another picture, no motion |
   | `move` (distance) | drives straight ahead 0.05 to 0.5 m at 0.12 m/s |
   | `turn` (angle) | turns on the spot 10 to 180 degrees, either way |
   | `save_place` (name) | remembers where the robot is now under that name (see "Places") |
   | `list_places` | shows the places in more detail at the next step |
   | `navigate_to` (name) | heads for a saved place (see "Places") |
   | `stop` | ends the mission here, without success |
   | `finish` | ends the mission: done |

4. The app runs the move itself, inside the robot's limits, stops, waits half a second and goes back to step 2.

The model never sends a speed: it picks an action and, for `move` and `turn`, a number the app checks. A number
outside the limits, or a move the rules forbid, is not done, and the model is told why at the next step. The
actions are a fixed list in the app's own JSON answer (not MCP, and not a tool-calling protocol).

Missions run one after another in the same run, and the places stay until the run ends. Each mission's steps
(actions, what the model saw, cost) are saved in the app's data folder under `runs/<date-time>/mission.json`.
No pictures are saved.

### Places

- **iRobot Create 2: odometry places.** `save_place` keeps the robot's position by its wheel odometry, and the
  picture it saw there. `navigate_to` turns the robot to face the place, or drives one leg of at most 0.5 m
  toward it, or, once within 15 cm of it by the odometry, turns to face the way it faced when the place was
  saved; then it looks again. The model repeats `navigate_to` until the app says it is there, and checks the
  picture before `finish`. Wheel odometry drifts, more on turns, so "there" is
  approximate: expect to be off by several centimetres after a few moves, more after many turns.
- **Pepper: photo landmarks only.** This engine gives the app no position for Pepper, so a Pepper place is the
  picture only. `navigate_to` moves nothing: the place's picture goes with each later step, and the model turns
  to look for that view and moves toward it. It is "turn and look for it", not a return to a position.

## What it runs on

- **iRobot Create 2**, with its USB serial cable and a USB webcam low on its front (see "Where the camera goes").
  Odometry places; its bumpers and cliff sensors stop it. **Not yet run on a real robot.**
- **Pepper 1.8**, with its own head camera. Photo-landmark places only; it relies on Pepper's own safety (see
  "Pepper's own safety"). **Not yet run on a real robot.** The engine's Pepper driver (LibQi's `qi`) needs
  Python 3.12 on a Mac with Apple silicon (macOS 13 or later) or on Linux x86_64.
- An OpenRouter key (or `rehearse`, which needs none).

No other robot. There is no simulated Create 2 or Pepper to choose in Robot App Store.

## What was tested

All on a Mac, on 2026-12-14, with no camera, no microphone, no real robot and no real model:

- The tests run the app on a simulated Create 2 (a small 2D simulator shaped like the engine's Create 2, with
  walls, boxes, bumpers and cliffs), on a simulated Pepper (shaped like the engine's Pepper driver, with no
  odometry), and on the engine's real Create 2 driver talking to a fake robot on a pseudo-terminal. Pictures are
  drawn. The model is the SDK's stand-in OpenRouter on this computer, so no real model was called.
- They cover every move at the edges of the limits on both robots, every `navigate_to` leg from a grid of
  poses, reading the model's answer, the leash (backing up, and Pepper moves cut short by typed `stop`), the
  bump and cliff stops (and a lifted or no-longer-Safe robot while the model thinks), the mission and run
  budgets, Stop and typed `stop` while the model is answering, a model that fails or never answers, the
  `--binding` files below, and the rehearsal on both robots.
- **It has not yet run on a real Create 2 or a real Pepper**, with a real camera, or with a real model call.
  How long a step takes, what it really costs, and how well it finds things are not measured yet.
- The test machine has no OpenCV, so pictures went to the model as PNG. A real install with the camera extra
  sends JPEG; that path has not run yet.

## What you need

- **Create 2:** a USB webcam taped low on the front, facing straight ahead; the Mac strapped on top (a 13 or 14
  inch laptop fits); a clear room, with no stairs or drops within 2 m of the start; a charged battery (it won't
  start below 20%).
- **Pepper:** a clear room, Pepper charged (20% or more), its collision protection checked as on.
- Something to go to: a door, a chair, a big colourful box, within about a metre of where the robot starts.

### Where the camera goes (Create 2)

Tape the webcam **low on the front of the robot, facing straight ahead**, level and centred, with its cable
taped away from the wheels. The model judges distance from the picture, and a low camera sees what the robot
would hit. **Ride the Mac on the robot, with no cable to a table**: the Create 2 has no command timeout, so if
the serial cable came out it would keep its last command until its own safety stopped it.

## What it costs

OpenRouter bills each step. Before each step the app holds back the most that step could cost, priced at
OpenRouter's list as of 2026-10-30 for Opus ($4 and $20 per million tokens in and out; check the live price,
as the SDK's own price table has no Opus) and the SDK's table for Haiku ($0.10 and $0.50), counting a full
answer from Opus and one from Haiku after it, and the longest prompt the app can build (about 5,000
characters: a long mission, ten places described in full, four steps of history):

- **about $0.06 per step at most**, with one picture or with two (heading for a place);
- each mission has a budget of **$1.00**: at those worst-case figures that is **at least 15 steps** (a mission
  has at most 25);
- each run has a budget of **$3.00**.

What a step really costs is likely much less (Opus at low effort usually writes far fewer than the 2,000 tokens
the worst case assumes), but it has **not been measured**: the step lines in the log and `mission.json` show
OpenRouter's own figure for each step once it runs for real. Give the key a credit limit.

## Use it from Robot App Store

1. My robots: add the Create 2 (Plugged in with USB, `/dev/cu.usbserial-...`, Create 2) and pick the webcam
   under Cameras; or add Pepper (by its IP address: press the button behind its head to hear it).
2. Settings, API keys: add your OpenRouter key and pick it for this app's "model" slot.
3. For Pepper only: check its collision protection (see "Pepper's own safety"), then put
   `{"pepper_collision_protection_checked": true}` in the app's `settings.json`.
4. Choose the robot and click Run. When the log says "Ready", type a mission, for example
   `go to the door and stop`, or `remember this spot as desk`, then later `go back to desk`.
5. Keep a hand near Stop. The log shows one line per step, for example (the format only; these numbers are not
   measured):

   ```
   step 2 | model anthropic/claude-opus-5.5 | 6.1 s | ~$0.022 | sees: A chair on the left, a door ahead. | action: turn +30 degrees
   ```

## Use it from a terminal

```bash
monorobot pull grand-wizard-create/talk-to-drive
monorobot robot bind irobot_create2 --kwarg port=/dev/cu.usbserial-<id>
export OPENROUTER_API_KEY=...        # your key; never written to the app's folder
monorobot start talk-to-drive
```

Then write a mission into `request.txt` in the app's data folder; each save is one mission.

robot.yaml opens camera 0 as `front_cam`, which is often the Mac's own. To pick the webcam, give its number
from `monorobot device scan` in a run settings file, for example `create2.yaml`, and start with
`monorobot start talk-to-drive --binding create2.yaml`:

```yaml
robots:
  irobot_create2:
    kwargs: {port: /dev/cu.usbserial-<id>}
devices:
  front_cam:
    kwargs: {device_index: 1}
```

For Pepper, use a run settings file such as `pepper.yaml` (Pepper uses its own head camera, so it leaves the
webcam out) with `monorobot start talk-to-drive --binding pepper.yaml`:

```yaml
run:
  robot_type: softbank_pepper
robots:
  softbank_pepper:
    kwargs: {ip: <Pepper's address>}
devices: {}
```

Don't edit the app's own `robot.yaml`: an update replaces it.

## Rehearse

Set `{"rehearse": true}` in `settings.json` and type anything. With no camera, no key and no model call, the
robot runs a fixed mission: save the place "start", turn 45 degrees left, turn 90 degrees right, `navigate_to`
"start", finish. On the Create 2 the `navigate_to` turns it back to the start heading by the odometry; on
Pepper it moves nothing (a photo landmark). A rehearsal only turns on the spot: it never drives forward or back.

## Settings

`settings.json` in the app's data folder, every key optional; a wrong value keeps its default, with a warning:

```json
{"rehearse": false, "mission_budget_usd": 1.0, "run_budget_usd": 3.0, "pepper_collision_protection_checked": false}
```

`mission_budget_usd` is 0.05 to 1.00; `run_budget_usd` is 0.05 to 10.

## Safety

The rails, all in the app:

- **Slow and short.** Every drive is 0.12 m/s; every turn 0.6 rad/s on the Create 2 and 0.5 rad/s on Pepper.
  The app refuses to send anything over 0.15 m/s or 0.8 rad/s. No drive is longer than 0.5 m, and none runs
  long enough to pass 0.55 m at its speed, even if the odometry is wrong.
- **Still while it thinks.** The robot never moves while the model is answering: each move ends, the robot
  stops, and only then is the next picture taken.
- **No blind reverse.** The camera faces forward, so the robot doesn't back up, except 0.1 m on the Create 2
  right after a bump (the app's own 10 cm back-off, and then one more 0.1 m if the model asks). Pepper never
  backs up.
- **A leash.** No drive, forward or back, may end more than 1.2 m from where the run started: by the wheel
  odometry on the Create 2; on Pepper by an estimate from the moves it was sent, a move cut short (typed
  `stop`, a new mission) counted for the time it ran (this engine gives no Pepper odometry, so on Pepper the
  leash is approximate).
- **Time limits.** Each move has a time limit, and a separate guard stops the wheels if a move ever outlives
  it. On the Create 2 a move that ends by its time limit less than half done ends the mission (something in
  the way).
- **The Create 2's sensors.** In Safe mode its firmware stops the wheels at a cliff, a wheel drop or the
  charger. With the engine's sensor readings, the app also stops at once on a bump and backs off 10 cm (three
  bumps end the mission), and ends the run at a cliff, a wheel drop or anything but Safe mode, checked while
  each move runs and again just before each move is sent. Odometry that is out of date ends the run.
- **Budgets.** A mission ends after 25 steps or 4 minutes, at a fourth turn in a row with no drive forward
  (`navigate_to`'s turns count), after 4 steps in a row that move nothing, or before a step that could pass its
  budget. A run ends after 15 minutes.
- **Where it differs from Scout.** The speeds, caps, leash, step, time and turn limits above are Scout's,
  except: a move may be any length from 0.05 to 0.5 m and a turn any angle from 10 to 180 degrees (Scout: 0.25
  or 0.5 m, 30 or 90 degrees); Pepper turns at 0.5 rad/s; each model call has up to 2,000 tokens (Scout:
  3,000), so that $1 covers at least 15 steps; a mission also ends after 4 steps in a row that move nothing,
  and before a step that could pass its $1 budget (Scout has a run budget only); and `navigate_to` can drive
  legs and turns toward a saved place on the Create 2.
- **Answers it can't use.** One retry with the robot still; a second ends the mission. A refusal, a network or
  model failure, a missing picture, or a model that takes over 60 seconds also ends it, and the log says why.
- **The model's rules.** Its instructions (written for this app) tell it to keep about half a metre from
  anything ahead and about a metre from people, to turn away from stairs, drops, cables and fragile things, and
  never to claim it has arrived where it can't see. A model can get these wrong: the rails above don't depend
  on it.

### Stop

- **Stop in Robot App Store** (or Space or Esc), or Ctrl+C in a terminal: the wheels stop at once, a model call
  under way is cut, and nothing the app sends after that moves the robot. On Pepper the engine's Stop also
  drops its stiffness: it goes limp where it is.
- **Typing `stop`** ends the mission: the robot stops and waits for the next mission.
- If the Create 2 still moves (the cable came out), pick it up: its wheels drop and Safe mode stops them.

### Pepper's own safety

This app relies on Pepper's own collision protection (NAOqi's safety reflexes, which slow or stop the base near
obstacles) as well as its own limits. This engine can't read that setting, so the app can't check it: before
the first run, check in Pepper's settings (or Choregraphe) that its collision protection is on, then set
`pepper_collision_protection_checked` to `true` in `settings.json`. Until then the app refuses to drive Pepper,
and each run logs that the check was made by a person. Pepper's driver caps its base at 0.35 m/s; this app
drives it at 0.12 m/s.

## Privacy

Each picture goes to OpenRouter and the model provider. The model is told to say only that a person is there,
never who; a model can still get that wrong. Don't run it where people haven't agreed to be filmed.

## Limits

- **Not yet run on a real robot.** Everything above was tested with stand-ins and simulation only.
- It is slow: it stops to think every step (seconds per step, not measured yet).
- No map, no lidar: one picture per step and the last four steps remembered. It can miss things behind it or
  get lost. A large target about a metre away works best.
- Places are approximate: the Create 2's by drifting wheel odometry, Pepper's by eye only.
- The leash is by odometry (Create 2) or by an estimate (Pepper), not a fence: clear the room.
- The camera sees only ahead; a dark or blurry picture makes poor choices.
- Places are forgotten when the run ends.

## Credits

Tool set and safety defaults inspired by Unitree RobotSkills' g1d-r1d-navigation skill
(https://github.com/unitreerobotics/unitree_robotskills/tree/8385ad7/skills/g1d-r1d-navigation, commit 8385ad7,
Apache-2.0). No code was copied. Not affiliated with or endorsed by Unitree. Their skill targets the wheeled
R1-D/G1-D with lidar and SLAM and was tested there; this app is an independent, camera-only reimplementation: no
lidar reflex, no map, slow (seconds per step), approximate when returning to places.

That link is the action vocabulary only (observe, move, turn, stop, save_place, list_places, navigate_to) and
the kinds of safety limits; the prompt and the code here are our own, and the limit values are Scout's (see
"Where it differs from Scout").

Built from Scout, our own Create 2 app (Apache-2.0), whose step loop and limits it keeps. Scout is not in the store
yet; once it is, this app will be listed as its remix.

## License

Apache License 2.0. See `LICENSE` and `NOTICE`.
