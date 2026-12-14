# Scout

Give the iRobot Create 2 a mission, such as "find the red backpack", and it looks for it in short,
slow steps. Each step, a vision model looks at the picture from the camera on the robot's front and
picks the next move from a short list of seven. Scout runs that move itself, inside the robot's
limits, then looks again. When the item is in front of it, the robot stops, plays a short tune and
shows DONE on its display.

## What it runs on

- The iRobot Create 2, with its USB serial cable.
- A camera, which it needs. See "Where the camera goes".
- An OpenRouter key. OpenRouter bills you for each step, a few cents each.
- The Mac riding on the robot, strapped down (a 13 or 14 inch laptop fits). Not on a table with a
  long cable: see "Where the camera goes" for why.

## How it works

1. The robot is stopped. Scout takes the newest camera picture.
2. It sends the picture, the mission and the last three steps to the model through OpenRouter.
   While the model thinks (a few seconds), the robot stays still and the log says "Looking...".
3. The model answers with one of these, and nothing else:

   | Answer | What Scout does |
   |---|---|
   | `forward_short` | drives 0.25 m forward |
   | `forward_long` | drives 0.5 m forward |
   | `back` | drives 0.1 m backward, only right after a bump; at any other time it isn't done |
   | `turn_left_30`, `turn_right_30` | turns 30 degrees on the spot |
   | `turn_left_90`, `turn_right_90` | turns 90 degrees on the spot |
   | `found` | stops, plays a tune, shows DONE, and ends |
   | `give_up` | stops and ends |

4. Scout drives at 0.12 m/s or turns at 0.6 rad/s, measuring the move with the wheel encoders,
   stops, waits half a second, and goes back to step 1.

The model never sends a speed, a distance or an angle: it picks a name from the list. Scout
says what the model sees in the log, speaks the model's short sentence through the Mac's voice,
and beeps on the robot at each step.

Default model: `anthropic/claude-opus-5.5` at reasoning effort `low`. If it fails or times out,
Scout asks `anthropic/claude-haiku-5.5` once.

## The rails

- **Slow and short.** Every drive is 0.12 m/s and every turn 0.6 rad/s (the robot can do 0.5 m/s
  and 4.25 rad/s). Scout refuses to send anything over 0.15 m/s or 0.8 rad/s. No move is longer
  than 0.5 m by the wheel odometry, and no drive runs long enough to go past 0.55 m at its speed,
  even if the odometry is wrong.
- **Backing up is blind**, because the camera faces forward and the cliff sensors are on the
  front half. So `back` is 0.1 m and runs only right after a bump; otherwise Scout doesn't do it
  and tells the model.
- **A leash.** No drive may end more than 1.2 m from where the run started, by the wheel
  odometry. A new `ask` during the run doesn't move that point. The model is told when a move was
  refused for that.
- **Each move has a time limit**: 1.5 times its expected time plus 0.5 s, and for a drive at most
  4.3 s (3.6 s for 0.25 m, 4.3 s for 0.5 m). A separate guard stops the wheels if a move runs past
  its limit: a turn a second later, a drive before it could reach 0.55 m.
- **Odometry it can't trust stops it.** Out of date (the robot's process stopped sending it) or not
  a number: the wheels stop and the mission ends.
- **Budgets.** A mission ends after 25 steps or 4 minutes. A run ends after 15 minutes. Model
  spend per run is capped at $2.00 by default. Before each step Scout holds back the most that step
  could cost (about $0.08 with the default models), and counts every attempt that may have been
  charged, so a run never goes past its cap.
- **No dithering.** A fourth turn in a row with no forward move ends the mission.
- **Unknown answers stop it.** An answer that isn't one of the nine gets one retry, with the
  robot still. A second one ends the mission: "I couldn't decide, so I'm not moving." A refusal, a
  network or model failure, a missing camera picture, or a model that takes over a minute also
  ends it, and Scout says why.
- **Blocked means stop.** A move that ends by its time limit with less than half of its way done
  ends the mission: something is in the way, or the robot's own safety stop fired.
- **Battery.** Scout won't start below 20%.
- **Stop** in the window, or Ctrl+C in a terminal, stops the wheels at once.

## Safe mode and the bumpers

The engine always runs the Create 2 in **Safe mode**. In Safe mode the robot's own firmware stops
both wheels at a **cliff** (a drop such as a stair), on a **wheel drop** (the robot lifted), or
on the **charger**, and the robot drops to Passive mode. **A bump does not stop it**: the bumper
is only a switch, and the robot keeps pushing until it is told to stop.

What Scout does about bumps depends on the engine:

- **With the engine as it is today (0.3.2), Scout can't read the bumpers.** The robot's sensors
  don't reach an app through the robot's own process. Scout then relies on Safe mode, the low
  speed and the short moves. A forward move into a wall pushes for at most its time limit (up to
  4.3 s at 0.12 m/s), then Scout stops it and ends the mission because the move fell short. If
  the wheels slip and keep counting, the push lasts as long as the move would have (up to about
  4.2 s). The Create 2's bumper is built for that, but it is a push. Also, if the robot is lifted
  or meets a cliff while it is standing still, the next move switches Safe mode back on; the
  firmware stops it again at once if the drop is still there.
- **With the engine update that passes the robot's sensors to apps** (`get_sensors()`, branch
  `feat/create2-sensors`), Scout says "Bumpers: readable" at the start, and then:
  - on a bump it stops at once, backs off 10 cm, and tells the model next step. Three bumps end
    the mission. It won't drive forward while the bumper is pressed;
  - at a cliff or a wheel drop it ends the mission without driving again;
  - it won't drive at all unless the robot is in Safe mode (on the charger, for example).

The start of the run log says which of the two you have.

## Where the camera goes

Tape a USB webcam **low on the front of the robot, facing straight ahead**, level, centred, with
its cable taped down so it can't reach the wheels. Low matters: the model judges distance from
the picture, and a camera close to the floor sees what the robot would hit. The Mac's own
camera, with the Mac strapped on top and the lid upright, also works, but it sees over low
things.

**Ride the Mac on the robot, with no cable to a table.** The Create 2 has no command timeout: if
the serial cable is pulled out, the robot can't hear the stop, and it keeps the last drive command
until it hits something or Safe mode stops it at a drop. Strapped on top, the Mac and the robot
move together and nothing can pull the cable.

## Setup, once

1. **The key.** Create an OpenRouter key with a credit limit of $10 to $20. Write it once, in
   zsh, with nothing shown on screen:

   ```bash
   mkdir -p -m 700 ~/.monorobot/secrets
   (umask 077 && read -rs "key?Paste your OpenRouter key, then press Return: " && printf '%s' "$key" > ~/.monorobot/secrets/openrouter.key); echo
   ```

   Check it: `ls -l ~/.monorobot/secrets/openrouter.key` must start with `-rw-------`. Scout
   refuses a key file that anyone else can read, and says how to fix it (`chmod 600 ...`).
   In a terminal run, `OPENROUTER_API_KEY` works too and comes first (Robot App Store doesn't
   pass your environment variables to apps, so there the file is the way). The key stays in memory,
   is never logged, and never goes into the app's package. Apps on this Mac are not sandboxed,
   so another app you install could read the file: give the key a credit limit.

2. **The `ask` helper.** The window can't pass a sentence to an app yet, so the mission goes in a
   file. Add this to `~/.zshrc`:

   ```bash
   ask() { mkdir -p ~/.monorobot/data/scout && printf '%s\n' "$*" > ~/.monorobot/data/scout/request.txt; }
   ```

   Then `ask find the red backpack` sets the mission. Scout reads it when the run starts, and a
   new `ask` during a run replaces the mission after the step under way.

3. **The robot in Robot App Store.** My robots, Add, Plugged in with USB. Pick
   `/dev/cu.usbserial-...` and Create 2, then Check (it says it can't check this robot), then
   Save anyway. Then Cameras: pick the webcam, and check the preview shows the floor ahead.

4. **Install Scout.** From the store, or from a package file:
   `monorobot install scout-0.1.0.mrbot`.

## Run it from Robot App Store

```bash
ask find the red backpack
```

Then choose the Create 2 and click Run. Keep a hand near Stop. The log shows one line per step:

```
step 2 | model anthropic/claude-opus-5.5 | 6.1 s | 1,412 in / 803 out tokens | ~$0.022 | sees: A chair on the left, a door ahead. | action: turn_left_30 | says: "Let me look left."
```

## Run it from a terminal

```bash
monorobot robot bind irobot_create2 --kwarg port=/dev/cu.usbserial-<id>
ask find the red backpack
monorobot start scout
```

In a terminal run the camera comes from the app's own `robot.yaml`
(`~/.monorobot/apps/scout/robot.yaml`): set `device_index` under `front_cam`'s `kwargs` to the
webcam's number from `monorobot device scan`, for example
`kwargs: {device_index: 1, resolution: [1280, 720]}`. Index 0 is often the Mac's own camera.

## Stop it

In Robot App Store, click Stop (or press Space or Esc): the wheels stop at once and nothing the
app sends after that moves the robot. In a terminal, press Ctrl+C: the wheels stop and the app
ends. If anything looks wrong, press Stop first. If the robot still moves (the cable came out,
say), pick it up: its wheels drop and Safe mode stops them.

## Settings (optional)

`~/.monorobot/data/scout/settings.json`, every key optional:

```json
{"model": "anthropic/claude-opus-5.5", "fallback_model": "anthropic/claude-haiku-5.5",
 "effort": "low", "max_cost_usd": 2.0, "speak": true, "mission": "find the red backpack"}
```

`effort` is `low`, `medium` or `high`. `max_cost_usd` is at most 20. A bad value is ignored with
a warning. If the pauses are too long, try `"model": "anthropic/claude-haiku-5.5"`.

`SCOUT_OPENROUTER_URL` is a test hook only, for Scout's own tests: Scout honours it only for a
loopback `http://` address (a stand-in server on this Mac) and ignores anything else. Robot App
Store never passes it to an app.

## Desk checklist (first time on the robot)

1. Clear a circle of floor 1.5 m in radius around where the robot starts, with no stairs or drops
   within 2 m. Why: Scout ends every drive within 1.2 m of the start by the wheel odometry, the
   robot is 0.34 m wide, and odometry drifts, more on turns. Take the robot off its charger.
2. Check the battery is charged (Scout refuses below 20%).
3. Strap the Mac on top: no cable to a table (see "Where the camera goes"). Tape the webcam low
   on the front, facing forward, level. Tape the cables away from the wheels.
4. Plug the serial cable into the robot's round port and the Mac. Press the robot's power
   button.
5. In the window: My robots, Add, Plugged in with USB, `/dev/cu.usbserial-...`, Create 2, Check,
   Save anyway. Cameras: pick the webcam. The preview shows the floor ahead.
6. Run `ls -l ~/.monorobot/secrets/openrouter.key`: it starts with `-rw-------`.
7. Put a big, colourful target (the red backpack) on the floor about 1.3 m straight ahead.
8. `ask find the red backpack`, then Run, hand near Stop. In the log, check in order:
   "Battery N%.", the "Bumpers:" line, "Model anthropic/claude-opus-5.5 at effort low",
   "OpenRouter key works: $X.XX of credit left on it.", "Mission: ...", "step 1 | Looking...",
   then a step line, a beep and one short move.
9. Check one move with a tape measure: after `forward_short` the log says "drove 0.25 m" and the
   robot moved about 25 cm; after a 90 degree turn it faces about 90 degrees away. Note any
   difference.
10. Press Stop during a move: the wheels stop at once. Run again and press Stop during
    "Looking...": the run ends and nothing moves.
11. Let a mission run to the end. Write down the steps it took, whether it found the target, the
    seconds per step and the cost per step from the step lines.
12. Then put the target to the side, then behind the robot, so it has to turn to find it. Keep
    it within about 1.3 m of the start: Scout won't drive further.
13. With the sensor update installed only: "Bumpers: readable" at the start. Press the front
    bumper by hand during a forward move: the robot stops and backs off 10 cm.

## Honest description

> "A frontier vision model, picked through OpenRouter with the user's own key, looks at the
> camera picture and the mission and picks the next move from seven short moves the app
> defines. The app runs every move, slowly, inside the robot's limits, and looks again after
> each one. The robot stops itself at edges."

Say the numbers you measured: seconds per step, cost per step, and how many missions found the
target. Don't say "autonomous navigation", "mapping", "zero-shot robot control", "end-to-end",
"the model controls the motors", or "safe around people": name the rails instead.

## Limits

- It is untested on a real Create 2 so far. The tests run on a simulated Create 2 and on a fake
  robot behind the real driver.
- One picture per step, no map, and only the last three steps remembered. It can miss things
  behind it or get lost. A large, colourful target about 1 m away works best.
- It stops to think every step: a few seconds each (not measured yet). Say "it stops to think"
  up front.
- Odometry comes from the wheels alone and drifts, more on turns. The 1.2 m leash is by
  odometry, not a fence, so the target has to be close.
- It can't back up except right after a bump, so in a corner it turns.
- Without the sensor update it can't feel a bump (see "Safe mode and the bumpers").
- The camera sees only what is ahead, and a dark or blurry picture makes poor choices.
- The model is told to say only "a person" about people; a model can still get that wrong.
- The mission comes from the `ask` helper in a terminal, not from the window.
- Speaking needs macOS (`/usr/bin/say`); elsewhere it only logs.
- The cost line is OpenRouter's own figure when it sends one, else an estimate from the token
  counts.

## License

Apache License 2.0. See `LICENSE`.
