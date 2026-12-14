"""Scout on a fake Create 2: its moves, its caps, its guards, its endings, and its Stops.

Most tests run the app tick by tick on ``FakeCreate2`` (a 2D simulator shaped like the robot's
proxy) with a scripted model and a hand-moved clock. Some run it under the SDK's own ``run()``
with real time and threads. The last ones run the real Create 2 adapter on a pseudo-terminal
with a fake robot behind it, in this process and through ``monorobot start``.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
import yaml

from .conftest import (
    APP_DIR,
    FAKE_KEY,
    HAIKU,
    OPUS,
    Box,
    FakeBrain,
    FakeCamera,
    FakeClock,
    FakeCreate2,
    FakeCreate2WithSensors,
    LineReader,
    Scripted,
    StandIn,
    Waiter,
    answer_json,
    ask,
    completion,
    copy_app,
    engine_has_sensors,
    fake_create2_tty,
    make_app,
    run_ticks,
    sandbox_env,
    still_while_thinking,
    write_settings,
)

TICKS = 20 * 60 * 5          # five minutes at 20 Hz: more than any mission takes


def _setup(main, script, *, robot_cls=FakeCreate2, mission="find the red backpack", **robot_kwargs):
    clock = FakeClock()
    robot = robot_cls(clock, **robot_kwargs)
    brain = FakeBrain(main, script)
    if mission:
        ask(main, mission)
    return make_app(main, robot, brain, clock), robot, brain, clock


def _run(app, clock, n=TICKS, **kwargs):
    return run_ticks(app, clock, n, each=still_while_thinking, **kwargs)


def _drives(robot):
    return [args for _, name, args in robot.calls if name == "move_base"]


def _ended(caplog) -> str:
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Mission ended:")]
    assert len(lines) == 1, lines
    return lines[0]


# --------------------------------------------------------------------------- setup


def test_needs_a_create_2(main):
    app, robot, _, clock = _setup(main, [])
    app.config.robot.type = "hf_so101_follower"
    with pytest.raises(main.ScoutCannotStart, match="Create 2"):
        app.setup()
    assert _drives(robot) == []


def test_setup_stops_the_wheels_first_and_moves_nothing(main):
    app, robot, brain, clock = _setup(main, [])
    app.setup()
    assert robot.names()[0] == "stop_base"
    assert _drives(robot) == [] and brain.asked == []


def test_a_low_battery_refuses_to_start(main, caplog):
    app, robot, _, clock = _setup(main, [], battery=15.0)
    with pytest.raises(main.ScoutCannotStart, match="15%"):
        app.setup()
    app.on_shutdown()                           # what the SDK runs next: nothing more to do, nothing raised
    assert _drives(robot) == []


@pytest.mark.parametrize("where", ["battery", "key"])
def test_a_refused_start_under_the_sdk_ends_cleanly(main, where, caplog):
    ask(main, "find the red backpack")
    robot = FakeCreate2(time.monotonic, battery=10.0 if where == "battery" else 80.0)
    app = _Scout.make(main, robot, None if where == "key" else FakeBrain(main, []))
    app.voice = None
    write_settings(main, speak=False)
    with caplog.at_level("INFO"):
        code = app.run()
    assert code == 1 and _drives(robot) == [] and robot.closed
    assert "on_shutdown() raised" not in caplog.text


def test_no_camera_refuses_to_start(main):
    app, robot, _, clock = _setup(main, [])
    robot.devices = {}
    with pytest.raises(main.ScoutCannotStart, match="camera"):
        app.setup()


def test_no_key_refuses_to_start_and_says_how_to_fix_it(main):
    app, robot, _, clock = _setup(main, [])
    app.brain = None
    with pytest.raises(main.ScoutCannotStart, match="No OpenRouter key"):
        app.setup()
    assert _drives(robot) == []


def test_a_bad_key_refuses_to_start(main, monkeypatch, stand_in):
    monkeypatch.setattr(main, "OPENROUTER_BASE", stand_in.url)
    monkeypatch.setenv(main.KEY_ENV, FAKE_KEY)
    stand_in.key = Scripted(401, {"error": {"message": "No auth credentials found", "code": 401}})
    app, robot, _, clock = _setup(main, [])
    app.brain = None
    with pytest.raises(main.ScoutCannotStart, match="key is not valid"):
        app.setup()
    assert _drives(robot) == [] and stand_in.chats() == []


def test_without_a_mission_it_waits_and_moves_nothing(main, caplog):
    app, robot, brain, clock = _setup(main, [], mission="")
    with caplog.at_level("INFO", logger="scout"):
        _run(app, clock, n=20 * 40)
    assert _drives(robot) == [] and brain.asked == [] and app.phase == "waiting"
    assert "Waiting for a mission" in caplog.text


def test_an_ask_while_waiting_starts_the_mission(main):
    app, robot, brain, clock = _setup(main, ["found"], mission="")
    asked = []

    def each(app):
        still_while_thinking(app)
        if app.tick == 30 and not asked:
            asked.append(ask(main, "find the blue chair"))

    run_ticks(app, clock, TICKS, each=each)
    assert "Mission: find the blue chair" in brain.asked[0][1]


def test_the_mission_can_come_from_the_settings(main):
    write_settings(main, mission="find the green ball")
    app, robot, brain, clock = _setup(main, ["found"], mission="")
    _run(app, clock)
    assert "Mission: find the green ball" in brain.asked[0][1]


# --------------------------------------------------------------------------- the moves


@pytest.mark.parametrize(("action", "meters", "degrees"), [
    ("forward_short", 0.25, 0.0), ("forward_long", 0.5, 0.0),
    ("turn_left_30", 0.0, 30.0), ("turn_right_30", 0.0, -30.0),
    ("turn_left_90", 0.0, 90.0), ("turn_right_90", 0.0, -90.0),
])
def test_each_move_goes_its_way_slowly_then_stops(main, action, meters, degrees):
    app, robot, brain, clock = _setup(main, [action, "found"])
    _run(app, clock)
    (drive,) = _drives(robot)
    vx, vy, vyaw = drive
    assert vy == 0.0
    if meters:
        assert vx == pytest.approx(math.copysign(0.12, meters)) and vyaw == 0.0
        assert robot.x == pytest.approx(meters, abs=0.012)
    else:
        assert vx == 0.0 and vyaw == pytest.approx(math.copysign(0.6, degrees))
        assert math.degrees(robot.theta) == pytest.approx(degrees, abs=2.0)
    assert not robot.moving()
    names = robot.names()
    assert names.index("stop_base", names.index("move_base")) > names.index("move_base")


def test_no_command_ever_passes_the_caps(main):
    script = ["forward_long", "turn_left_90", "forward_long", "turn_right_30", "forward_short", "found"]
    app, robot, brain, clock = _setup(main, script)
    _run(app, clock)
    drives = _drives(robot)
    assert len(drives) == 5
    for vx, vy, vyaw in drives:
        assert abs(vx) <= main.MAX_LINEAR_SPEED_M_S and abs(vyaw) <= main.MAX_TURN_SPEED_RAD_S and vy == 0.0
        assert not (vx and vyaw)


def test_the_drive_check_refuses_anything_past_the_caps(main):
    app, robot, brain, clock = _setup(main, [])
    app.setup()
    for vx, vyaw in [(0.2, 0.0), (0.0, 1.0), (float("nan"), 0.0), (0.1, 0.1)]:
        with pytest.raises(RuntimeError, match="caps"):
            app._drive(vx, vyaw)
    assert _drives(robot) == []


def test_every_move_is_short(main):
    for move in (*main.MOVES.values(), main.BACK_OFF):
        assert abs(move.meters) <= 0.5 and abs(move.degrees) <= 90
        assert move.timeout_s <= 1.5 * move.expected_s + 0.5 + 1e-9 and move.timeout_s < move.guard_s
        if not move.is_turn:
            late = move.guard_s + main.GUARD_POLL_S                          # the guard looks this late at most
            assert abs(move.command()[0]) * late <= 0.55 + 1e-9              # by time, whatever the odometry says
            assert move.timeout_s > move.expected_s
    assert main.MOVES["back"].meters == -0.1 and main.BACK_OFF.meters == -0.1


def test_the_robot_is_still_while_the_model_thinks_and_settles_before_each_picture(main):
    app, robot, brain, clock = _setup(main, ["forward_short", "turn_left_30", "found"])
    stops: list[float] = []
    looks: list[float] = []

    def each(app):
        still_while_thinking(app)
        if robot.calls and robot.calls[-1][1] == "stop_base":
            stops.append(robot.calls[-1][0])
        if app.phase == "thinking" and (not looks or looks[-1] != app.asked_at):
            looks.append(app.asked_at)

    run_ticks(app, clock, TICKS, each=each)
    assert len(looks) == 3
    for look in looks[1:]:
        last_stop = max(s for s in stops if s <= look)
        assert look - last_stop >= main.SETTLE_S - 1e-9


def test_found_stops_plays_a_tune_shows_done_and_ends(main, caplog):
    app, robot, brain, clock = _setup(main, ["turn_left_30", "found"])
    with caplog.at_level("INFO", logger="scout"):
        _run(app, clock)
    assert app.finish_calls and app.phase == "ended"
    assert ("play_notes", (main.FOUND_TUNE,)) in [(n, a) for _, n, a in robot.calls]
    assert ("display", ("DONE",)) in [(n, a) for _, n, a in robot.calls]
    assert _ended(caplog) == "Mission ended: Found it."


def test_give_up_stops_and_says_why(main, caplog):
    app, robot, brain, clock = _setup(main, ["give_up"])
    with caplog.at_level("INFO", logger="scout"):
        _run(app, clock)
    assert _drives(robot) == [] and "gave up" in _ended(caplog)
    assert ("display", ("STOP",)) in [(n, a) for _, n, a in robot.calls]


def test_each_step_is_one_line_with_the_model_time_tokens_cost_and_choice(main, caplog):
    app, robot, brain, clock = _setup(main, ["forward_short", "found"])
    with caplog.at_level("INFO", logger="scout"):
        _run(app, clock)
    steps = [r.getMessage() for r in caplog.records if re.match(r"step \d+ \| model", r.getMessage())]
    assert len(steps) == 2
    assert re.fullmatch(r"step 1 \| model anthropic/claude-opus-5\.5 \| \d+\.\d s \| 1,400 in / 300 out tokens \| "
                        r"~\$0\.020 \| sees: A room with a chair\. \| action: forward_short \| says: \"\"", steps[0])


def test_the_model_hears_the_mission_the_step_and_what_happened(main):
    app, robot, brain, clock = _setup(main, ["forward_short", "turn_right_90", "found"])
    _run(app, clock)
    system, text, jpeg = brain.asked[2]
    assert system == main.SYSTEM_PROMPT and jpeg[:2] == b"\xff\xd8"
    assert "Mission: find the red backpack" in text and "Step 3 of at most 25" in text
    assert "forward_short: drove 0.2" in text and "turn_right_90: turned 9" in text
    assert "Turns in a row so far: 1." in text


# --------------------------------------------------------------------------- answers that aren't moves


def test_one_unusable_answer_is_asked_again_without_moving(main, caplog):
    bad = main.Reply(content="Let's go forward!", model=OPUS, cost_usd=0.01)
    app, robot, brain, clock = _setup(main, [bad, "found"])
    with caplog.at_level("INFO", logger="scout"):
        _run(app, clock)
    assert _drives(robot) == [] and len(brain.asked) == 2
    assert "Your last answer could not be used: the answer was not JSON" in brain.asked[1][1]
    assert _ended(caplog) == "Mission ended: Found it."


def test_two_unusable_answers_stop_and_say_why(main, caplog):
    jump = main.Reply(content=answer_json("jump"), model=OPUS, cost_usd=0.01)
    app, robot, brain, clock = _setup(main, [jump, jump, "forward_long"])
    with caplog.at_level("INFO", logger="scout"):
        _run(app, clock)
    assert _drives(robot) == [] and len(brain.asked) == 2
    line = _ended(caplog)
    assert "I couldn't decide, so I'm not moving." in line and "'jump'" in line
    assert app.voice.said[-1] == "I couldn't decide, so I'm not moving."


@pytest.mark.parametrize(("error", "words"), [
    ("refusal", "declined to pick a move"),
    ("model", "couldn't get an answer from the model"),
    ("other", "Something went wrong asking the model"),
])
def test_a_refusal_or_a_failure_stops_and_says_why(main, caplog, error, words):
    exc = {"refusal": main.Refusal("the model declined: no"), "model": main.ModelError("OpenRouter timed out (408)"),
           "other": ValueError("boom")}[error]
    app, robot, brain, clock = _setup(main, [exc, "forward_long"])
    with caplog.at_level("INFO", logger="scout"):
        _run(app, clock)
    assert _drives(robot) == [] and words in _ended(caplog)


def test_a_model_that_never_answers_ends_the_mission(main, caplog):
    app, robot, brain, clock = _setup(main, [])
    app.inline = False
    gate = threading.Event()
    brain.script = [lambda text: gate.wait(30) or "forward_long"]
    try:
        with caplog.at_level("INFO", logger="scout"):
            _run(app, clock)
    finally:
        gate.set()
    assert _drives(robot) == [] and "took too long" in _ended(caplog)


# --------------------------------------------------------------------------- budgets and guards


def test_a_fourth_turn_in_a_row_ends_the_mission_unrun(main, caplog):
    script = ["turn_left_90", "turn_left_30", "turn_right_90", "turn_left_90", "forward_short"]
    app, robot, brain, clock = _setup(main, script)
    with caplog.at_level("INFO", logger="scout"):
        _run(app, clock)
    assert len(_drives(robot)) == 3 and "turn 4 in a row" in _ended(caplog)


def test_a_forward_move_starts_the_turn_count_again(main):
    script = ["turn_left_90", "turn_left_90", "turn_left_90", "forward_short", "turn_left_90", "turn_left_90",
              "turn_left_90", "found"]
    app, robot, brain, clock = _setup(main, script)
    _run(app, clock)
    assert len(_drives(robot)) == 7 and app.voice.said[-1] == "Found it."


def test_the_step_budget_ends_the_mission(main, caplog):
    app, robot, brain, clock = _setup(main, ["turn_left_90", "turn_left_90", "forward_short"] * 9)
    with caplog.at_level("INFO", logger="scout"):
        _run(app, clock)
    assert len(brain.asked) == main.MAX_STEPS and len(_drives(robot)) == main.MAX_STEPS
    assert "all 25 steps" in _ended(caplog)


def test_the_mission_time_budget_ends_the_mission(main, caplog):
    app, robot, brain, clock = _setup(main, [])
    brain.script = [lambda text: clock.advance(70) or "turn_left_30", lambda text: clock.advance(70) or "back",
                    lambda text: clock.advance(70) or "forward_short", lambda text: clock.advance(70) or "back"]
    with caplog.at_level("INFO", logger="scout"):
        _run(app, clock)
    assert len(brain.asked) == 4 and "4 minutes are up" in _ended(caplog)


def test_the_run_time_limit_ends_the_run(main, caplog):
    app, robot, brain, clock = _setup(main, [], mission="")
    with caplog.at_level("INFO", logger="scout"):
        _run(app, clock, n=20 * 60 * 16)
    assert app.finish_calls and "its limit for one run" in _ended(caplog)


def test_the_cost_budget_is_never_passed(main, caplog):
    """Before each call Scout holds back the most a step could cost, so the run stops short of the budget."""
    write_settings(main, max_cost_usd=0.40)
    app, robot, brain, clock = _setup(main, ["turn_left_90", "turn_left_90", "forward_short"] * 8)
    brain.cost = 0.03
    with caplog.at_level("INFO", logger="scout"):
        _run(app, clock)
    worst = main.worst_case_decision(OPUS, HAIKU)
    assert len(brain.asked) == math.floor((0.40 - worst) / 0.03) + 1 == 11
    assert app.spent == pytest.approx(0.33) and app.spent <= 0.40
    assert "model budget of $0.40" in _ended(caplog)


def test_a_budget_below_one_step_runs_no_step(main, caplog):
    write_settings(main, max_cost_usd=0.05)
    app, robot, brain, clock = _setup(main, ["forward_long"])
    with caplog.at_level("INFO", logger="scout"):
        _run(app, clock)
    assert brain.asked == [] and _drives(robot) == [] and "less than one step could cost" in caplog.text


def test_an_unanswered_call_counts_at_its_most(main, caplog):
    app, robot, brain, clock = _setup(main, [])
    app.inline = False
    gate = threading.Event()
    brain.script = [lambda text: gate.wait(30) or "forward_long"]
    try:
        with caplog.at_level("INFO", logger="scout"):
            _run(app, clock)
    finally:
        gate.set()
    assert app.spent == pytest.approx(main.worst_case_decision(OPUS, HAIKU))
    assert "the unanswered one counted at its most" in caplog.text


def test_a_failed_paid_call_is_counted(main):
    failed = main.ModelError("OpenRouter timed out (408)")
    failed.cost_usd = 0.05
    app, robot, brain, clock = _setup(main, [failed])
    _run(app, clock)
    assert app.spent == pytest.approx(0.05)


def test_no_drive_ends_past_the_leash(main):
    script = ["forward_long"] * 5 + ["found"]
    app, robot, brain, clock = _setup(main, script, room=10.0)
    _run(app, clock)
    assert main.LEASH_M == 1.2
    assert len(_drives(robot)) == 2 and 1.0 <= robot.x <= 1.02          # a third would end past 1.2 m
    assert "not done, it would end more than 1.2 m from where the run started" in brain.asked[3][1]
    assert app.voice.said[-1] == "Found it."


def test_a_new_ask_keeps_the_leash_origin_for_the_whole_run(main):
    app, robot, brain, clock = _setup(main, [])
    brain.script = ["forward_long", lambda text: ask(main, "find the blue chair") and "forward_long",
                    "forward_long", "found"]
    _run(app, clock)
    assert robot.names().count("reset_odometry") == 1
    assert "Mission: find the blue chair" in brain.asked[2][1]
    assert len(_drives(robot)) == 2 and robot.x <= 1.02
    assert "more than 1.2 m from where the run started" in brain.asked[3][1]


def test_back_is_not_done_without_a_bump(main):
    app, robot, brain, clock = _setup(main, ["back", "found"])
    _run(app, clock)
    assert _drives(robot) == []
    assert "back: not done, backing up is only for right after a bump" in brain.asked[1][1]


def test_back_right_after_a_bump_goes_0_1_m(main):
    script = ["forward_long", "back", "back", "found"]
    app, robot, brain, clock = _setup(main, script, robot_cls=FakeCreate2WithSensors, boxes=(Box(0.4, -1, 0.6, 1),))
    _run(app, clock)
    drives = _drives(robot)
    assert [d[0] for d in drives] == [0.12, -0.12, -0.12]          # the drive, the back-off, the model's back
    assert robot.x == pytest.approx(0.23 - 0.2, abs=0.02)
    assert "back (0.1 m) is allowed this step" in brain.asked[1][1]
    assert "back: not done" in brain.asked[3][1]                     # a second back, not right after a bump


def test_a_drive_whose_odometry_sticks_stops_by_its_time_cap(main, caplog):
    """No drive can go past 0.55 m, whatever the odometry says."""
    app, robot, brain, clock = _setup(main, ["forward_long", "forward_long"], room=10.0)
    robot.odometry_counts = False
    with caplog.at_level("INFO", logger="scout"):
        _run(app, clock)
    assert len(_drives(robot)) == 1 and not robot.moving()
    assert robot.x <= 0.55 and "only drove 0.00 m" in _ended(caplog)


def test_out_of_date_odometry_stops_the_move(main, caplog):
    app, robot, brain, clock = _setup(main, ["forward_long"])

    def each(app):
        if app.phase == "moving" and robot.x > 0.1:
            robot.telemetry_age = 2.0

    with caplog.at_level("INFO", logger="scout"):
        run_ticks(app, clock, TICKS, each=each)
    assert not robot.moving() and robot.x < 0.2 and "odometry is out of date" in _ended(caplog)


def test_odometry_that_is_not_a_number_stops_everything(main, caplog):
    app, robot, brain, clock = _setup(main, ["forward_long"])
    robot.get_odometry = lambda: [float("nan"), 0.0, 0.0]
    with caplog.at_level("INFO", logger="scout"):
        _run(app, clock)
    assert _drives(robot) == [] and "odometry isn't a number" in _ended(caplog)


def test_no_picture_stops_and_says_why(main, caplog):
    app, robot, brain, clock = _setup(main, ["forward_long"], camera=FakeCamera(lambda n: None))
    with caplog.at_level("INFO", logger="scout"):
        _run(app, clock)
    assert _drives(robot) == [] and brain.asked == [] and "no picture" in _ended(caplog)


def test_a_new_ask_replaces_the_mission_after_the_step(main):
    app, robot, brain, clock = _setup(main, [])
    brain.script = [lambda text: ask(main, "find the blue chair") and "forward_short", "found"]
    _run(app, clock)
    assert "Mission: find the blue chair" in brain.asked[1][1] and "Step 1 of" in brain.asked[1][1]


def test_the_guard_stops_the_wheels_if_a_move_outlives_its_limit(main):
    app, robot, brain, clock = _setup(main, ["forward_long"])
    app.setup()
    pose = app._pose()
    app._start_move(main.MOVES["forward_long"], "forward_long", pose, clock())
    assert robot.moving()
    clock.advance(main.MOVES["forward_long"].guard_s - 0.05)
    time.sleep(0.15)
    assert app.guard.fired == 0
    clock.advance(0.06)                                                       # the loop is stuck
    Waiter(2.0).until(lambda: app.guard.fired == 1, "the guard")
    assert not robot.moving() and "emergency_stop" in robot.names()
    assert robot.x <= 0.55
    app.guard.close()


# --------------------------------------------------------------------------- blocked, bumps and cliffs


def test_without_bumpers_a_wall_ends_the_mission_after_one_short_move(main, caplog):
    app, robot, brain, clock = _setup(main, ["forward_long", "forward_long"], boxes=(Box(0.3, -1, 0.5, 1),))
    with caplog.at_level("INFO", logger="scout"):
        _run(app, clock)
    assert len(_drives(robot)) == 1 and not robot.moving()
    assert "only drove 0.1" in _ended(caplog) and "something may be in the way" in _ended(caplog)
    (start, *_), (stop, *_) = robot.wheels_log[0], robot.wheels_log[1]
    assert stop - start <= main.MOVES["forward_long"].timeout_s + 0.06      # it pushed no longer than the limit


def test_without_bumpers_a_slipping_push_lasts_no_longer_than_the_move(main):
    app, robot, brain, clock = _setup(main, ["forward_short", "found"], boxes=(Box(0.2, -1, 0.4, 1),), slip=True)
    _run(app, clock)
    (start, *_), (stop, *_) = robot.wheels_log[0], robot.wheels_log[1]
    assert stop - start == pytest.approx(main.MOVES["forward_short"].expected_s, abs=0.06)


def test_with_bumpers_a_bump_stops_at_once_and_backs_off(main, caplog):
    script = ["forward_long", "turn_left_90", "found"]
    app, robot, brain, clock = _setup(main, script, robot_cls=FakeCreate2WithSensors, boxes=(Box(0.4, -1, 0.6, 1),))
    with caplog.at_level("INFO", logger="scout"):
        _run(app, clock)
    drives = _drives(robot)
    assert drives[0] == (0.12, 0.0, 0.0) and drives[1] == (-0.12, 0.0, 0.0) and drives[2][2] == pytest.approx(0.6)
    assert robot.x == pytest.approx(0.23 - 0.10, abs=0.02)
    assert "Bump" in caplog.text and "the bumper hit something" in brain.asked[1][1]
    assert _ended(caplog) == "Mission ended: Found it."


def test_with_bumpers_a_pressed_bumper_refuses_a_forward_move(main):
    app, robot, brain, clock = _setup(main, ["forward_short", "found"], robot_cls=FakeCreate2WithSensors,
                                      boxes=(Box(0.18, -1, 0.3, 1),))
    _run(app, clock)
    assert _drives(robot) == [] and "not done, the bumper is pressed" in brain.asked[1][1]


def test_with_bumpers_three_bumps_end_the_mission(main, caplog):
    app, robot, brain, clock = _setup(main, ["forward_long"] * 5, robot_cls=FakeCreate2WithSensors,
                                      boxes=(Box(0.4, -1, 0.6, 1),))
    with caplog.at_level("INFO", logger="scout"):
        _run(app, clock)
    assert "bumped into something 3 times" in _ended(caplog)


def test_with_bumpers_a_cliff_ends_the_mission_without_driving_again(main, caplog):
    app, robot, brain, clock = _setup(main, ["forward_long", "forward_long"], robot_cls=FakeCreate2WithSensors,
                                      cliffs=(Box(0.3, -1, 1.0, 1),))
    with caplog.at_level("INFO", logger="scout"):
        _run(app, clock)
    assert len(_drives(robot)) == 1 and robot.mode == 1 and "cliff" in _ended(caplog)


def test_with_bumpers_passive_mode_is_never_re_armed(main, caplog):
    app, robot, brain, clock = _setup(main, ["forward_long"], robot_cls=FakeCreate2WithSensors)
    robot.mode = 1                                  # the charger, or a safety stop before the run
    with caplog.at_level("INFO", logger="scout"):
        _run(app, clock)
    assert _drives(robot) == [] and brain.asked == [] and "left Safe mode" in _ended(caplog)


def test_with_bumpers_stale_readings_stop_the_robot(main, caplog):
    app, robot, brain, clock = _setup(main, ["forward_long"], robot_cls=FakeCreate2WithSensors)
    readings = robot.get_sensors
    calls = {"n": 0}

    def stale():
        calls["n"] += 1
        values = readings()
        if calls["n"] > 3:
            values["age_s"] = 5.0
        return values

    robot.get_sensors = stale
    with caplog.at_level("INFO", logger="scout"):
        _run(app, clock)
    assert not robot.moving() and "out of date" in _ended(caplog)


def test_without_bumpers_the_log_says_what_scout_relies_on(main, caplog):
    app, robot, brain, clock = _setup(main, [])
    with caplog.at_level("INFO", logger="scout"):
        app.setup()
    assert "relies on the robot's Safe mode, low speed and short moves" in caplog.text
    assert app.read_sensors is None


def test_with_bumpers_the_log_says_so(main, caplog):
    app, robot, brain, clock = _setup(main, [], robot_cls=FakeCreate2WithSensors)
    with caplog.at_level("INFO", logger="scout"):
        app.setup()
    assert "Bumpers: readable" in caplog.text and app.read_sensors is not None


# --------------------------------------------------------------------------- Stops, under the SDK's own run()


class _Scout:
    """Scout under the SDK's run(), its robot the fake one (built here, not loaded), real time and threads."""

    @staticmethod
    def make(main, robot, brain):
        from monorobot.sdk.app_config import AppConfig

        class Under(main.Scout):
            def build_robot(self):
                return robot

        app = Under(AppConfig.load(APP_DIR / "robot.yaml"))
        app.brain = brain
        app.voice = main.Voice(enabled=False)
        return app


def _beside(work):
    """Run ``work`` on a helper thread while the test's main thread runs the app (the SDK's signals need it)."""
    out: dict[str, object] = {}

    def run():
        try:
            out["value"] = work()
        except BaseException as exc:  # noqa: BLE001 - re-raised by the test
            out["error"] = exc

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, out


def test_a_whole_mission_under_the_sdk(main):
    ask(main, "find the red backpack")
    robot = FakeCreate2WithSensors(time.monotonic)
    app = _Scout.make(main, robot, FakeBrain(main, ["turn_left_30", "forward_short", "found"]))
    code = app.run()
    assert code == 0 and app.voice.said[-1] == "Found it."
    assert [d[:3] for d in _drives(robot)] == [(0.0, 0.0, 0.6), (0.12, 0.0, 0.0)]
    assert robot.closed and not robot.moving()


def test_a_stop_during_a_move_halts_the_robot_at_once_and_nothing_moves_after(main):
    ask(main, "find the red backpack")
    robot = FakeCreate2(time.monotonic)
    app = _Scout.make(main, robot, FakeBrain(main, ["forward_long", "forward_long"]))

    def stop():
        Waiter(10).until(robot.moving, "the move")
        robot.stop_and_latch()                # serve's Stop: the driver stops and latches...
        app._request_stop = True              # ...and the stdin close ends the loop
        return time.monotonic()

    helper, out = _beside(stop)
    code = app.run()
    ended = time.monotonic()
    helper.join(5.0)
    stopped_at = out["value"]
    assert code == 0 and not robot.moving()
    after = [(t, n) for t, n, _ in robot.calls if t > stopped_at and n in ("move_base", "beep", "display")]
    assert after == []
    assert ended - stopped_at < 1.0


def test_a_stop_while_the_model_thinks_ends_at_once_and_the_late_answer_moves_nothing(main):
    ask(main, "find the red backpack")
    robot = FakeCreate2(time.monotonic)
    brain = FakeBrain(main, ["forward_long"], delay_s=3.0)
    app = _Scout.make(main, robot, brain)

    def stop():
        Waiter(10).until(lambda: brain.asked, "the question")
        robot.stop_and_latch()
        app._request_stop = True
        return time.monotonic()

    helper, out = _beside(stop)
    code = app.run()
    ended = time.monotonic()
    helper.join(5.0)
    assert code == 0 and ended - out["value"] < 1.0
    time.sleep(3.2)                             # the answer arrives after the end
    assert _drives(robot) == []


def test_ctrl_c_during_a_move_stops_the_wheels_on_the_way_out(main):
    ask(main, "find the red backpack")
    robot = FakeCreate2(time.monotonic)
    app = _Scout.make(main, robot, FakeBrain(main, ["forward_long"]))

    def ctrl_c():
        Waiter(10).until(robot.moving, "the move")
        app._request_stop = True              # what the first Ctrl+C's handler does

    helper, _ = _beside(ctrl_c)
    code = app.run()
    helper.join(5.0)
    assert code == 0 and not robot.moving()
    assert "stop_base" in robot.names()[robot.names().index("move_base"):]


def test_the_real_model_client_end_to_end_against_the_stand_in(main, monkeypatch, stand_in, caplog):
    """The app's own OpenRouter client with its key from the environment, on the stand-in: three steps."""
    monkeypatch.setenv(main.KEY_ENV, FAKE_KEY)
    monkeypatch.setattr(main, "OPENROUTER_BASE", stand_in.url)
    stand_in.answer("turn_left_30")
    stand_in.script.append(Scripted(when=lambda body: completion(answer_json("forward_short"), model=HAIKU)))
    stand_in.answer("found")
    ask(main, "find the red backpack")
    robot = FakeCreate2WithSensors(time.monotonic)
    app = _Scout.make(main, robot, None)
    with caplog.at_level("INFO"):
        code = app.run()
    assert code == 0 and len(stand_in.chats()) == 3
    assert all(s.headers["Authorization"] == f"Bearer {FAKE_KEY}" for s in stand_in.seen)
    assert "OpenRouter key works: $12.34 of credit left on it." in caplog.text
    assert "model anthropic/claude-haiku-5.5" in caplog.text
    assert FAKE_KEY not in caplog.text


# --------------------------------------------------------------------------- the real adapter on a pseudo-terminal


def _real_create2(tty, camera):
    from monorobot.hal.adapters.irobot_create2.adapter import Create2Adapter

    adapter = Create2Adapter(port=tty)          # the test's own tty, by name: nothing real is opened
    adapter.attach_device("front_cam", camera)
    assert adapter.connect()
    return adapter


def test_on_the_real_adapter_the_wheels_get_the_capped_speeds(main, caplog):
    """In the app's process (isolate: false): the moves become DriveDirect bytes, closed on real encoder counts."""
    ask(main, "find the red backpack")
    with fake_create2_tty() as (tty, firmware):
        adapter = _real_create2(tty, FakeCamera())
        app = make_app(main, adapter, FakeBrain(main, ["turn_left_30", "forward_short", "found"]))
        app.clock = time.monotonic
        app.inline = False
        try:
            with caplog.at_level("INFO", logger="scout"):
                _run_real(app)
        finally:
            adapter.disconnect()
        moving = [(r, left) for _, r, left in firmware.drives if (r, left) != (0, 0)]
        assert moving == [(70, -70), (120, 120)]
        assert firmware.drives[-1][1:] == (0, 0) and firmware.display.strip() == "DONE"
        x, y, theta = adapter.get_odometry()
    assert "Mission ended: Found it." in caplog.text
    assert math.hypot(x, y) == pytest.approx(0.25, abs=0.03)


@pytest.mark.skipif(not engine_has_sensors(), reason="this engine doesn't pass the robot's sensors to apps")
def test_on_the_real_adapter_a_bump_stops_the_move_and_backs_off(main, caplog):
    ask(main, "find the red backpack")
    with fake_create2_tty() as (tty, firmware):
        adapter = _real_create2(tty, FakeCamera())
        brain = FakeBrain(main, ["forward_long", "found"])
        app = make_app(main, adapter, brain)
        app.clock = time.monotonic
        app.inline = False
        threading.Timer(1.5, firmware.press_bumper).start()
        threading.Timer(2.2, firmware.press_bumper, args=(False,)).start()
        try:
            with caplog.at_level("INFO", logger="scout"):
                _run_real(app)
        finally:
            adapter.disconnect()
        moving = [(r, left) for _, r, left in firmware.drives if (r, left) != (0, 0)]
    assert moving == [(120, 120), (-120, -120)]
    assert "Bump" in caplog.text and "the bumper hit something" in brain.asked[1][1]


def _run_real(app, timeout_s: float = 40.0):
    finished: list[int] = []
    app.finish = lambda: finished.append(1)
    app.setup()
    deadline = time.monotonic() + timeout_s
    while not finished:
        assert time.monotonic() < deadline, "the mission took too long"
        app.loop()
        time.sleep(1.0 / app.rate_hz)
    app.on_shutdown()


# --------------------------------------------------------------------------- monorobot start: the whole stack


def _start(tmp_path, tty, stand_in, *, watch_stdin=False):
    """``monorobot start`` on a copy of the app: the real Create 2 adapter in its own driver process on ``tty``,
    a synthetic camera, the model on the stand-in. Nothing real is opened: the interlock is off for this process
    only, with the robot's port named explicitly and only test cameras allowed."""
    copy = copy_app(tmp_path, "start")
    data = yaml.safe_load((copy / "robot.yaml").read_text())
    data["devices"][0]["kwargs"] = {"device_index": 0, "resolution": [640, 480]}
    (copy / "robot.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    binding = tmp_path / "start" / "bindings.yaml"
    binding.write_text(yaml.safe_dump({"robots": {"irobot_create2": {"kwargs": {"port": tty}}}}))
    app_data = tmp_path / "start" / "data"
    app_data.mkdir()
    (app_data / "request.txt").write_text("find the red backpack\n")
    (app_data / "settings.json").write_text(json.dumps({"speak": False}))
    env = sandbox_env(tmp_path, MONOROBOT_APP_DATA=str(app_data), OPENROUTER_API_KEY=FAKE_KEY,
                      SCOUT_OPENROUTER_URL=stand_in.url, MONOROBOT_FAKE_CAMERAS="1")
    del env["MONOROBOT_SIM_ONLY"]
    assert env["MONOROBOT_FAKE_CAMERAS"] == "1" and env["MONOROBOT_USB_WATCH"] == "0"
    argv = [sys.executable, "-m", "monorobot", "start", str(copy), "--binding", str(binding)]
    if watch_stdin:
        argv.append("--watch-stdin")
    proc = subprocess.Popen(argv, cwd=copy, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)
    return proc, LineReader(proc)


@pytest.mark.slow
def test_monorobot_start_runs_a_mission_on_the_whole_stack(main, tmp_path, stand_in):
    stand_in.answer("turn_left_30")
    stand_in.answer("forward_short")
    stand_in.answer("found")
    with fake_create2_tty() as (tty, firmware):
        proc, lines = _start(tmp_path, tty, stand_in)
        try:
            code = proc.wait(timeout=90)
        finally:
            if proc.poll() is None:
                proc.kill()
        text = lines.text()
        moving = [(r, left) for _, r, left in firmware.drives if (r, left) != (0, 0)]
        drives, display = firmware.drives, firmware.display
    assert code == 0, text
    assert "Mission ended: Found it." in text and "OpenRouter key works" in text
    assert moving == [(70, -70), (120, 120)] and drives[-1][1:] == (0, 0) and display.strip() == "DONE"
    assert len(stand_in.chats()) == 3 and FAKE_KEY not in text
    image = stand_in.chats()[0].body["messages"][1]["content"][1]["image_url"]["url"]
    assert image.startswith("data:image/jpeg;base64,/9j/")


@pytest.mark.slow
def test_monorobot_start_a_stop_mid_move_halts_the_wheels_at_once(main, tmp_path, stand_in):
    """Robot App Store's Stop is the end of stdin (``--watch-stdin``): the wheels stop and nothing drives after."""
    stand_in.answer("forward_long")
    with fake_create2_tty() as (tty, firmware):
        proc, lines = _start(tmp_path, tty, stand_in, watch_stdin=True)
        try:
            Waiter(60).until(lambda: firmware.wheels() == (120, 120), "the forward move")
            stop = time.monotonic()
            proc.stdin.close()
            Waiter(1.0).until(lambda: firmware.wheels() == (0, 0), "the wheels to stop")
            stopped_in = time.monotonic() - stop
            code = proc.wait(timeout=20)
        finally:
            if proc.poll() is None:
                proc.kill()
        driven_after = [d for d in firmware.drives if d[0] > stop and d[1:] != (0, 0)]
        text = lines.text()
    assert stopped_in < 0.5, text
    assert driven_after == [], text
    assert code in (0, 70), text


@pytest.mark.slow
def test_monorobot_start_a_stop_while_thinking_moves_nothing(main, tmp_path, stand_in):
    stand_in.script.append(Scripted(200, completion(answer_json("forward_long")), delay_s=8.0))
    with fake_create2_tty() as (tty, firmware):
        proc, lines = _start(tmp_path, tty, stand_in, watch_stdin=True)
        try:
            Waiter(60).until(lambda: stand_in.chats(), "the question")
            stop = time.monotonic()
            proc.stdin.close()
            code = proc.wait(timeout=20)
            ended_in = time.monotonic() - stop
        finally:
            if proc.poll() is None:
                proc.kill()
        driven = [d for d in firmware.drives if d[1:] != (0, 0)]
        text = lines.text()
    assert driven == [], text
    assert ended_in < 6.0 and code in (0, 70), text


def test_start_never_runs_on_a_real_robot_here(tmp_path):
    """Under the sim-only interlock, monorobot start refuses the Create 2 before anything opens."""
    copy = copy_app(tmp_path, "refuse")
    proc = subprocess.run([sys.executable, "-m", "monorobot", "start", str(copy)], cwd=copy,
                          env=sandbox_env(tmp_path, OPENROUTER_API_KEY=FAKE_KEY), capture_output=True, text=True,
                          timeout=60, stdin=subprocess.DEVNULL)
    assert proc.returncode != 0
    assert "MONOROBOT_SIM_ONLY" in proc.stdout + proc.stderr or "port" in proc.stdout + proc.stderr


# --------------------------------------------------------------------------- the package and the words


def test_built_package_holds_only_the_app(tmp_path):
    copy = copy_app(tmp_path, "build")
    out = tmp_path / "build" / "out"
    proc = subprocess.run([sys.executable, "-m", "monorobot", "build", str(copy), "--out-dir", str(out)],
                          cwd=copy, env=sandbox_env(tmp_path), capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    (package,) = out.glob("*.mrbot")
    import tarfile

    with tarfile.open(package, "r:gz") as tar:
        names = sorted(n.lstrip("./") for n in tar.getnames())
        manifest = json.loads(tar.extractfile("manifest.json").read())
        packed = b"".join(tar.extractfile(m).read() for m in tar.getmembers() if m.isfile())
    assert {"main.py", "robot.yaml", "pyproject.toml", "README.md", "manifest.json"} <= set(names)
    assert not any(n.startswith("tests") or n.endswith(".key") for n in names)
    assert b"sk-or-v1-" not in packed
    assert manifest["name"] == "scout" and manifest["version"] == "0.1.0"
    assert "irobot_create2" in json.dumps(manifest)


def _words(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_no_em_dashes_and_no_uv_lock():
    assert not (APP_DIR / "uv.lock").exists()
    for path in [APP_DIR / "README.md", APP_DIR / "main.py", APP_DIR / "robot.yaml", APP_DIR / "pyproject.toml",
                 *sorted((APP_DIR / "tests").glob("*.py"))]:
        assert chr(0x2014) not in _words(path), path


def test_the_readme_has_the_key_line_the_ask_helper_and_the_checklist():
    readme = _words(APP_DIR / "README.md")
    assert "read -rs" in readme and "~/.monorobot/secrets/openrouter.key" in readme and "umask 077" in readme
    assert "ask()" in readme and "~/.monorobot/data/scout/request.txt" in readme
    assert "Safe mode" in readme and "checklist" in readme.lower()
    assert "1.5 m in radius" in readme and "within 2 m" in readme and "no command timeout" in readme
    assert "press Stop first" in readme and "lift the robot" not in readme and "long USB extension" not in readme
    assert "SCOUT_OPENROUTER_URL` is a test hook only" in readme and "1.2 m" in readme
    for claim in ("zero-shot", "autonomous navigation", "end-to-end", "the model controls the motors"):
        assert claim not in readme.replace("Don't say", "").split("## Honest", 1)[0].lower()


def test_network_is_declared(main):
    import tomllib

    tool = tomllib.loads(_words(APP_DIR / "pyproject.toml"))["tool"]["monorobot"]
    assert tool["network"] is True and tool["license"] == "Apache-2.0"
    assert yaml.safe_load(_words(APP_DIR / "robot.yaml"))["robot"] == {"type": "irobot_create2", "isolate": True,
                                                                         "kwargs": {}}


def test_the_tests_never_see_the_real_monorobot_home(main, tmp_path):
    assert main.monorobot_home().resolve().is_relative_to(tmp_path.resolve())
    assert not StandIn.__module__.startswith("monorobot")
