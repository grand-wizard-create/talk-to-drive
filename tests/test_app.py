"""The app on a simulated Create 2 and a simulated Pepper, with the SDK's stand-in OpenRouter as the model."""

from __future__ import annotations

import json
import math
import re
import time

import pytest
from conftest import (
    APP_DIR,
    FAKE_KEY,
    HAIKU,
    OPUS,
    PEPPER,
    Box,
    FakeCamera,
    Rig,
    answer,
    chats,
    images_sent,
    still_while_thinking,
    user_text,
    within_caps,
)

# --------------------------------------------------------------------------- starting


def test_it_runs_on_the_create_2_and_pepper_only(main, data_dir, fake_key, standin):
    rig = Rig(main, data_dir, models_url=standin.url)
    rig.app.config.robot.type = "hf_so101_follower"
    with pytest.raises(RuntimeError, match="runs on the iRobot Create 2 and on Pepper"):
        rig.setup()


def test_setup_stops_the_wheels_first_then_waits_moving_nothing(main, data_dir, fake_key, standin, caplog):
    rig = Rig(main, data_dir, models_url=standin.url)
    with caplog.at_level("INFO", logger="talk-to-drive"):
        for _ in range(100):
            rig.tick()
    names = rig.robot.names()
    assert names[0] == "stop_base" and "reset_odometry" in names and "move_base" not in names
    assert rig.app.phase == "waiting" and chats(standin) == []
    assert "Battery 80%." in caplog.text and "Bumpers: readable" in caplog.text
    assert "Model anthropic/claude-opus-5.5 at effort low, fallback anthropic/claude-haiku-5.5" in caplog.text


def test_no_camera_on_the_create_2_refuses_to_start(main, data_dir, fake_key, standin):
    rig = Rig(main, data_dir, models_url=standin.url)
    rig.robot.devices = {}
    with pytest.raises(RuntimeError, match="needs a camera on the Create 2"):
        rig.setup()
    assert "move_base" not in rig.robot.names()


@pytest.mark.parametrize("robot,battery", [("irobot_create2", 15.0), (PEPPER, 0.1)])
def test_a_low_battery_refuses_to_start(main, data_dir, fake_key, standin, robot, battery):
    rig = Rig(main, data_dir, models_url=standin.url, robot=robot, battery=battery)
    with pytest.raises(RuntimeError, match="needs at least 20%"):
        rig.setup()


def test_no_key_refuses_and_points_at_rehearse(main, data_dir, standin):
    rig = Rig(main, data_dir, models_url=standin.url)
    with pytest.raises(RuntimeError, match="needs an OpenRouter key to drive .*rehearse"):
        rig.setup()


def test_a_refused_key_refuses_to_start(main, data_dir, monkeypatch, standin):
    monkeypatch.setenv("MONOROBOT_API_KEYS", json.dumps({"model": {"provider": "openrouter",
                                                                   "env": "OPENROUTER_API_KEY"}}))
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-" + "0" * 64)       # not the one the stand-in expects
    rig = Rig(main, data_dir, models_url=standin.url)
    with pytest.raises(RuntimeError, match="OpenRouter key check failed"):
        rig.setup()


def test_pepper_wont_drive_until_its_own_collision_protection_is_checked(main, data_dir, fake_key, standin):
    rig = Rig(main, data_dir, models_url=standin.url, robot=PEPPER,
              settings={"pepper_collision_protection_checked": False})
    with pytest.raises(RuntimeError, match="collision protection is on"):
        rig.setup()
    assert "move_base" not in rig.robot.names()


def test_pepper_says_its_collision_protection_was_checked_by_a_person(main, data_dir, fake_key, standin, caplog):
    rig = Rig(main, data_dir, models_url=standin.url, robot=PEPPER)
    with caplog.at_level("INFO", logger="talk-to-drive"):
        rig.setup()
    assert "checked as on by the person running this" in caplog.text and "can't read it from Pepper" in caplog.text


# --------------------------------------------------------------------------- driving


def test_a_mission_drives_slowly_stops_to_think_and_finishes(main, data_dir, fake_key, standin):
    standin.answers.extend([answer("turn", angle_deg=30), answer("move", distance_m=0.25), answer("finish")])
    rig = Rig(main, data_dir, models_url=standin.url)
    outcome = rig.mission("go to the red box and stop", each=still_while_thinking)
    assert outcome == "finished"
    assert rig.robot.drives() == [(0.0, 0.6), (0.12, 0.0)]
    within_caps(rig, main)
    assert math.degrees(rig.robot.theta) == pytest.approx(30, abs=3)
    assert math.hypot(rig.robot.x, rig.robot.y) == pytest.approx(0.25, abs=0.02)
    calls = chats(standin)
    assert len(calls) == 3 and all(c.key_matched for c in calls)
    body = calls[0].body
    assert body["model"] == OPUS and body["reasoning"] == {"effort": "low"} and body["max_tokens"] == 2000
    assert body["response_format"]["json_schema"]["schema"]["properties"]["action"]["enum"] == list(main.ACTIONS)
    assert body["messages"][0]["content"] == main.SYSTEM_PROMPT
    assert len(images_sent(calls[0])) == 1
    text = user_text(calls[2])
    assert "Mission: go to the red box and stop" in text and "turn +30 degrees: turned 3" in text
    assert "move 0.25 m: drove 0.25 m forward" in text


def test_the_mission_and_its_steps_are_saved_without_pictures(main, data_dir, fake_key, standin):
    standin.answers.extend([answer("observe"), answer("finish")])
    rig = Rig(main, data_dir, models_url=standin.url)
    rig.mission("look around")
    [saved] = rig.missions_saved()
    assert saved["mission"] == "look around" and saved["outcome"] == "finished" and len(saved["steps"]) == 2
    assert saved["steps"][0]["action"] == "observe" and saved["cost_usd"] > 0
    assert [p.name for p in (data_dir / "runs").rglob("*") if p.is_file()] == ["mission.json"]


def test_places_on_the_create_2_go_by_the_odometry_and_its_picture(main, data_dir, fake_key, standin, caplog):
    standin.answers.extend([
        answer("save_place", place="Start"),
        answer("turn", angle_deg=90),
        answer("move", distance_m=0.4),
        answer("navigate_to", place="start"),      # turns to face it
        answer("navigate_to", place="start"),      # one leg toward it
        answer("navigate_to", place="start"),      # there: turns to the heading it had when saved
        answer("navigate_to", place="start"),      # there, facing that way
        answer("finish"),
    ])
    rig = Rig(main, data_dir, models_url=standin.url)
    with caplog.at_level("INFO", logger="talk-to-drive"):
        outcome = rig.mission("remember this spot as start, look left, then come back", each=still_while_thinking)
    assert outcome == "finished"
    drives = rig.robot.drives()
    assert drives[:2] == [(0.0, 0.6), (0.12, 0.0)] and drives[2][0] == 0.0 and drives[3] == (0.12, 0.0)
    assert drives[4][0] == 0.0 and len(drives) == 5
    x, y, theta = rig.robot.get_odometry()
    assert math.hypot(x, y) < main.ARRIVED_M and abs(math.degrees(main._wrap(theta))) < 12
    calls = chats(standin)
    assert "- start: 0.40 m away" in user_text(calls[3])
    assert [len(images_sent(c)) for c in calls] == [1, 1, 1, 1, 2, 2, 2, 2]
    assert "Heading for 'start'" in user_text(calls[4])
    assert "At 'start' by the odometry" in caplog.text


def test_pepper_places_are_photo_landmarks_and_it_never_asks_for_odometry(main, data_dir, fake_key, standin, caplog):
    standin.answers.extend([
        answer("save_place", place="door"),
        answer("turn", angle_deg=90),
        answer("navigate_to", place="door"),       # no motion: its picture goes with the next steps
        answer("turn", angle_deg=-90),
        answer("move", distance_m=0.25),
        answer("finish"),
    ])
    rig = Rig(main, data_dir, models_url=standin.url, robot=PEPPER)
    with caplog.at_level("INFO", logger="talk-to-drive"):
        outcome = rig.mission("remember the door, look left, then go back to the door", each=still_while_thinking)
    assert outcome == "finished"
    assert not hasattr(rig.robot, "get_odometry") and rig.app.places["door"].pose is None
    assert rig.robot.drives() == [(0.0, 0.5), (0.0, -0.5), (0.12, 0.0)]
    assert "emergency_stop" not in rig.robot.names() and not rig.robot.limp
    within_caps(rig, main)
    calls = chats(standin)
    assert [len(images_sent(c)) for c in calls] == [1, 1, 1, 2, 2, 2]
    assert "a photo landmark (its position is not known)" in user_text(calls[1])
    assert "Looking for 'door': the second picture" in user_text(calls[3])
    # A timed move: the wheels ran for the move's own time, so it went about as far as asked.
    assert math.hypot(rig.robot.x, rig.robot.y) == pytest.approx(0.25, abs=0.02)
    assert math.degrees(rig.robot.theta) == pytest.approx(0, abs=4)
    assert rig.robot.shots >= 6 and "photo landmark 'door'" in caplog.text


def test_moves_out_of_range_and_backing_up_are_not_done_and_the_model_is_told(main, data_dir, fake_key, standin):
    standin.answers.extend([answer("move", distance_m=0.8), answer("move", distance_m=-0.1),
                           answer("turn", angle_deg=5), answer("finish")])
    rig = Rig(main, data_dir, models_url=standin.url)
    assert rig.mission("go") == "finished"
    assert rig.robot.drives() == []
    text = user_text(chats(standin)[3])
    assert "move 0.80 m: not done, a move is 0.05 to 0.5 m forward" in text
    assert "move -0.10 m: not done, the robot doesn't back up" in text
    assert "turn +5 degrees: not done, a turn is 10 to 180 degrees" in text


def test_pepper_never_backs_up_even_after_asking(main, data_dir, fake_key, standin):
    standin.answers.extend([answer("move", distance_m=-0.1), answer("finish")])
    rig = Rig(main, data_dir, models_url=standin.url, robot=PEPPER)
    assert rig.mission("back up") == "finished"
    assert rig.robot.drives() == []
    assert "except 0.1 m" not in user_text(chats(standin)[1])


def test_four_steps_that_move_nothing_end_the_mission(main, data_dir, fake_key, standin):
    standin.answers.extend([answer("observe")] * 4)
    rig = Rig(main, data_dir, models_url=standin.url)
    assert rig.mission("just look") == "stuck"
    assert len(chats(standin)) == 4 and rig.robot.drives() == []


def test_the_leash_keeps_every_drive_within_1_2_m_of_the_start(main, data_dir, fake_key, standin):
    standin.answers.extend([answer("move", distance_m=0.5)] * 3 + [answer("finish")])
    rig = Rig(main, data_dir, models_url=standin.url)
    assert rig.mission("go far") == "finished"
    assert rig.robot.drives() == [(0.12, 0.0), (0.12, 0.0)]
    assert "not done, it would end more than 1.2 m" in user_text(chats(standin)[3])
    assert rig.robot.max_from_start <= main.LEASH_M + 0.02


def test_a_pepper_move_cut_short_by_typed_stop_still_counts_for_the_leash(main, data_dir, fake_key, standin):
    standin.answers.extend([answer("move", distance_m=0.5), answer("move", distance_m=0.5),
                            answer("move", distance_m=0.5), answer("move", distance_m=0.5),
                            answer("move", distance_m=0.5), answer("finish")])
    rig = Rig(main, data_dir, models_url=standin.url, robot=PEPPER)
    for _ in range(2):                            # two missions, each a 0.5 m move stopped after about 3 s
        rig.run(lambda r: r.app.phase == "waiting")
        rig.inbox.say("go far")
        rig.run(lambda r: r.app.phase == "moving")
        started = rig.clock()
        rig.run(lambda r, t0=started: r.clock() - t0 >= 3.0)
        rig.inbox.say("stop")
        rig.tick()
        assert rig.app.outcomes[-1] == "stopped" and not rig.robot.moving()
    assert rig.app.estimate[0] == pytest.approx(rig.robot.x, abs=0.05) and rig.robot.x > 0.6
    assert rig.mission("go far") == "finished"    # 0.5 m more would pass 1.2 m: not done
    assert len(rig.robot.drives()) == 2 and "not done, it would end more than 1.2 m" in user_text(chats(standin)[-1])
    assert rig.robot.max_from_start <= main.LEASH_M + 0.02


def test_the_leash_holds_on_pepper_by_its_estimate(main, data_dir, fake_key, standin):
    standin.answers.extend([answer("move", distance_m=0.5)] * 3 + [answer("finish")])
    rig = Rig(main, data_dir, models_url=standin.url, robot=PEPPER)
    assert rig.mission("go far") == "finished"
    assert rig.robot.drives() == [(0.12, 0.0), (0.12, 0.0)]
    assert rig.app.estimate[0] == pytest.approx(1.0, abs=0.02)


def test_a_fourth_turn_in_a_row_without_driving_ends_the_mission(main, data_dir, fake_key, standin):
    standin.answers.extend([answer("turn", angle_deg=10), answer("turn", angle_deg=-10),
                            answer("move", distance_m=0.1),
                            answer("turn", angle_deg=10), answer("turn", angle_deg=-10), answer("turn", angle_deg=10),
                            answer("turn", angle_deg=-10)])
    rig = Rig(main, data_dir, models_url=standin.url)
    assert rig.mission("spin") == "turning"
    assert [d[1] != 0.0 for d in rig.robot.drives()] == [True, True, False, True, True, True]   # a drive resets it


def test_the_leash_counts_backing_up_too(main, data_dir, fake_key, standin):
    rig = Rig(main, data_dir, models_url=standin.url)
    rig.setup()
    rig.app.mission = main.Mission(text="t", started=rig.clock(), spent_at_start=0.0, just_bumped=True)
    rig.robot.ox, rig.robot.otheta = 1.15, math.pi  # 1.15 m out by the odometry, facing the start: back is away
    rig.app._try_move(main.Move("back 0.10 m", rig.app.profile, meters=-main.BACK_M), rig.clock())
    assert rig.robot.drives() == [] and "it would end more than 1.2 m" in rig.app.mission.history[-1]


def test_an_unknown_place_is_not_done(main, data_dir, fake_key, standin):
    standin.answers.extend([answer("navigate_to", place="kitchen"), answer("finish")])
    rig = Rig(main, data_dir, models_url=standin.url)
    assert rig.mission("go to the kitchen") == "finished"
    assert "no place is saved under that name (saved: none)" in user_text(chats(standin)[1])
    assert rig.robot.drives() == []


def test_places_last_across_missions_in_one_run(main, data_dir, fake_key, standin):
    standin.answers.extend([answer("save_place", place="desk"), answer("finish"),
                            answer("turn", angle_deg=90), answer("move", distance_m=0.3),
                            answer("navigate_to", place="desk"), answer("finish")])
    rig = Rig(main, data_dir, models_url=standin.url)
    assert rig.mission("remember this spot as desk") == "finished"
    assert rig.mission("go left a bit then come back to the desk") == "finished"
    drives = rig.robot.drives()
    assert drives[:2] == [(0.0, 0.6), (0.12, 0.0)] and drives[2][0] == 0.0 and abs(drives[2][1]) == 0.6
    assert len(drives) == 3                       # turned to face it; the leg back is the next navigate_to's
    assert "- desk: 0.00 m away" in user_text(chats(standin)[2])
    assert re.search(r"- desk: 0\.3\d m away, 1[78]\d degrees to your (left|right) \(by the wheel odometry",
                     user_text(chats(standin)[4]))


def test_the_model_can_stop_the_mission(main, data_dir, fake_key, standin, caplog):
    standin.answers.append(answer("stop", seen="Stairs going down ahead."))
    rig = Rig(main, data_dir, models_url=standin.url)
    with caplog.at_level("INFO", logger="talk-to-drive"):
        assert rig.mission("go ahead") == "model stop"
    assert "The model stopped here: Stairs going down ahead." in caplog.text and rig.robot.drives() == []
    assert rig.app.phase == "waiting" and not rig.finished


# --------------------------------------------------------------------------- the Create 2's own safety


def test_a_bump_stops_the_move_and_backs_off_10_cm(main, data_dir, fake_key, standin):
    standin.answers.extend([answer("move", distance_m=0.5), answer("move", distance_m=-0.1), answer("finish")])
    rig = Rig(main, data_dir, models_url=standin.url, boxes=(Box(0.45, -1.0, 0.6, 1.0),))
    assert rig.mission("go ahead") == "finished"
    drives = rig.robot.drives()
    assert drives == [(0.12, 0.0), (-0.12, 0.0), (-0.12, 0.0)]       # the move, the back-off, the model's back
    text = user_text(chats(standin)[1])
    assert "the bumper hit something" in text and "back 0.1 m) is allowed this step" in text


def test_a_cliff_ends_the_run(main, data_dir, fake_key, standin, caplog):
    standin.answers.extend([answer("move", distance_m=0.5), answer("finish")])
    rig = Rig(main, data_dir, models_url=standin.url, cliffs=(Box(0.3, -1.0, 0.4, 1.0),))
    with caplog.at_level("INFO", logger="talk-to-drive"):
        assert rig.mission("go ahead") == "run ended"
    assert rig.finished and rig.app.phase == "ended" and "cliff" in caplog.text
    assert rig.robot.moving() is False and len(chats(standin)) == 1


def test_odometry_that_stops_coming_ends_the_run(main, data_dir, fake_key, standin):
    standin.answers.extend([answer("move", distance_m=0.5)])
    rig = Rig(main, data_dir, models_url=standin.url)

    def stale(r):
        if r.app.phase == "moving":
            r.robot.telemetry_age = 5.0

    assert rig.mission("go", each=stale) == "run ended"
    assert rig.finished and not rig.robot.moving()


def test_without_the_sensors_it_still_ends_a_blocked_move(main, data_dir, fake_key, standin):
    standin.answers.extend([answer("move", distance_m=0.5)])
    rig = Rig(main, data_dir, models_url=standin.url, sensors=False, boxes=(Box(0.2, -1.0, 0.4, 1.0),))
    assert rig.mission("go ahead") == "blocked"
    assert not rig.robot.moving()


@pytest.mark.parametrize("trouble", ["wheel_drop", "cliff", "passive"])
def test_trouble_while_the_model_thinks_ends_the_run_before_any_move(main, data_dir, fake_key, standin, trouble):
    standin.answers.extend([answer("turn", angle_deg=45, delay_s=0.3)])
    rig = Rig(main, data_dir, models_url=standin.url)
    _thinking(rig)
    if trouble == "wheel_drop":
        rig.robot.wheel_drop = True
    elif trouble == "cliff":
        rig.robot.cliff = True
    rig.robot.mode = 1                            # Safe mode drops to Passive, as the firmware does
    rig.run(lambda r: r.app.phase in ("ended", "halted"))
    assert rig.finished and rig.app.outcomes == ["run ended"]
    assert "move_base" not in rig.robot.names()   # the engine's move_base would re-arm Safe mode and drive


def test_a_stuck_loop_is_caught_by_the_guard(main, data_dir, fake_key, standin):
    standin.answers.extend([answer("turn", angle_deg=90)])
    rig = Rig(main, data_dir, models_url=standin.url)
    rig.run(lambda r: r.app.phase == "waiting")
    rig.inbox.say("turn")
    rig.run(lambda r: r.app.phase == "moving")
    rig.clock.advance(main.Move("t", main.PROFILES["irobot_create2"], degrees=90).guard_s + 0.5)
    deadline = time.monotonic() + 3
    while rig.app.guard.fired == 0 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert rig.app.guard.fired == 1 and rig.robot.names()[-1] == "emergency_stop" and not rig.robot.moving()


# --------------------------------------------------------------------------- the model failing


def test_an_unreadable_answer_is_asked_again_once_then_ends(main, data_dir, fake_key, standin):
    from monorobot.sdk.testing.openrouter import Reply

    standin.answers.extend([Reply.content("drive forward please")] * 4)
    rig = Rig(main, data_dir, models_url=standin.url)
    assert rig.mission("go") == "failed"
    calls = chats(standin)
    assert [c.model for c in calls] == [OPUS, HAIKU, OPUS, HAIKU]
    assert "Your last answer could not be used" in user_text(calls[2])
    assert rig.robot.drives() == []


def test_an_unreadable_answer_then_a_good_one_drives(main, data_dir, fake_key, standin):
    from monorobot.sdk.testing.openrouter import Reply

    standin.answers.extend([Reply.content("nope"), Reply.content("nope"), answer("turn", angle_deg=-45),
                           answer("finish")])
    rig = Rig(main, data_dir, models_url=standin.url)
    assert rig.mission("go") == "finished"
    assert rig.robot.drives() == [(0.0, -0.6)]


def test_opus_down_falls_back_to_haiku(main, data_dir, fake_key, standin):
    from monorobot.sdk.testing.openrouter import Reply

    standin.policy = lambda call: (None if call.method == "GET" else
                                   Reply.error(503, "down") if call.model == OPUS else answer("finish"))
    rig = Rig(main, data_dir, models_url=standin.url)
    assert rig.mission("go") == "finished"
    assert [c.model for c in chats(standin)] == [OPUS, HAIKU]


def test_no_model_answering_ends_the_mission_and_nothing_moves(main, data_dir, fake_key, standin, caplog):
    standin.down.update({OPUS, HAIKU})
    rig = Rig(main, data_dir, models_url=standin.url)
    with caplog.at_level("INFO", logger="talk-to-drive"):
        assert rig.mission("go") == "failed"
    assert "couldn't get an answer from the model" in caplog.text and rig.robot.drives() == []
    assert rig.app.phase == "waiting"


def test_a_model_that_never_answers_ends_the_mission(main, data_dir, fake_key, standin):
    standin.answers.append(answer("move", distance_m=0.5, delay_s=30))
    rig = Rig(main, data_dir, models_url=standin.url)
    rig.run(lambda r: r.app.phase == "waiting")
    rig.inbox.say("go")
    for _ in range(5):
        rig.app.loop()
    assert rig.app.phase == "thinking"
    rig.clock.advance(main.THINK_LIMIT_S + 1)
    rig.app.loop()
    assert rig.app.outcomes == ["failed"] and rig.app.pending is None and rig.robot.drives() == []


# --------------------------------------------------------------------------- budgets


def test_the_longest_prompt_fits_the_worst_case(main, data_dir, fake_key, standin):
    rig = Rig(main, data_dir, models_url=standin.url)
    rig.setup()
    app = rig.app
    long_name = "p" * main.PLACE_NAME_MAX
    for n in range(main.MAX_PLACES):
        name = f"{n}{long_name}"[:main.PLACE_NAME_MAX]
        app.places[name] = main.Place(name, (-0.5, 0.5, 1.0), b"x", "s" * main.SEEN_MAX)
    mission = main.Mission(text="m" * main.MISSION_MAX, started=rig.clock(), spent_at_start=0.0, show_places=True,
                           target=name, just_bumped=True, retry_note="r" * main.NOTE_MAX)
    app.mission = mission
    for _ in range(main.HISTORY_STEPS + 2):
        app._note("n" * 1000 + ": not done, no place is saved under that name (saved: " + ", ".join(app.places))
    prompt = app._prompt(rig.clock())
    assert 3000 < len(prompt) <= main.WORST_PROMPT_CHARS


def test_the_worst_step_is_about_six_cents_and_a_dollar_buys_at_least_15(main):
    one = main.worst_step_cost(len(main.SYSTEM_PROMPT) + main.WORST_PROMPT_CHARS, 1)
    two = main.worst_step_cost(len(main.SYSTEM_PROMPT) + main.WORST_PROMPT_CHARS, 2)
    assert 0.055 < one < 0.06 and 0.06 < two < 0.065
    assert math.floor(1.00 / two) >= 15
    readme = (APP_DIR / "README.md").read_text()
    assert "about $0.06 per step at most" in readme and "at least 15 steps" in readme and "5,000" in readme


def test_the_apps_worst_case_is_the_clients_own(main, data_dir, fake_key, standin):
    rig = Rig(main, data_dir, models_url=standin.url)
    rig.setup()
    prompt = "x" * 900
    by_client = sum(rig.app.models.reservation(main.ROLE, m, prompt + main.SYSTEM_PROMPT, 1, main.MAX_TOKENS)
                    for m in main.ROLE_MODELS)
    assert rig.app.worst_step(1, prompt) == pytest.approx(by_client)
    assert main.worst_step_cost(len(prompt + main.SYSTEM_PROMPT), 1) == pytest.approx(by_client)


def test_a_mission_budget_below_one_step_refuses_before_any_call(main, data_dir, fake_key, standin, caplog):
    rig = Rig(main, data_dir, models_url=standin.url, settings={"mission_budget_usd": 0.05})
    with caplog.at_level("INFO", logger="talk-to-drive"):
        assert rig.mission("go") == "budget"
    assert chats(standin) == [] and rig.robot.drives() == []
    assert "past its model budget of $0.050" in caplog.text


def test_the_mission_budget_ends_the_mission_before_the_step_that_could_pass_it(main, data_dir, fake_key, standin):
    standin.answers.extend([answer("observe", cost=0.05), answer("turn", angle_deg=30, cost=0.05),
                           answer("finish", cost=0.05)])
    rig = Rig(main, data_dir, models_url=standin.url, settings={"mission_budget_usd": 0.10})
    assert rig.mission("go") == "budget"
    assert len(chats(standin)) == 1
    assert rig.app.models.spent_usd == pytest.approx(0.05)


def test_the_run_budget_is_shared_by_its_missions(main, data_dir, fake_key, standin):
    standin.answers.extend([answer("finish", cost=0.05), answer("finish", cost=0.05)])
    rig = Rig(main, data_dir, models_url=standin.url, settings={"run_budget_usd": 0.09})
    assert rig.mission("one") == "finished"
    assert rig.mission("two") == "budget"
    assert len(chats(standin)) == 1


# --------------------------------------------------------------------------- stopping


def _thinking(rig):
    rig.run(lambda r: r.app.phase == "waiting")
    rig.inbox.say("go to the door")
    for _ in range(5):
        rig.app.loop()
        if rig.app.phase == "thinking":
            return
    raise AssertionError(rig.app.phase)


def test_stop_during_a_model_call_cuts_it_and_nothing_moves(main, data_dir, fake_key, standin, caplog):
    standin.answers.append(answer("move", distance_m=0.5, delay_s=30))
    rig = Rig(main, data_dir, models_url=standin.url)
    _thinking(rig)
    pending = rig.app.pending
    started = time.monotonic()
    rig.app.finish()                               # Stop: the SDK's stopping flag turns on
    rig.app.loop()
    assert time.monotonic() - started < 1.0
    assert rig.app.phase == "halted" and rig.app.pending is None and pending.done()
    with pytest.raises(Exception, match="cancelled"):
        pending.result(0)
    for _ in range(50):
        rig.app.loop()
    rig.app.on_shutdown()
    assert rig.robot.drives() == [] and rig.robot.names()[-1] == "stop_base"
    assert len(chats(standin)) <= 1                # cut on its way, or while the stand-in held it
    assert FAKE_KEY not in caplog.text


def test_stop_during_a_move_stops_the_wheels_and_nothing_moves_after(main, data_dir, fake_key, standin):
    standin.answers.extend([answer("move", distance_m=0.5), answer("move", distance_m=0.5)])
    rig = Rig(main, data_dir, models_url=standin.url)
    rig.run(lambda r: r.app.phase == "waiting")
    rig.inbox.say("go")
    rig.run(lambda r: r.app.phase == "moving" and r.robot.x > 0.1)
    rig.app.finish()
    rig.tick()
    assert not rig.robot.moving()
    for _ in range(100):
        rig.tick()
    rig.app.on_shutdown()
    assert rig.robot.drives() == [(0.12, 0.0)] and rig.robot.x < 0.2


def test_the_sdks_stop_ends_with_on_shutdown_alone(main, data_dir, fake_key, standin):
    """The SDK's Stop sets its stop flag and calls on_shutdown(); loop() is not called again."""
    standin.answers.append(answer("move", distance_m=0.5, delay_s=30))
    rig = Rig(main, data_dir, models_url=standin.url)
    _thinking(rig)
    pending = rig.app.pending
    rig.app._request_stop = True
    rig.app.on_shutdown()
    assert pending.done() and rig.app.pending is None and rig.app.phase == "halted"
    assert rig.robot.names()[-1] == "stop_base" and rig.robot.drives() == []


def test_typed_stop_during_a_model_call_ends_the_mission_and_the_app_waits(main, data_dir, fake_key, standin):
    standin.answers.extend([answer("move", distance_m=0.5, delay_s=30), answer("finish")])
    rig = Rig(main, data_dir, models_url=standin.url)
    _thinking(rig)
    pending = rig.app.pending
    rig.inbox.say("stop")
    rig.app.loop()
    assert rig.app.outcomes == ["stopped"] and rig.app.phase == "waiting" and pending.done()
    for _ in range(20):
        rig.app.loop()
    assert rig.robot.drives() == [] and not rig.finished
    assert rig.mission("look again") == "finished"


def test_a_new_mission_waits_for_the_step_under_way(main, data_dir, fake_key, standin):
    standin.answers.extend([answer("turn", angle_deg=45), answer("finish")])
    rig = Rig(main, data_dir, models_url=standin.url)
    rig.run(lambda r: r.app.phase == "waiting")
    rig.inbox.say("first")
    rig.run(lambda r: r.app.phase == "moving")
    rig.inbox.say("second")
    rig.run(lambda r: "finished" in r.app.outcomes)
    assert rig.app.outcomes == ["replaced", "finished"]
    assert "Mission: second" in user_text(chats(standin)[1])
    assert rig.robot.drives() == [(0.0, 0.6)]


def test_the_camera_sending_nothing_ends_the_mission_without_moving(main, data_dir, fake_key, standin):
    rig = Rig(main, data_dir, models_url=standin.url, camera=FakeCamera(lambda n: None))
    assert rig.mission("go") == "no picture"
    assert chats(standin) == [] and rig.robot.drives() == []
