"""Rehearsal: no camera, no key, no model call; turns on the spot and a saved place to turn back to."""

from __future__ import annotations

import math

import pytest
from conftest import PEPPER, Rig, still_while_thinking, within_caps


def test_on_the_create_2_it_turns_and_turns_back_by_the_odometry_with_no_key(main, data_dir, caplog):
    rig = Rig(main, data_dir, settings={"rehearse": True})
    rig.robot.devices = {}                                     # no camera needed
    with caplog.at_level("INFO", logger="talk-to-drive"):
        assert rig.mission("anything") == "finished"
    drives = rig.robot.drives()
    assert [vx for vx, _ in drives] == [0.0, 0.0, 0.0], "a rehearsal never drives forward or back"
    assert [math.copysign(1, w) for _, w in drives] == [1, -1, 1]
    within_caps(rig, main)
    _, _, theta = rig.robot.get_odometry()
    assert math.degrees(theta) == pytest.approx(0, abs=4), "navigate_to turned it back to the saved heading"
    assert rig.app.models is None and "no model call" in caplog.text
    [saved] = rig.missions_saved()
    assert saved["rehearsal"] is True and saved["places"]["start"]["pose"] is not None


def test_on_pepper_the_photo_place_moves_nothing_and_it_never_goes_limp(main, data_dir):
    rig = Rig(main, data_dir, robot=PEPPER, settings={"rehearse": True})
    assert rig.mission("anything", each=still_while_thinking) == "finished"
    assert rig.robot.drives() == [(0.0, 0.5), (0.0, -0.5)]
    assert rig.robot.shots == 0 and not rig.robot.limp and "emergency_stop" not in rig.robot.names()
    assert rig.app.places["start"].pose is None
    assert math.degrees(rig.app.estimate[2]) == pytest.approx(-45, abs=3)


def test_a_rehearsal_can_be_stopped_mid_turn(main, data_dir):
    rig = Rig(main, data_dir, settings={"rehearse": True})
    rig.run(lambda r: r.app.phase == "waiting")
    rig.inbox.say("go")
    rig.run(lambda r: r.app.phase == "moving")
    rig.app.finish()
    rig.tick()
    for _ in range(50):
        rig.tick()
    assert not rig.robot.moving() and len(rig.robot.drives()) == 1


def test_rehearsals_can_run_again_and_again(main, data_dir):
    rig = Rig(main, data_dir, settings={"rehearse": True})
    assert rig.mission("one") == "finished"
    assert rig.mission("two") == "finished"
    assert len(rig.robot.drives()) == 6 and len(rig.missions_saved()) == 2
