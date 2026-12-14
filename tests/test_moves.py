"""Every move the app can send passes its checks, on both robots, and nothing past the caps is ever sent.

A driving app has no arm planner: its "planner" is ``check_move`` (speed, length, time caps, no blind reverse),
the leash, and ``plan_toward`` for navigate_to. These tests run every move at the edges of what the model may
ask, every leg navigate_to can plan from a grid of poses, and the rehearsal's moves, through them.
"""

from __future__ import annotations

import itertools
import math

import pytest

ROBOTS = ("irobot_create2", "softbank_pepper")


@pytest.mark.parametrize("robot", ROBOTS)
def test_every_edge_move_passes_and_stays_slow_and_short(main, robot):
    profile = main.PROFILES[robot]
    moves = main.extreme_moves(profile)
    assert len(moves) == (10 if robot == "irobot_create2" else 9)
    for move in moves:
        main.check_move(move)
        vx, vyaw = move.command()
        assert abs(vx) <= 0.15 and abs(vyaw) <= 0.8 and not (vx and vyaw)
        if not move.is_turn:
            # Whatever the odometry says, the guard stops a drive before it can pass 0.55 m.
            assert abs(vx) * (move.guard_s + main.GUARD_POLL_S) <= main.MAX_DRIVE_M + 1e-9
            assert move.timeout_s < move.guard_s
        else:
            assert move.guard_s > move.timeout_s


def test_the_speeds_are_scouts_on_the_create_2_and_as_slow_on_pepper(main):
    create2, pepper = main.PROFILES["irobot_create2"], main.PROFILES["softbank_pepper"]
    assert (create2.linear_m_s, create2.turn_rad_s, create2.closed_loop) == (0.12, 0.6, True)
    assert (pepper.linear_m_s, pepper.turn_rad_s, pepper.closed_loop) == (0.12, 0.5, False)
    assert create2.pose_places and not pepper.pose_places
    assert create2.back_after_bump and not pepper.back_after_bump


@pytest.mark.parametrize("robot", ROBOTS)
@pytest.mark.parametrize("meters,degrees", [
    (0.51, 0.0), (0.04, 0.0), (1.0, 0.0), (-0.2, 0.0), (0.0, 9.0), (0.0, 181.0), (0.0, -200.0), (0.2, 30.0),
    (0.0, 0.0), (math.nan, 0.0), (0.0, math.inf),
])
def test_anything_past_the_caps_is_refused(main, robot, meters, degrees):
    with pytest.raises(main.MoveRefused):
        main.check_move(main.Move("x", main.PROFILES[robot], meters=meters, degrees=degrees))


def test_backing_up_is_refused_on_pepper_and_limited_to_10_cm_on_the_create_2(main):
    main.check_move(main.Move("back", main.PROFILES["irobot_create2"], meters=-0.10))
    with pytest.raises(main.MoveRefused):
        main.check_move(main.Move("back", main.PROFILES["softbank_pepper"], meters=-0.10))
    with pytest.raises(main.MoveRefused):
        main.check_move(main.Move("back", main.PROFILES["irobot_create2"], meters=-0.11))


def test_a_faster_profile_is_refused(main):
    fast = main.Profile("irobot_create2", "fast", linear_m_s=0.2, turn_rad_s=0.6, closed_loop=True,
                        pose_places=True, back_after_bump=True)
    with pytest.raises(main.MoveRefused):
        main.check_all_moves(fast)


@pytest.mark.parametrize("vx,vyaw", [(0.16, 0.0), (0.0, 0.81), (0.1, 0.1), (math.nan, 0.0), (-0.2, 0.0)])
def test_the_one_way_to_the_wheels_refuses_anything_past_the_caps(main, vx, vyaw):
    class Robot:
        def move_base(self, *a):
            raise AssertionError("sent")

    app = type("A", (), {"robot": Robot()})()
    with pytest.raises(main.MoveRefused):
        main.TalkToDrive._drive(app, vx, vyaw)


def test_every_navigate_to_leg_from_a_grid_of_poses_passes(main):
    profile = main.PROFILES["irobot_create2"]
    spots = [(-1.0, 0.0), (0.0, 0.0), (0.4, 0.3), (1.1, -0.2), (0.0, -1.15), (-0.6, 0.9)]
    headings = [math.radians(a) for a in range(-180, 180, 30)]
    planned = 0
    for (x, y), theta, (tx, ty) in itertools.product(spots, headings, spots):
        move = main.plan_toward(profile, (x, y, theta), (tx, ty, 0.0), "toward")
        distance, bearing = main.toward((x, y, theta), (tx, ty, 0.0))
        if distance <= main.ARRIVED_M:
            # There: at most a turn back to the saved heading (0 here).
            assert move is None if abs(math.degrees(theta)) <= main.AIM_DEG else move.is_turn
            if move is not None:
                main.check_move(move)
                assert math.radians(move.degrees) == pytest.approx(main._wrap(-theta)) or abs(move.degrees) == 180
            continue
        planned += 1
        main.check_move(move)
        if move.is_turn:
            assert move.degrees == pytest.approx(bearing)
        else:
            assert abs(bearing) <= main.AIM_DEG and 0 < move.meters <= min(0.5, max(main.MIN_MOVE_M, distance))
            # The leash is checked again, by the app, before a leg is sent (test_app covers that refusal).
    assert planned == 360


def test_a_leg_heads_the_right_way(main):
    profile = main.PROFILES["irobot_create2"]
    left = main.plan_toward(profile, (0.0, 0.0, 0.0), (0.0, 1.0, 0.0), "toward")
    right = main.plan_toward(profile, (0.0, 0.0, 0.0), (0.0, -1.0, 0.0), "toward")
    ahead = main.plan_toward(profile, (0.0, 0.0, 0.0), (0.8, 0.05, 0.0), "toward")
    assert left.degrees == pytest.approx(90.0) and right.degrees == pytest.approx(-90.0)
    assert ahead.meters == pytest.approx(0.5)
    assert main.plan_toward(profile, (0.0, 0.0, 0.0), (0.1, 0.0, 0.0), "toward") is None
    back = main.plan_toward(profile, (0.05, 0.0, math.radians(120)), (0.0, 0.0, 0.0), "toward")
    assert back.degrees == pytest.approx(-120.0)


@pytest.mark.parametrize("pose,meters,ok", [
    ((0.0, 0.0, 0.0), 0.5, True), ((0.8, 0.0, 0.0), 0.4, True), ((0.8, 0.0, 0.0), 0.5, False),
    ((0.8, 0.0, math.pi), 0.5, True), ((0.0, 1.0, math.pi / 2), 0.25, False),
])
def test_the_leash(main, pose, meters, ok):
    assert main.leash_ok(pose, meters) is ok


def test_the_rehearsal_never_drives_forward_and_its_turns_pass(main):
    for decision in main.rehearsal_script():
        assert decision.action != "move"
        if decision.action == "turn":
            for profile in main.PROFILES.values():
                main.check_move(main.Move("t", profile, degrees=decision.angle_deg))
