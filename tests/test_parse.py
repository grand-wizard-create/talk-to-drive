"""Reading the model's answer, place names, settings and pictures."""

from __future__ import annotations

import json

import numpy as np
import pytest


@pytest.mark.parametrize("action", ["observe", "move", "turn", "save_place", "list_places", "navigate_to", "stop",
                                    "finish"])
def test_each_action_parses(main, action):
    decision = main.parse_decision({"seen": "a door", "action": action, "distance_m": 0.3, "angle_deg": -45,
                                    "place": "Kitchen Door"})
    assert decision.action == action and decision.seen == "a door"
    assert decision.distance_m == 0.3 and decision.angle_deg == -45.0 and decision.place == "kitchen door"


def test_the_action_list_is_the_eight_tools(main):
    assert main.ACTIONS == ("observe", "move", "turn", "save_place", "list_places", "navigate_to", "stop", "finish")
    assert main.ANSWER_SCHEMA["properties"]["action"]["enum"] == list(main.ACTIONS)
    assert set(main.ANSWER_SCHEMA["required"]) == set(main.ANSWER_SCHEMA["properties"])


def test_json_text_bare_or_fenced_parses(main):
    body = {"seen": "x", "action": "turn", "distance_m": 0, "angle_deg": 30, "place": ""}
    assert main.parse_decision(json.dumps(body)).angle_deg == 30.0
    assert main.parse_decision("```json\n" + json.dumps(body) + "\n```").action == "turn"
    assert main.parse_decision(" ```\n" + json.dumps(body) + "\n``` ").action == "turn"


@pytest.mark.parametrize("content", [
    "drive forward", "[]", "{}", '{"action": 3}', '{"action": "fly"}', '{"action": "navigate"}', "",
    '{"action": "move"', '"move"',
])
def test_anything_else_is_not_an_answer(main, content):
    with pytest.raises(main.InvalidAnswer):
        main.parse_decision(content)


def test_numbers_that_are_not_numbers_become_zero(main):
    decision = main.parse_decision({"seen": 5, "action": "MOVE", "distance_m": "0.5", "angle_deg": True,
                                    "place": None})
    assert decision.action == "move" and decision.distance_m == 0.0 and decision.angle_deg == 0.0
    assert decision.seen == "" and decision.place == ""
    assert main.parse_decision({"action": "move", "distance_m": float("nan")}).distance_m == 0.0


def test_text_is_cleaned_and_cut(main):
    decision = main.parse_decision({"action": "observe", "seen": "a\nb\x00c " + "z" * 400})
    assert "\n" not in decision.seen and "\x00" not in decision.seen and len(decision.seen) <= main.SEEN_MAX


@pytest.mark.parametrize("raw,name", [
    ("Kitchen Door", "kitchen door"), ("  desk!!  ", "desk"), ("../../etc/passwd", "etc passwd"),
    ("a" * 80, "a" * 30), ("Bob's room", "bob's room"), ("--", ""), (None, ""), ("table-2", "table-2"),
])
def test_place_names_are_plain_and_short(main, raw, name):
    assert main.place_name(raw) == name


def test_settings_defaults_and_bad_values(main, tmp_path):
    path = tmp_path / "settings.json"
    settings, notes = main.load_settings(path)
    assert (settings.rehearse, settings.mission_budget_usd, settings.run_budget_usd,
            settings.pepper_collision_protection_checked) == (False, 1.0, 3.0, False)
    assert notes == []
    path.write_text(json.dumps({"rehearse": "yes", "mission_budget_usd": 5, "run_budget_usd": 2,
                                "speed": 1.0, "pepper_collision_protection_checked": True}))
    settings, notes = main.load_settings(path)
    assert settings.rehearse is False and settings.mission_budget_usd == 1.0 and settings.run_budget_usd == 2.0
    assert settings.pepper_collision_protection_checked is True
    assert len(notes) == 3 and any("'speed' is not a setting" in n for n in notes)
    path.write_text("{not json")
    assert main.load_settings(path)[0] == main.Settings()


def test_the_mission_budget_cannot_be_raised_past_a_dollar(main, tmp_path):
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"mission_budget_usd": 1.01}))
    assert main.load_settings(path)[0].mission_budget_usd == 1.0


def test_a_frame_becomes_a_picture_and_a_bad_one_is_refused(main):
    data = main.encode_picture(np.zeros((90, 160, 3), dtype=np.uint8))
    assert data[:8] == b"\x89PNG\r\n\x1a\n" or data[:3] == b"\xff\xd8\xff"
    assert main.encode_picture(np.zeros((90, 160), dtype=np.uint8))
    big = main.encode_picture(np.zeros((1500, 3000, 3), dtype=np.uint8), max_side=512)
    assert len(big) < 1_000_000
    with pytest.raises(ValueError):
        main.encode_picture(np.zeros((0, 10, 3), dtype=np.uint8))
    with pytest.raises(ValueError):
        main.encode_picture(np.zeros((10, 10, 5), dtype=np.uint8))
