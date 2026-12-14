"""The key, the settings, the picture, and the OpenRouter client against a stand-in on loopback.

No real model is called and no real key is read: the key is ``FAKE_KEY``, and every request goes
to ``StandIn`` on 127.0.0.1.
"""

from __future__ import annotations

import base64
import json
import logging
import os
from pathlib import Path

import numpy as np
import pytest

from .conftest import FAKE_KEY, HAIKU, OPUS, Scripted, StandIn, answer_json, completion, scene

# --------------------------------------------------------------------------- the key


def _key_file(main, text: str = FAKE_KEY, mode: int = 0o600) -> Path:
    path = main.key_file()
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    path.write_text(text + "\n")
    os.chmod(path, mode)
    return path


def test_the_environment_variable_comes_first(main):
    assert main.read_key(env={main.KEY_ENV: f"  {FAKE_KEY}\n"}) == FAKE_KEY


def test_the_environment_variable_means_the_file_is_never_opened(main, monkeypatch):
    opened: list[str] = []
    real_open = os.open
    monkeypatch.setattr(os, "open", lambda path, *a, **k: opened.append(str(path)) or real_open(path, *a, **k))
    main.read_key(env={main.KEY_ENV: FAKE_KEY})
    assert opened == []


@pytest.mark.parametrize("mode", [0o600, 0o400])
def test_a_key_file_only_its_owner_can_read_is_used(main, mode):
    _key_file(main, mode=mode)
    assert main.read_key(env={}) == FAKE_KEY


@pytest.mark.parametrize("mode", [0o644, 0o640, 0o604, 0o660])
def test_a_key_file_others_can_read_is_refused_with_the_fix(main, mode):
    path = _key_file(main, mode=mode)
    with pytest.raises(main.KeyProblem) as raised:
        main.read_key(env={})
    message = str(raised.value)
    assert "chmod 600" in message and str(path.name) in message
    assert FAKE_KEY not in message and "sk-or-" not in message


def test_a_key_file_of_another_user_is_refused(main, monkeypatch):
    _key_file(main)
    monkeypatch.setattr(os, "getuid", lambda: os.geteuid() + 1)
    with pytest.raises(main.KeyProblem, match="another user"):
        main.read_key(env={})


def test_a_link_in_place_of_the_key_file_is_refused(main, tmp_path):
    real = tmp_path / "elsewhere.key"
    real.write_text(FAKE_KEY)
    os.chmod(real, 0o600)
    main.key_file().parent.mkdir(parents=True, exist_ok=True)
    main.key_file().symlink_to(real)
    with pytest.raises(main.KeyProblem, match="not a link"):
        main.read_key(env={})


def test_no_key_says_how_to_add_one(main):
    with pytest.raises(main.KeyProblem) as raised:
        main.read_key(env={})
    assert main.KEY_ENV in str(raised.value) and "README" in str(raised.value)


@pytest.mark.parametrize("text", ["", "   ", "two words", "line\nline"])
def test_an_empty_or_odd_key_file_is_refused_without_showing_it(main, text):
    _key_file(main, text)
    with pytest.raises(main.KeyProblem) as raised:
        main.read_key(env={})
    assert "two" not in str(raised.value) and "line\n" not in str(raised.value)


def test_the_key_file_lives_under_monorobot_home(main, tmp_path):
    assert main.key_file() == tmp_path / "monorobot-home" / "secrets" / "openrouter.key"


def test_logs_never_show_a_key(main, caplog):
    main.install_redaction(FAKE_KEY)
    with caplog.at_level(logging.INFO, logger="scout"):
        main.log.info("the key is %s, and another is sk-or-v1-%s", FAKE_KEY, "z" * 40)
    assert FAKE_KEY not in caplog.text and "sk-or-v1-zzz" not in caplog.text
    assert main.HIDDEN in caplog.text


def test_the_client_never_shows_its_key(main, stand_in):
    client = main.OpenRouter(FAKE_KEY, url=stand_in.url)
    assert FAKE_KEY not in repr(client) and FAKE_KEY not in str(vars(client).get("model"))


# --------------------------------------------------------------------------- settings and the request file


def test_settings_default_without_a_file(main, tmp_path):
    settings, warnings = main.load_settings(tmp_path / "none.json")
    assert (settings.model, settings.fallback_model, settings.effort) == (OPUS, HAIKU, "low")
    assert settings.max_cost_usd == 2.0 and settings.speak is True and warnings == []


def test_settings_take_good_values_and_warn_on_bad_ones(main, tmp_path):
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({
        "model": "openai/gpt-6-astra", "fallback_model": "not a model id", "effort": "extreme",
        "max_cost_usd": 500, "mission": "find the\tred backpack", "speak": "yes", "colour": "red",
    }))
    settings, warnings = main.load_settings(path)
    assert settings.model == "openai/gpt-6-astra" and settings.fallback_model == HAIKU
    assert settings.effort == "low" and settings.max_cost_usd == 2.0 and settings.speak is True
    assert settings.mission == "find the red backpack"
    assert len(warnings) == 5


def test_broken_settings_fall_back_to_the_defaults(main, tmp_path):
    path = tmp_path / "settings.json"
    path.write_text("{not json")
    settings, warnings = main.load_settings(path)
    assert settings.model == OPUS and "not valid JSON" in warnings[0]


def test_the_request_file_gives_a_new_mission_on_each_change(main, tmp_path):
    path = tmp_path / "request.txt"
    requests = main.RequestFile(path)
    assert requests.read() == "" and requests.changed(0.0) is None
    path.write_text("find the red backpack\n")
    assert requests.changed(1.0) == "find the red backpack"
    assert requests.changed(2.0) is None
    path.write_text("find the blue chair, please\n")
    os.utime(path, ns=(1, 10**18))
    assert requests.changed(2.1) is None              # twice a second at most
    assert requests.changed(3.0) == "find the blue chair, please"


def test_a_mission_is_one_printable_line_of_200_characters_at_most(main):
    assert main.clean_text("find\x00 the\nbox\\n " + "x" * 300, main.MISSION_MAX).startswith("find the box n x")
    assert len(main.clean_text("y" * 300, main.MISSION_MAX)) == main.MISSION_MAX


# --------------------------------------------------------------------------- the picture


def test_a_frame_becomes_a_jpeg_at_most_1024_wide_in_the_right_colours(main):
    import cv2

    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[..., 0] = 255                                  # pure red, in the engine's RGB
    jpeg = main.encode_jpeg(frame)
    assert jpeg[:2] == b"\xff\xd8"
    decoded = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape == (576, 1024, 3)
    b, g, r = decoded[288, 512].astype(int)
    assert r > 200 and g < 40 and b < 40


def test_a_small_or_gray_frame_is_kept_as_it_is(main):
    import cv2

    jpeg = main.encode_jpeg(np.full((48, 64), 128, dtype=np.uint8))
    assert cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR).shape == (48, 64, 3)


def test_a_frame_that_is_no_picture_is_refused(main):
    with pytest.raises(ValueError):
        main.encode_jpeg(np.zeros((4,), dtype=np.uint8))


# --------------------------------------------------------------------------- parsing an answer


@pytest.mark.parametrize("action", ["forward_short", "forward_long", "back", "turn_left_30", "turn_right_30",
                                    "turn_left_90", "turn_right_90", "found", "give_up"])
def test_each_allowed_action_parses(main, action):
    decision = main.parse_answer(answer_json(action, seen="A door ahead.", say="Going on."))
    assert (decision.action, decision.seen, decision.say) == (action, "A door ahead.", "Going on.")


def test_exactly_seven_moves_and_two_endings(main):
    assert len(main.MOVES) == 7 and main.ACTIONS[-2:] == ("found", "give_up")
    assert set(main.ANSWER_SCHEMA["properties"]["action"]["enum"]) == set(main.ACTIONS)


@pytest.mark.parametrize("content", [
    "I'd drive forward a little.",
    "[\"forward_short\"]",
    json.dumps({"seen": "x", "say": "y"}),
    json.dumps({"seen": "x", "action": "jump", "say": "y"}),
    json.dumps({"seen": "x", "action": "Forward_Short", "say": "y"}),
    json.dumps({"seen": "x", "action": "forward_short ", "say": "y"}),
    json.dumps({"seen": "x", "action": 3, "say": "y"}),
])
def test_anything_else_is_not_an_answer(main, content):
    with pytest.raises(main.InvalidAnswer):
        main.parse_answer(content)


def test_strings_are_cleaned_and_cut(main):
    decision = main.parse_answer(json.dumps({"seen": "a\u0007b\nc" + "s" * 400, "action": "back",
                                             "say": "\\pau=1000\\ hello " + "w" * 400}))
    assert len(decision.seen) <= main.SEEN_MAX and "\u0007" not in decision.seen and "\n" not in decision.seen
    assert len(decision.say) <= main.SAY_MAX and "\\" not in decision.say


def test_a_fenced_answer_is_read(main):
    assert main.parse_answer("```json\n" + answer_json("found") + "\n```").action == "found"


# --------------------------------------------------------------------------- the client against the stand-in


def _client(main, stand_in, **kwargs):
    return main.OpenRouter(FAKE_KEY, url=stand_in.url, **kwargs)


JPEG = b"\xff\xd8\xff\xe0fake-jpeg"


def test_the_request_is_what_openrouter_expects(main, stand_in):
    stand_in.answer("turn_left_30")
    reply = _client(main, stand_in).decide("the rules", "Mission: find the box", JPEG)

    (seen,) = stand_in.chats()
    assert seen.method == "POST" and seen.path == "/api/v1/chat/completions"
    assert seen.headers["Authorization"] == f"Bearer {FAKE_KEY}"
    assert seen.headers["Content-Type"] == "application/json"
    body = seen.body
    assert body["model"] == OPUS and body["models"] == [OPUS, HAIKU]
    assert body["reasoning"] == {"effort": "low"} and body["max_tokens"] == 3000
    assert body["provider"] == {"require_parameters": True}
    assert body["response_format"]["type"] == "json_schema"
    schema = body["response_format"]["json_schema"]
    assert schema["strict"] is True and schema["schema"]["additionalProperties"] is False
    assert schema["schema"]["properties"]["action"]["enum"] == list(main.ACTIONS)
    assert "temperature" not in body and "tools" not in body and "tool_choice" not in body
    system, user = body["messages"]
    assert system == {"role": "system", "content": "the rules"}
    text, image = user["content"]
    assert text == {"type": "text", "text": "Mission: find the box"}
    assert image["type"] == "image_url"
    prefix = "data:image/jpeg;base64,"
    assert image["image_url"]["url"].startswith(prefix)
    assert base64.b64decode(image["image_url"]["url"][len(prefix):]) == JPEG
    assert (reply.model, reply.tokens_in, reply.tokens_out) == (OPUS, 1412, 803)
    assert reply.cost_usd == pytest.approx(0.0213) and reply.fell_back is False
    assert main.parse_answer(reply.content).action == "turn_left_30"


def test_the_key_check_reports_the_credit_left(main, stand_in):
    assert _client(main, stand_in).check() == "OpenRouter key works: $12.34 of credit left on it."
    assert stand_in.seen[-1].path == "/api/v1/key" and stand_in.seen[-1].headers["Authorization"].endswith(FAKE_KEY)


def test_a_key_with_no_limit_says_so(main, stand_in):
    stand_in.key = Scripted(200, {"data": {"limit": None, "limit_remaining": None, "usage": 1.0}})
    assert "no credit limit" in _client(main, stand_in).check()


@pytest.mark.parametrize(("status", "words"), [
    (401, "key is not valid"), (402, "no credit left"), (403, "refused this request"), (429, "rate-limiting"),
])
def test_the_key_check_says_what_failed(main, stand_in, status, words):
    stand_in.key = Scripted(status, {"error": {"message": f"echo {FAKE_KEY}", "code": status}})
    with pytest.raises(main.ModelError) as raised:
        _client(main, stand_in).check()
    assert words in str(raised.value) and FAKE_KEY not in str(raised.value)


def test_openrouters_own_fallback_answers_and_is_billed_as_such(main, stand_in):
    stand_in.script.append(Scripted(when=lambda body: completion(answer_json("back"), model=body["models"][1],
                                                                 cost=None, tokens=(1000, 200))))
    reply = _client(main, stand_in).decide("s", "t", JPEG)
    assert reply.model == HAIKU
    assert reply.cost_usd == pytest.approx((1000 * 0.10 + 200 * 0.50) / 1e6)     # priced as Haiku


def test_a_provider_outage_asks_the_fallback_model_itself(main, stand_in, caplog):
    stand_in.script.append(Scripted(503, {"error": {"message": "no provider", "code": 503}}))
    stand_in.script.append(Scripted(200, completion(answer_json("found"), model=HAIKU)))
    with caplog.at_level(logging.WARNING, logger="scout"):
        reply = _client(main, stand_in).decide("s", "t", JPEG)
    first, second = stand_in.chats()
    assert first.body["model"] == OPUS and second.body["model"] == HAIKU and "models" not in second.body
    assert reply.fell_back is True and reply.model == HAIKU
    assert "Asking anthropic/claude-haiku-5.5 instead" in caplog.text


def test_a_timeout_tries_the_fallback_then_gives_up(main, stand_in):
    stand_in.script += [Scripted(200, completion(answer_json("back")), delay_s=2.0)] * 2
    client = _client(main, stand_in, timeout_s=0.3)
    with pytest.raises(main.ModelError, match="didn't answer within"):
        client.decide("s", "t", JPEG)
    assert [s.body["model"] for s in stand_in.chats()] == [OPUS, HAIKU]


@pytest.mark.parametrize("status", [400, 401, 402, 403])
def test_a_request_or_key_error_is_not_retried(main, stand_in, status):
    stand_in.script.append(Scripted(status, {"error": {"message": "nope", "code": status}}))
    with pytest.raises(main.ModelError) as raised:
        _client(main, stand_in).decide("s", "t", JPEG)
    assert raised.value.retryable is False and len(stand_in.chats()) == 1


def test_an_error_in_a_200_answer_is_an_error(main, stand_in):
    stand_in.script += [Scripted(200, {"error": {"message": "provider failed mid-answer", "code": 502}})] * 2
    with pytest.raises(main.ModelError, match="provider failed mid-answer"):
        _client(main, stand_in).decide("s", "t", JPEG)


def test_a_refusal_is_a_refusal(main, stand_in):
    stand_in.script.append(Scripted(200, completion(None, refusal="I can't help with steering robots.")))
    with pytest.raises(main.Refusal, match="declined"):
        _client(main, stand_in).decide("s", "t", JPEG)
    assert len(stand_in.chats()) == 1


def test_a_filtered_answer_is_a_refusal(main, stand_in):
    stand_in.script.append(Scripted(200, completion("", finish="content_filter")))
    with pytest.raises(main.Refusal):
        _client(main, stand_in).decide("s", "t", JPEG)


def test_running_out_of_tokens_is_an_error(main, stand_in):
    stand_in.script += [Scripted(200, completion("", finish="length"))] * 2
    with pytest.raises(main.ModelError, match="used up its tokens"):
        _client(main, stand_in).decide("s", "t", JPEG)


def test_malformed_json_from_openrouter_is_an_error(main, stand_in):
    stand_in.script += [Scripted(200, b"{not json")] * 2
    with pytest.raises(main.ModelError, match="not JSON"):
        _client(main, stand_in).decide("s", "t", JPEG)


def test_a_malformed_answer_comes_back_for_the_app_to_judge(main, stand_in):
    stand_in.script.append(Scripted(200, completion("Forward seems fine!")))
    reply = _client(main, stand_in).decide("s", "t", JPEG)
    with pytest.raises(main.InvalidAnswer):
        main.parse_answer(reply.content)


def test_nothing_listening_is_a_clear_error(main):
    client = main.OpenRouter(FAKE_KEY, url="http://127.0.0.1:9/api/v1", timeout_s=1.0)
    with pytest.raises(main.ModelError, match="Can't reach OpenRouter|connection"):
        client.check()


def test_the_address_override_counts_only_on_loopback(main, monkeypatch):
    monkeypatch.setattr(main, "OPENROUTER_BASE", "https://openrouter.ai/api/v1")
    monkeypatch.setenv(main.BASE_URL_ENV, "https://example.invalid/api/v1")
    assert main.base_url() == "https://openrouter.ai/api/v1"
    monkeypatch.setenv(main.BASE_URL_ENV, "http://127.0.0.1:8123/api/v1/")
    assert main.base_url() == "http://127.0.0.1:8123/api/v1"


def test_the_real_address_is_openrouters(main):
    import importlib.util

    spec = importlib.util.spec_from_file_location("scout_fresh", main.__file__)
    text = Path(spec.origin).read_text()
    assert 'OPENROUTER_BASE = "https://openrouter.ai/api/v1"' in text
    assert 'DEFAULT_MODEL = "anthropic/claude-opus-5.5"' in text
    assert 'DEFAULT_FALLBACK = "anthropic/claude-haiku-5.5"' in text and 'DEFAULT_EFFORT = "low"' in text


def test_the_picture_sent_is_a_real_jpeg_of_the_frame(main, stand_in):
    stand_in.answer("found")
    jpeg = main.encode_jpeg(scene(3))
    _client(main, stand_in).decide("s", "t", jpeg)
    url = stand_in.chats()[0].body["messages"][1]["content"][1]["image_url"]["url"]
    assert base64.b64decode(url.split(",", 1)[1]) == jpeg


# --------------------------------------------------------------------------- review fixes: the voice, redirects, cost


def _recorder(tmp_path: Path) -> tuple[str, Path]:
    """A stand-in for /usr/bin/say that writes the arguments it got, one per line."""
    out = tmp_path / "said.txt"
    program = tmp_path / "say-recorder"
    program.write_text(f"#!/bin/sh\nprintf '%s\\n' \"$@\" > '{out}'\n")
    os.chmod(program, 0o700)
    return str(program), out


@pytest.mark.parametrize("text", ["- -f/etc/hosts", "-o/tmp/x.aiff hello", "--input-file=/etc/hosts",
                                  " - -v Alex hi", "[[inpt PHON]] -r 900 fast"])
def test_the_voice_never_hands_say_an_option(main, tmp_path, text):
    program, out = _recorder(tmp_path)
    voice = main.Voice(enabled=True, program=program)
    voice.say(text)
    voice.wait(5.0)
    args = out.read_text().splitlines()
    assert args[0] == "--" and len(args) == 2
    spoken = args[1]
    assert not spoken.startswith("-") and "/" not in spoken and "[" not in spoken and "=" not in spoken


def test_the_voice_says_plain_words_and_nothing_for_dashes(main, tmp_path):
    program, out = _recorder(tmp_path)
    voice = main.Voice(enabled=True, program=program)
    voice.say("- - -")
    assert not out.exists() and voice.said == []
    assert main.speakable("A chair, then a door (ahead)!") == "A chair, then a door (ahead)!"
    assert len(main.speakable("word " * 200)) <= main.SPOKEN_MAX


@pytest.fixture
def elsewhere():
    server = StandIn()
    try:
        yield server
    finally:
        server.close()


@pytest.mark.parametrize("call", ["check", "decide"])
def test_a_redirect_is_never_followed_so_the_key_goes_nowhere_else(main, stand_in, elsewhere, call):
    target = elsewhere.url + ("/key" if call == "check" else "/chat/completions")
    moved = Scripted(302, None, headers={"Location": target})
    stand_in.key = moved
    stand_in.script.append(moved)
    client = _client(main, stand_in)
    with pytest.raises(main.ModelError, match="redirect"):
        client.check() if call == "check" else client.decide("s", "t", JPEG)
    assert elsewhere.seen == []
    assert len(stand_in.chats()) == (1 if call == "decide" else 0)


def test_the_key_header_is_not_one_a_redirect_would_copy(main, stand_in, monkeypatch):
    sent = []
    client = _client(main, stand_in)

    class Opener:
        def open(self, request, timeout):
            sent.append(request)
            raise main.urllib.error.URLError("stop here")

    client._opener = Opener()
    with pytest.raises(main.ModelError):
        client.check()
    (request,) = sent
    assert request.unredirected_hdrs.get("Authorization") == f"Bearer {FAKE_KEY}"
    assert "Authorization" not in request.headers


def test_the_request_asks_for_the_cost(main, stand_in):
    stand_in.answer("found")
    _client(main, stand_in).decide("s", "t", JPEG)
    assert stand_in.chats()[0].body["usage"] == {"include": True}


def test_a_timed_out_attempt_is_counted_at_its_most_with_the_fallback_that_answered(main, stand_in):
    stand_in.script.append(Scripted(200, completion(answer_json("back")), delay_s=2.0))
    stand_in.script.append(Scripted(200, completion(answer_json("found"), model=HAIKU, cost=0.001)))
    reply = _client(main, stand_in, timeout_s=0.3).decide("s", "t", JPEG)
    assert reply.cost_usd == pytest.approx(main.worst_case_attempt([OPUS, HAIKU]) + 0.001)


def test_two_failed_attempts_are_both_counted(main, stand_in):
    stand_in.script += [Scripted(503, {"error": {"message": "down", "code": 503}})] * 2
    with pytest.raises(main.ModelError) as raised:
        _client(main, stand_in).decide("s", "t", JPEG)
    assert raised.value.cost_usd == pytest.approx(main.worst_case_attempt([OPUS, HAIKU])
                                                  + main.worst_case_attempt([HAIKU]))


def test_a_refused_key_costs_nothing(main, stand_in):
    stand_in.script.append(Scripted(401, {"error": {"message": "bad key", "code": 401}}))
    with pytest.raises(main.ModelError) as raised:
        _client(main, stand_in).decide("s", "t", JPEG)
    assert raised.value.cost_usd == 0.0


def test_an_answer_without_its_cost_counts_at_its_most(main, stand_in):
    stand_in.script.append(Scripted(200, completion(answer_json("found"), cost=None, tokens=(0, 0))))
    assert _client(main, stand_in).decide("s", "t", JPEG).cost_usd == pytest.approx(main.worst_case_attempt([OPUS]))


def test_the_worst_case_of_a_decision(main):
    opus = (4000 * 4.0 + 3000 * 20.0) / 1e6
    haiku = (4000 * 0.10 + 3000 * 0.50) / 1e6
    assert main.worst_case_decision(OPUS, HAIKU) == pytest.approx(opus + haiku)
    assert main.worst_case_decision(OPUS, OPUS) == pytest.approx(opus)


@pytest.mark.parametrize("url", [
    "http://127.0.0.1@example.invalid/api/v1", "http://localhost.example.invalid/api/v1",
    "http://127.0.0.1.example.invalid/api/v1", "https://127.0.0.1:9/api/v1", "ftp://127.0.0.1/api/v1",
    "http://10.0.0.5/api/v1",
])
def test_the_test_hook_counts_for_loopback_http_alone(main, monkeypatch, url):
    monkeypatch.setattr(main, "OPENROUTER_BASE", "https://openrouter.ai/api/v1")
    monkeypatch.setenv(main.BASE_URL_ENV, url)
    assert main.base_url() == "https://openrouter.ai/api/v1"
