"""Scout: the iRobot Create 2 looks for something you name, one short, slow move at a time.

You give it a mission ("find the red backpack"). Scout takes a picture with the camera on the
robot's front and sends it, with the mission, to a vision model through OpenRouter. The model
picks the next move from seven fixed ones (forward 0.25 m or 0.5 m, back 0.2 m, or a turn on the
spot of 30 or 90 degrees either way), or answers ``found`` or ``give_up``. Scout runs the move
itself, closed on the wheel odometry, stops, waits half a second and looks again. The robot is
stopped while the model thinks, and the model never sends a speed or a distance.

The rails, all in this file:

- Every drive is 0.12 m/s and every turn 0.6 rad/s; ``_drive()`` refuses anything over 0.15 m/s
  or 0.8 rad/s. No move is longer than 0.5 m, and no drive may end more than 3 m from where the
  mission began. Each move ends by 1.5 times its expected time plus 0.5 s; a guard thread stops
  the wheels if one ever runs a second past that.
- A mission ends after 25 steps or 4 minutes, at a fourth turn in a row with no forward move, or
  when the model's spend reaches the run's budget. A run ends after 15 minutes.
- An answer that isn't one of the moves gets one retry; a second one stops the mission and says
  why. So does a refusal, a model or network failure, a missing picture, or a move that ends by
  its time limit with less than half of its way done (something in the way, or the robot's own
  safety stop).
- The robot runs in Safe mode: its firmware stops the wheels at a cliff, a wheel drop or the
  charger. When the engine passes the robot's sensors to the app (``get_sensors()``), Scout
  also stops at once on a bump and backs off 10 cm, and ends the mission at a cliff, a wheel
  drop or anything but Safe mode, without driving again.
- A Stop (the window's, or Ctrl+C) ends it at once; the engine stops the wheels.

The work runs as phases in ``loop()`` (``waiting``, ``looking``, ``thinking``, ``moving``,
``settling``), so a Stop lands on any tick. The model call runs on a thread of its own.

The OpenRouter key comes from ``OPENROUTER_API_KEY``, else from
``~/.monorobot/secrets/openrouter.key`` (under ``MONOROBOT_HOME``), which must be yours and
readable by no one else (mode 0600 or 0400). It is kept in memory only and never logged.
The mission comes from ``request.txt`` in the app's data folder (the ``ask`` helper in the README
writes it), else from ``settings.json``'s ``mission``. HTTP is the standard library's.
"""

from __future__ import annotations

import base64
import json
import logging
import math
import os
import re
import ssl
import stat
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from monorobot.sdk.app import App

try:
    from monorobot.hal.rpc_protocol import StoppedByUser
except ImportError:  # pragma: no cover - an engine without it
    class StoppedByUser(RuntimeError):  # type: ignore[no-redef]
        """Stand-in: no command is ever refused this way."""

log = logging.getLogger("scout")

APP_NAME = "scout"
ROBOT_TYPES = frozenset({"irobot_create2"})
CAMERA = "front_cam"

# --------------------------------------------------------------------------- motion: the hard caps

LINEAR_SPEED_M_S = 0.12      # every drive, forward or back
TURN_SPEED_RAD_S = 0.6       # every turn on the spot
MAX_LINEAR_SPEED_M_S = 0.15  # _drive() refuses anything faster, whatever happens
MAX_TURN_SPEED_RAD_S = 0.8
MAX_MOVE_M = 0.5             # no single drive is longer, by the odometry
MAX_DRIVE_M = 0.55           # and none runs long enough to go further at its speed, whatever the odometry says
LEASH_M = 1.2                # no drive may end further than this from where the run began, by the odometry
BACK_M = 0.10                # backward drives (blind: the camera faces forward), only right after a bump
SETTLE_S = 0.5               # still after each move, before the next picture
MOVE_TIMEOUT_FACTOR = 1.5    # a move ends by 1.5 times its expected time...
MOVE_TIMEOUT_EXTRA_S = 0.5   # ...plus this; a drive also GUARD_MARGIN_S before the guard's time
GUARD_MARGIN_S = 0.2
GUARD_POLL_S = 0.05          # the guard thread looks this often; it fires two looks before a drive's cap
SHORT_FRACTION = 0.5         # ended by its time limit with less than this much of its way done: blocked
GUARD_GRACE_S = 1.0          # the guard thread stops a turn that outlives its limit by this (a drive at its cap)
SENSOR_MAX_AGE_S = 1.0       # an older bumper reading is no reading
ODOMETRY_MAX_AGE_S = 0.5     # an older telemetry frame (where odometry comes from) is no odometry
OI_MODE_SAFE = 2

# --------------------------------------------------------------------------- budgets

MAX_STEPS = 25               # decisions per mission
MISSION_TIME_S = 240.0
RUN_TIME_S = 900.0
MAX_TURNS_IN_A_ROW = 3       # the fourth turn with no forward move in between ends the mission
MAX_BUMPS = 3                # per mission
MIN_BATTERY_PCT = 20.0
THINK_LIMIT_S = 60.0         # one decision, its fallback included, ends by then
NO_PICTURE_S = 5.0
REQUEST_POLL_S = 0.5         # request.txt is checked twice a second
WAITING_NOTE_S = 30.0
DEFAULT_MAX_COST_USD = 2.00
MAX_COST_CAP_USD = 20.00

# --------------------------------------------------------------------------- the model

OPENROUTER_BASE = "https://openrouter.ai/api/v1"
BASE_URL_ENV = "SCOUT_OPENROUTER_URL"   # tests only: honoured for a loopback http address alone
DEFAULT_MODEL = "anthropic/claude-opus-5.5"
DEFAULT_FALLBACK = "anthropic/claude-haiku-5.5"
DEFAULT_EFFORT = "low"
EFFORTS = ("low", "medium", "high")
REQUEST_TIMEOUT_S = 25.0
MAX_TOKENS = 3000            # reasoning plus the answer
INPUT_TOKENS_MAX = 4000      # more than one step's picture, rules and history: for the worst-case cost
MAX_RESPONSE_BYTES = 1_000_000
JPEG_WIDTH = 1024
JPEG_QUALITY = 80
SEEN_MAX = 150
SAY_MAX = 100
SPOKEN_MAX = 200             # what /usr/bin/say gets, at most
MISSION_MAX = 200
HISTORY_STEPS = 3
# Per million tokens, input and output (OpenRouter's list, 2026-10-30): for the cost line when the
# answer carries no cost of its own. A model not listed is priced as the dearest.
PRICES_PER_M: dict[str, tuple[float, float]] = {
    "anthropic/claude-opus-5.5": (4.0, 20.0),
    "anthropic/claude-fable-5.1": (10.0, 50.0),
    "openai/gpt-6-astra": (10.0, 50.0),
    "anthropic/claude-haiku-5.5": (0.10, 0.50),
    "openai/gpt-6-luna": (0.10, 0.50),
}
UNKNOWN_PRICE = (10.0, 50.0)
MODEL_ID = re.compile(r"[a-z0-9][a-z0-9._-]*/[a-z0-9][a-z0-9._:-]*")
KEY_ENV = "OPENROUTER_API_KEY"
KEY_SHAPE = re.compile(r"sk-or-[A-Za-z0-9_-]+")
HIDDEN = "[key hidden]"
SAY = "/usr/bin/say"
FOUND_TUNE = [(72, 10), (76, 10), (79, 10), (84, 24)]


# --------------------------------------------------------------------------- the moves


@dataclass(frozen=True)
class Move:
    """One move the model may choose: ``meters`` along the heading (negative backward), or ``degrees`` on the spot
    (positive to the left)."""

    name: str
    meters: float = 0.0
    degrees: float = 0.0
    words: str = ""

    @property
    def is_turn(self) -> bool:
        return self.degrees != 0.0

    @property
    def goal(self) -> float:
        """How far it goes: metres, or radians for a turn."""
        return math.radians(abs(self.degrees)) if self.is_turn else abs(self.meters)

    @property
    def expected_s(self) -> float:
        return self.goal / (TURN_SPEED_RAD_S if self.is_turn else LINEAR_SPEED_M_S)

    @property
    def cap_s(self) -> float | None:
        """A drive's time cap: at its speed it can't go further than ``MAX_DRIVE_M`` in this time. None for a turn."""
        return None if self.is_turn else MAX_DRIVE_M / LINEAR_SPEED_M_S

    @property
    def _limit_s(self) -> float:
        return MOVE_TIMEOUT_FACTOR * self.expected_s + MOVE_TIMEOUT_EXTRA_S

    @property
    def guard_s(self) -> float:
        """When the guard thread stops the wheels if the loop hasn't: before a drive's cap, after a turn's limit."""
        late = self._limit_s + GUARD_GRACE_S
        return late if self.cap_s is None else min(late, self.cap_s - 2 * GUARD_POLL_S)

    @property
    def timeout_s(self) -> float:
        """When the loop ends the move, done or not."""
        return self._limit_s if self.cap_s is None else min(self._limit_s, self.guard_s - GUARD_MARGIN_S)

    def command(self) -> tuple[float, float]:
        """``(vx m/s, vyaw rad/s)`` for ``move_base``."""
        if self.is_turn:
            return 0.0, math.copysign(TURN_SPEED_RAD_S, self.degrees)
        return math.copysign(LINEAR_SPEED_M_S, self.meters), 0.0


MOVES: dict[str, Move] = {m.name: m for m in (
    Move("forward_short", meters=0.25, words="drive 0.25 m forward"),
    Move("forward_long", meters=0.5, words="drive 0.5 m forward"),
    Move("back", meters=-BACK_M, words="drive 0.1 m backward, only right after a bump (the camera can't see behind)"),
    Move("turn_left_30", degrees=30.0, words="turn 30 degrees to the left on the spot"),
    Move("turn_right_30", degrees=-30.0, words="turn 30 degrees to the right on the spot"),
    Move("turn_left_90", degrees=90.0, words="turn 90 degrees to the left on the spot"),
    Move("turn_right_90", degrees=-90.0, words="turn 90 degrees to the right on the spot"),
)}
FOUND, GIVE_UP = "found", "give_up"
ACTIONS: tuple[str, ...] = (*MOVES, FOUND, GIVE_UP)
BACK_OFF = Move("back_off", meters=-BACK_M, words="back off 10 cm")
FORWARD = frozenset({"forward_short", "forward_long"})


def check_moves() -> None:
    """Every move stays inside the caps. Raises ``RuntimeError`` otherwise."""
    for move in (*MOVES.values(), BACK_OFF):
        vx, vyaw = move.command()
        if abs(move.meters) > MAX_MOVE_M or abs(vx) > MAX_LINEAR_SPEED_M_S or abs(vyaw) > MAX_TURN_SPEED_RAD_S:
            raise RuntimeError(f"move {move.name} is outside Scout's caps")
        if move.meters < 0 and abs(move.meters) > BACK_M:
            raise RuntimeError(f"move {move.name} backs up further than {BACK_M} m")
        late = move.guard_s + GUARD_POLL_S
        if not move.is_turn and (abs(vx) * late > MAX_DRIVE_M + 1e-9 or move.timeout_s >= move.guard_s):
            raise RuntimeError(f"move {move.name} could run past {MAX_DRIVE_M} m")


ANSWER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "seen": {"type": "string", "description": "What the picture shows, in one short sentence."},
        "action": {"type": "string", "enum": list(ACTIONS)},
        "say": {"type": "string", "description": "One short sentence to say out loud, or an empty string."},
    },
    "required": ["seen", "action", "say"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = "\n".join([
    "You steer a small, slow, round floor robot that is looking for something in a room.",
    "A camera on its front, close to the floor, shows you what is ahead. Each turn you get one picture",
    "and choose exactly one action:",
    *[f"- {m.name}: {m.words}" for m in MOVES.values()],
    f"- {FOUND}: the thing in the mission is right in front of the robot and fills a good part of the picture",
    f"- {GIVE_UP}: you can't find it, or it isn't safe to go on",
    "Rules:",
    "- Never drive toward anything closer than about half a metre. If something is close ahead, turn.",
    "- back is only for right after a bump: at any other time it is not done.",
    "- Stairs, a drop, a table edge or anything fragile ahead: turn away, or give up.",
    "- Prefer turning to look around before driving far.",
    f"- At most {MAX_TURNS_IN_A_ROW} turns in a row: a fourth turn without driving forward ends the mission.",
    "- Choose found only when you are sure it is the thing in the mission, and it is close.",
    "- If people are in view, say only that a person is there. Never guess who they are or anything about them.",
    "Answer with one JSON object only: {\"seen\": ..., \"action\": ..., \"say\": ...}.",
    f"\"seen\": what the picture shows, at most {SEEN_MAX} characters.",
    f"\"say\": one short, friendly sentence the robot says out loud, at most {SAY_MAX} characters, or \"\".",
])


# --------------------------------------------------------------------------- files: the key, settings, the request


class ScoutCannotStart(RuntimeError):
    """A reason Scout doesn't start, in words for the person running it."""


class KeyProblem(ScoutCannotStart):
    """The OpenRouter key can't be used. The message never holds the key."""


def monorobot_home() -> Path:
    return Path(os.environ.get("MONOROBOT_HOME") or Path.home() / ".monorobot").expanduser()


def key_file() -> Path:
    return monorobot_home() / "secrets" / "openrouter.key"


def data_dir() -> Path:
    """This app's data folder: ``MONOROBOT_APP_DATA`` under Robot App Store, else ``<monorobot home>/data/scout``."""
    return Path(os.environ.get("MONOROBOT_APP_DATA") or monorobot_home() / "data" / APP_NAME)


def shown(path: Path) -> str:
    """``path`` with the home folder written ``~``."""
    home = str(Path.home())
    text = str(path)
    return "~" + text[len(home):] if home and text.startswith(home + os.sep) else text


def read_key(env: Mapping[str, str] | None = None, path: Path | None = None) -> str:
    """The OpenRouter key: ``OPENROUTER_API_KEY``, else the key file. ``KeyProblem`` says what to fix.

    The file must be a plain file (not a link), owned by this user, with no access for anyone else
    (0600 or 0400). The key is never put in a message.
    """
    env = os.environ if env is None else env
    key = (env.get(KEY_ENV) or "").strip()
    if key:
        _check_key_text(key, KEY_ENV)
        return key
    path = key_file() if path is None else path
    where = shown(path)
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except FileNotFoundError:
        raise KeyProblem(
            f"No OpenRouter key: set {KEY_ENV}, or write the key to {where} (see the README)."
        ) from None
    except OSError as exc:
        raise KeyProblem(f"Can't open {where} ({exc.strerror}): it must be a plain file, not a link.") from None
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise KeyProblem(f"{where} is not a plain file.")
        if info.st_uid != os.getuid():
            raise KeyProblem(f"{where} belongs to another user. Write it again as yourself (see the README).")
        if info.st_mode & 0o077:
            raise KeyProblem(
                f"{where} can be read by other users of this computer, so Scout won't use it. "
                f"Fix it with: chmod 600 {where}"
            )
        if info.st_size > 4096:
            raise KeyProblem(f"{where} is too big to be a key.")
        raw = os.read(fd, 4097)
    finally:
        os.close(fd)
    key = raw.decode("utf-8", "replace").strip()
    if not key:
        raise KeyProblem(f"{where} is empty. Write the key again (see the README).")
    _check_key_text(key, where)
    return key


def _check_key_text(key: str, where: str) -> None:
    if len(key) > 512 or any(ch.isspace() or not ch.isprintable() for ch in key):
        raise KeyProblem(f"The key in {where} doesn't look like a key (spaces, more than one line, or too long).")


def redact(text: str, secrets: tuple[str, ...] = ()) -> str:
    """``text`` with each of ``secrets`` and anything shaped like an OpenRouter key blanked."""
    for secret in secrets:
        if secret:
            text = text.replace(secret, HIDDEN)
    return KEY_SHAPE.sub(HIDDEN, text)


class Redact(logging.Filter):
    """Blanks the key, and anything shaped like one, in every log line that passes."""

    def __init__(self) -> None:
        super().__init__()
        self.secrets: tuple[str, ...] = ()

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:  # noqa: BLE001 - a record that can't be formatted is left to logging
            return True
        clean = redact(message, self.secrets)
        if clean != message:
            record.msg, record.args = clean, None
        return True


REDACT = Redact()


def install_redaction(key: str | None = None) -> None:
    """Put ``REDACT`` on Scout's logger and on every handler of the root logger, and teach it ``key``."""
    if key:
        REDACT.secrets = tuple(sorted({*REDACT.secrets, key}))
    for target in (log, *logging.getLogger().handlers):
        if REDACT not in target.filters:
            target.addFilter(REDACT)


def clean_text(value: Any, limit: int) -> str:
    """Printable text on one line, at most ``limit`` characters; anything not a string is ``""``."""
    if not isinstance(value, str):
        return ""
    text = "".join(ch if ch.isprintable() else " " for ch in value).replace("\\", " ")
    return " ".join(text.split())[:limit].rstrip()


@dataclass
class Settings:
    """``settings.json`` in the data folder. Optional; every key has a default."""

    model: str = DEFAULT_MODEL
    fallback_model: str = DEFAULT_FALLBACK
    effort: str = DEFAULT_EFFORT
    max_cost_usd: float = DEFAULT_MAX_COST_USD
    mission: str = ""
    speak: bool = True


def load_settings(path: Path) -> tuple[Settings, list[str]]:
    """``(settings, warnings)``: a value that isn't usable keeps its default, with a warning."""
    settings, warnings = Settings(), []
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return settings, warnings
    except OSError as exc:
        return settings, [f"Can't read {shown(path)} ({exc.strerror}); using the defaults."]
    try:
        data = json.loads(text)
    except ValueError:
        return settings, [f"{shown(path)} is not valid JSON; using the defaults."]
    if not isinstance(data, dict):
        return settings, [f"{shown(path)} is not a JSON object; using the defaults."]
    for name, value in data.items():
        if name in ("model", "fallback_model"):
            if isinstance(value, str) and MODEL_ID.fullmatch(value.strip()):
                setattr(settings, name, value.strip())
            else:
                warnings.append(f"settings: {name} must be an OpenRouter model id such as {DEFAULT_MODEL}; ignored.")
        elif name == "effort":
            if value in EFFORTS:
                settings.effort = value
            else:
                warnings.append(f"settings: effort must be one of {', '.join(EFFORTS)}; ignored.")
        elif name == "max_cost_usd":
            ok = isinstance(value, (int, float)) and not isinstance(value, bool) and 0 < value <= MAX_COST_CAP_USD
            if ok:
                settings.max_cost_usd = float(value)
            else:
                warnings.append(
                    f"settings: max_cost_usd must be a number above 0 and at most {MAX_COST_CAP_USD:.0f}; ignored."
                )
        elif name == "mission":
            settings.mission = clean_text(value, MISSION_MAX)
        elif name == "speak":
            if isinstance(value, bool):
                settings.speak = value
            else:
                warnings.append("settings: speak must be true or false; ignored.")
        else:
            warnings.append(f"settings: {clean_text(name, 40)!r} is not a Scout setting; ignored.")
    return settings, warnings


class RequestFile:
    """``request.txt``: each change (time or size) is a new mission. Read at most twice a second."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._seen: tuple[int, int] | None = None
        self._next = 0.0

    def _stamp(self) -> tuple[int, int] | None:
        try:
            info = self.path.stat()
        except OSError:
            return None
        return info.st_mtime_ns, info.st_size

    def read(self) -> str:
        """The mission in the file now (``""`` when none), and it counts as seen."""
        self._seen = self._stamp()
        try:
            return clean_text(self.path.read_text(encoding="utf-8", errors="replace"), MISSION_MAX)
        except OSError:
            return ""

    def changed(self, now: float) -> str | None:
        """A new mission when the file changed since it was last read, else None."""
        if now < self._next:
            return None
        self._next = now + REQUEST_POLL_S
        stamp = self._stamp()
        if stamp is None or stamp == self._seen:
            return None
        text = self.read()
        return text or None


# --------------------------------------------------------------------------- the picture


def newest_frame(camera: Any, last_seq: int | None) -> tuple[Any, int | None]:
    """``(frame, seq)`` for the camera's newest frame not seen yet, else ``(None, last_seq)``.

    A camera in its own process (the default) shares numbered frames; one in the app's process is
    read with ``get_frame()``.
    """
    latest = getattr(camera, "latest_frame", None)
    if callable(latest):
        frame, seq = latest()
        if frame is None or seq == last_seq:
            return None, last_seq
        return frame, seq
    return camera.get_frame(), None


def encode_jpeg(frame: Any, width: int = JPEG_WIDTH, quality: int = JPEG_QUALITY) -> bytes:
    """A camera frame (RGB, as the engine gives it) as JPEG bytes, at most ``width`` pixels wide."""
    import cv2
    import numpy as np

    image = np.asarray(frame)
    if image.ndim == 2:
        image = np.stack([image] * 3, axis=-1)
    if image.ndim != 3 or image.shape[2] not in (3, 4) or image.size == 0:
        raise ValueError(f"a camera frame must be an RGB picture, got shape {image.shape}")
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(np.ascontiguousarray(image[..., :3]), cv2.COLOR_RGB2BGR)
    height, wide = bgr.shape[:2]
    if wide > width:
        bgr = cv2.resize(bgr, (width, max(1, round(height * width / wide))), interpolation=cv2.INTER_AREA)
    ok, buffer = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("the picture could not be made into a JPEG")
    return buffer.tobytes()


# --------------------------------------------------------------------------- OpenRouter


class ModelError(RuntimeError):
    """The model gave no usable reply. ``retryable``: another model may still answer (a timeout, a 5xx, a 429).

    ``maybe_billed``: the request reached OpenRouter and may have been charged (a timeout, a 5xx, a broken
    answer). ``cost_usd`` is what the failed attempts are counted at: their own cost when the answer said,
    else the most they could have cost.
    """

    def __init__(self, message: str, *, retryable: bool = False, maybe_billed: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.maybe_billed = maybe_billed
        self.cost_usd = 0.0


class Refusal(ModelError):
    """The model declined to answer."""


class InvalidAnswer(ModelError):
    """The model's answer is not one of the allowed moves, or not JSON."""


@dataclass
class Reply:
    """The model's text and what it cost."""

    content: str
    model: str
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    fell_back: bool = False


@dataclass
class Decision:
    seen: str
    action: str
    say: str


def parse_answer(content: str) -> Decision:
    """The model's JSON as a ``Decision``, else ``InvalidAnswer``. Strings are cleaned and cut to length."""
    text = content.strip()
    if text.startswith("```"):
        text = text.strip("`").strip()
        if text[:4].lower() == "json":
            text = text[4:].strip()
    try:
        data = json.loads(text)
    except ValueError:
        raise InvalidAnswer("the answer was not JSON") from None
    if not isinstance(data, dict):
        raise InvalidAnswer("the answer was not one JSON object")
    action = data.get("action")
    if not isinstance(action, str):
        raise InvalidAnswer("the answer named no action")
    if action not in ACTIONS:
        raise InvalidAnswer(f"the answer chose {clean_text(action, 40)!r}, which is not one of the actions")
    return Decision(seen=clean_text(data.get("seen"), SEEN_MAX), action=action,
                    say=clean_text(data.get("say"), SAY_MAX))


def estimate_cost(model: str, tokens_in: int, tokens_out: int) -> float:
    price_in, price_out = PRICES_PER_M.get(model, UNKNOWN_PRICE)
    return (tokens_in * price_in + tokens_out * price_out) / 1_000_000


def worst_case_attempt(models: list[str]) -> float:
    """The most one request to ``models`` can cost: a full picture and prompt in, every token out, the dearest model."""
    return max(estimate_cost(m, INPUT_TOKENS_MAX, MAX_TOKENS) for m in models)


def worst_case_decision(model: str, fallback: str) -> float:
    """The most one decision can cost: the first request, and the one to the fallback model after it."""
    if fallback in ("", model):
        return worst_case_attempt([model])
    return worst_case_attempt([model, fallback]) + worst_case_attempt([fallback])


def _usage_cost(data: Mapping[str, Any]) -> float | None:
    """What an answer says it cost, else an estimate from its token counts, else None."""
    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    cost = usage.get("cost")
    if isinstance(cost, (int, float)) and not isinstance(cost, bool) and math.isfinite(cost) and cost >= 0:
        return float(cost)
    tokens_in, tokens_out = _count(usage.get("prompt_tokens")), _count(usage.get("completion_tokens"))
    if tokens_in or tokens_out:
        model = data.get("model") if isinstance(data.get("model"), str) else ""
        return estimate_cost(model, tokens_in, tokens_out)
    return None


def base_url() -> str:
    """OpenRouter's address. ``SCOUT_OPENROUTER_URL`` is a test hook only: it counts for a loopback http address
    (a test's stand-in on this computer) and nothing else. Robot App Store never passes it to an app."""
    override = os.environ.get(BASE_URL_ENV, "").strip()
    if override:
        parts = urllib.parse.urlsplit(override)
        if parts.scheme == "http" and parts.hostname in ("127.0.0.1", "localhost", "::1"):
            return override.rstrip("/")
        log.warning("%s is not a loopback http address, so it is ignored.", BASE_URL_ENV)
    return OPENROUTER_BASE


def _ssl_context() -> ssl.SSLContext:
    """The default trust store, or ``certifi``'s when it is there and ``SSL_CERT_FILE`` isn't set."""
    if not os.environ.get("SSL_CERT_FILE"):
        try:
            import certifi

            return ssl.create_default_context(cafile=certifi.where())
        except Exception as exc:  # noqa: BLE001 - no certifi here: the default store
            log.debug("certifi not used (%s); the default trust store it is.", type(exc).__name__)
    return ssl.create_default_context()


_STATUS_WORDS = {
    400: "OpenRouter refused the request (400)",
    401: "OpenRouter says the key is not valid (401). Check the key file or OPENROUTER_API_KEY",
    402: "The OpenRouter key has no credit left (402). Add credit, or raise the key's limit",
    403: "OpenRouter refused this request (403): moderation, or the key's own limit",
    408: "OpenRouter timed out (408)",
    429: "OpenRouter is rate-limiting this key (429). Wait a minute and run again",
    502: "No model provider answered (502)",
    503: "No model provider can take this request now (503)",
}
_RETRYABLE = frozenset({408, 429, 500, 502, 503, 504})
_MAYBE_BILLED = frozenset({408, 500, 502, 503, 504})


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuses every redirect: a request, and the key with it, goes to OpenRouter's own address or nowhere."""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> None:
        return None


class OpenRouter:
    """OpenRouter's chat completions, with the standard library's HTTP. Holds the key; never shows it."""

    def __init__(self, key: str, *, model: str = DEFAULT_MODEL, fallback: str = DEFAULT_FALLBACK,
                 effort: str = DEFAULT_EFFORT, url: str | None = None, timeout_s: float = REQUEST_TIMEOUT_S) -> None:
        self._key = key
        self.model = model
        self.fallback = fallback
        self.effort = effort
        self.url = (url or base_url()).rstrip("/")
        self.timeout_s = timeout_s
        self._ssl = _ssl_context() if self.url.startswith("https:") else None
        handlers: list[Any] = [_NoRedirect()]
        if self._ssl is not None:
            handlers.append(urllib.request.HTTPSHandler(context=self._ssl))
        self._opener = urllib.request.build_opener(*handlers)

    def __repr__(self) -> str:
        return f"OpenRouter(model={self.model!r}, fallback={self.fallback!r})"

    def check(self) -> str:
        """``GET /key``: one log line on the key's credit. ``ModelError`` when the key or the connection fails."""
        data = self._call("GET", "/key", None).get("data")
        data = data if isinstance(data, dict) else {}
        left = data.get("limit_remaining")
        if isinstance(left, (int, float)) and not isinstance(left, bool):
            return f"OpenRouter key works: ${left:,.2f} of credit left on it."
        return "OpenRouter key works (no credit limit is set on it; OpenRouter suggests one)."

    def worst_case(self) -> float:
        """The most one ``decide()`` can cost."""
        return worst_case_decision(self.model, self.fallback)

    def decide(self, system: str, text: str, jpeg: bytes) -> Reply:
        """The model's text for ``text`` and the picture. Tries the fallback once on a retryable failure.

        The reply's (or the error's) ``cost_usd`` counts every attempt that may have been charged.
        """
        models = [self.model] if self.fallback in ("", self.model) else [self.model, self.fallback]
        try:
            return self._ask(models, system, text, jpeg)
        except ModelError as first:
            if not first.retryable or len(models) == 1:
                raise
            log.warning("%s. Asking %s instead.", first, self.fallback)
            try:
                reply = self._ask([self.fallback], system, text, jpeg)
            except ModelError as second:
                second.cost_usd += first.cost_usd
                raise second from None
            reply.cost_usd += first.cost_usd
            reply.fell_back = True
            return reply

    def request_body(self, models: list[str], system: str, text: str, jpeg: bytes) -> dict[str, Any]:
        image = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
        body: dict[str, Any] = {
            "model": models[0],
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": [
                    {"type": "text", "text": text},
                    {"type": "image_url", "image_url": {"url": image}},
                ]},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "scout_step", "strict": True, "schema": ANSWER_SCHEMA},
            },
            "provider": {"require_parameters": True},
            "reasoning": {"effort": self.effort},
            "max_tokens": MAX_TOKENS,
            "usage": {"include": True},
        }
        if len(models) > 1:
            body["models"] = list(models)     # OpenRouter tries them in order
        return body

    def _ask(self, models: list[str], system: str, text: str, jpeg: bytes) -> Reply:
        try:
            data = self._call("POST", "/chat/completions", self.request_body(models, system, text, jpeg))
        except ModelError as exc:
            exc.cost_usd = worst_case_attempt(models) if exc.maybe_billed else 0.0
            raise
        try:
            return self._reply(data, models[0])
        except ModelError as exc:                 # an answer came: it may have been charged
            known = _usage_cost(data)
            exc.cost_usd = worst_case_attempt(models) if known is None else known
            raise

    def _reply(self, data: dict[str, Any], asked: str) -> Reply:
        error = data.get("error")
        if error:
            raise ModelError(f"OpenRouter: {_error_words(error)}", retryable=True)
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise ModelError("OpenRouter's answer had no choices", retryable=True)
        choice = choices[0]
        if choice.get("error"):
            raise ModelError(f"OpenRouter: {_error_words(choice['error'])}", retryable=True)
        message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
        refusal = message.get("refusal")
        if isinstance(refusal, str) and refusal.strip():
            raise Refusal(f"the model declined: {clean_text(refusal, 120)}")
        content = message.get("content")
        if isinstance(content, list):
            content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
        finish = choice.get("finish_reason")
        if not isinstance(content, str) or not content.strip():
            if finish == "content_filter":
                raise Refusal("the model's answer was withheld by a content filter")
            if finish == "length":
                raise ModelError("the model used up its tokens before answering", retryable=True)
            raise ModelError("the model answered with nothing", retryable=True)
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        tokens_in = _count(usage.get("prompt_tokens"))
        tokens_out = _count(usage.get("completion_tokens"))
        model = data.get("model") if isinstance(data.get("model"), str) else asked
        cost = _usage_cost({**data, "model": model})
        if cost is None:
            cost = worst_case_attempt([model])    # an answer that says nothing of its cost counts at its most
        return Reply(content=content, model=clean_text(model, 80), tokens_in=tokens_in, tokens_out=tokens_out,
                     cost_usd=float(cost))

    def _call(self, method: str, path: str, body: dict[str, Any] | None) -> dict[str, Any]:
        headers = {"Accept": "application/json", "X-OpenRouter-Title": "Scout"}
        data = None
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(self.url + path, data=data, headers=headers, method=method)
        # Never copied to another request, and no redirect is followed (_NoRedirect): the key reaches this URL only.
        request.add_unredirected_header("Authorization", f"Bearer {self._key}")
        try:
            with self._opener.open(request, timeout=self.timeout_s) as response:
                raw = response.read(MAX_RESPONSE_BYTES + 1)
        except urllib.error.HTTPError as exc:
            if 300 <= exc.code < 400:
                raise ModelError(f"OpenRouter answered with a redirect ({exc.code}). Scout never follows one, "
                                 "so the key went nowhere else") from None
            words = _STATUS_WORDS.get(exc.code, f"OpenRouter answered with status {exc.code}")
            detail = _http_error_detail(exc)
            raise ModelError(f"{words}{': ' + detail if detail else ''}", retryable=exc.code in _RETRYABLE,
                             maybe_billed=exc.code in _MAYBE_BILLED) from None
        except TimeoutError:
            raise ModelError(f"OpenRouter didn't answer within {self.timeout_s:.0f} s", retryable=True,
                             maybe_billed=True) from None
        except urllib.error.URLError as exc:
            reason = exc.reason
            if isinstance(reason, TimeoutError):
                raise ModelError(f"OpenRouter didn't answer within {self.timeout_s:.0f} s", retryable=True,
                                 maybe_billed=True) from None
            if isinstance(reason, ssl.SSLError):
                raise ModelError(
                    f"TLS to OpenRouter failed ({clean_text(str(reason), 120)}). If this Python can't check "
                    "certificates, set SSL_CERT_FILE to a CA bundle"
                ) from None
            raise ModelError(f"Can't reach OpenRouter ({clean_text(str(reason), 120)})", retryable=True) from None
        except (ConnectionError, OSError) as exc:
            raise ModelError(f"The connection to OpenRouter failed ({type(exc).__name__})", retryable=True,
                             maybe_billed=True) from None
        if len(raw) > MAX_RESPONSE_BYTES:
            raise ModelError("OpenRouter's answer was too big", maybe_billed=True)
        try:
            parsed = json.loads(raw)
        except ValueError:
            raise ModelError("OpenRouter's answer was not JSON", retryable=True, maybe_billed=True) from None
        if not isinstance(parsed, dict):
            raise ModelError("OpenRouter's answer was not a JSON object", retryable=True, maybe_billed=True)
        return parsed


def _count(value: Any) -> int:
    return int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0 else 0


def _error_words(error: Any) -> str:
    if isinstance(error, dict):
        message = error.get("message")
        code = error.get("code")
        words = clean_text(message, 160) if isinstance(message, str) else "an error"
        return f"{words} ({code})" if isinstance(code, (int, str)) and str(code) else words
    return clean_text(str(error), 160) or "an error"


def _http_error_detail(exc: urllib.error.HTTPError) -> str:
    try:
        raw = exc.read(64 * 1024)
        data = json.loads(raw)
    except Exception:  # noqa: BLE001 - no detail is fine
        return ""
    error = data.get("error") if isinstance(data, dict) else None
    if isinstance(error, dict) and isinstance(error.get("message"), str):
        return redact(clean_text(error["message"], 160))
    return ""


# --------------------------------------------------------------------------- helpers the app uses


_UNSPEAKABLE = re.compile(r"[^\w .,!?'\";:()%&+-]")


def speakable(text: Any, limit: int = SPOKEN_MAX) -> str:
    """Plain words for ``/usr/bin/say``: letters, digits, spaces and plain punctuation, never a leading dash.

    ``say`` reads options joined to their value (``-f<file>`` reads a file aloud, ``-o<file>`` writes one), so
    nothing it is handed may look like one; ``Voice`` also puts ``--`` before the text.
    """
    text = _UNSPEAKABLE.sub(" ", clean_text(text, 4 * limit))
    return " ".join(text.split()).lstrip("- ").strip()[:limit].rstrip()


class Voice:
    """Speaks through macOS's ``/usr/bin/say``, one sentence at a time; quiet where it isn't, or with speak off."""

    def __init__(self, enabled: bool = True, program: str | None = None) -> None:
        self.program = program if program is not None else SAY
        self.enabled = enabled
        self.said: list[str] = []
        self._proc: subprocess.Popen[bytes] | None = None

    def say(self, text: str) -> None:
        text = speakable(text)
        if not text:
            return
        self.said.append(text)
        if not self.enabled or not os.access(self.program, os.X_OK):
            return
        self.stop()
        try:
            self._proc = subprocess.Popen([self.program, "--", text], stdin=subprocess.DEVNULL,
                                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError:
            self.enabled = False

    def wait(self, timeout_s: float) -> None:
        if self._proc is not None:
            try:
                self._proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                self.stop()

    def stop(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()


class Pending:
    """A model call on a thread of its own: ``done`` is set once ``result`` or ``error`` is."""

    def __init__(self, work: Callable[[], Any], *, inline: bool = False) -> None:
        self.done = threading.Event()
        self.result: Any = None
        self.error: BaseException | None = None
        if inline:
            self._run(work)
        else:
            threading.Thread(target=self._run, args=(work,), daemon=True, name="scout-model").start()

    def _run(self, work: Callable[[], Any]) -> None:
        try:
            self.result = work()
        except BaseException as exc:  # noqa: BLE001 - handed to the loop, which says what happened
            self.error = exc
        finally:
            self.done.set()


class MoveGuard:
    """Stops the wheels if a move runs past its limit: a loop that got stuck never leaves them turning."""

    def __init__(self, robot: Any, clock: Callable[[], float]) -> None:
        self.robot = robot
        self.clock = clock
        self.fired = 0
        self._deadline: float | None = None
        self._lock = threading.Lock()
        self._closed = threading.Event()
        self._thread = threading.Thread(target=self._watch, daemon=True, name="scout-move-guard")
        self._thread.start()

    def arm(self, deadline: float) -> None:
        with self._lock:
            self._deadline = deadline

    def disarm(self) -> None:
        with self._lock:
            self._deadline = None

    def close(self) -> None:
        self.disarm()
        self._closed.set()

    def _watch(self) -> None:
        while not self._closed.wait(GUARD_POLL_S):
            with self._lock:
                due = self._deadline is not None and self.clock() > self._deadline
                if due:
                    self._deadline = None
            if due:
                self.fired += 1
                log.warning("A move ran past its time limit, so Scout stopped the wheels.")
                try:
                    self.robot.emergency_stop()
                except Exception as exc:  # noqa: BLE001 - logged; the driver's own watchdog is still there
                    log.warning("Stopping the wheels failed: %s", exc)


def battery_pct(robot: Any) -> float | None:
    frame = robot.get_telemetry()
    value = frame.get("battery_pct") if isinstance(frame, Mapping) else getattr(frame, "battery_pct", None)
    try:
        pct = float(value)
    except (TypeError, ValueError):
        return None
    return pct if math.isfinite(pct) else None


def sensor_problem(readings: Mapping[str, Any] | None) -> str | None:
    """Why the robot must not drive on, from ``get_sensors()``'s readings, or None."""
    if readings is None:
        return "I lost the robot's sensor readings, so I stopped."
    age = readings.get("age_s")
    if not isinstance(age, (int, float)) or age > SENSOR_MAX_AGE_S:
        return "The robot's sensor readings are out of date, so I stopped."
    if readings.get("any_cliff"):
        return "The robot's cliff sensor saw a drop, so it stopped itself."
    if readings.get("any_wheel_drop"):
        return "A wheel dropped (was the robot lifted?), so it stopped itself."
    if readings.get("oi_mode") != OI_MODE_SAFE:
        return "The robot left Safe mode (its own safety stop, or the charger), so I won't drive it again."
    return None


def _wrap(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


@dataclass
class Moving:
    """The move under way."""

    move: Move
    label: str
    start: tuple[float, float, float]
    deadline: float

    def progress(self, pose: tuple[float, float, float]) -> float:
        """How far it has gone: metres, or radians for a turn."""
        if self.move.is_turn:
            return abs(_wrap(pose[2] - self.start[2]))
        return math.hypot(pose[0] - self.start[0], pose[1] - self.start[1])

    def words(self, done: float) -> str:
        if self.move.is_turn:
            return f"turned {math.degrees(done):.0f} degrees"
        return f"drove {done:.2f} m {'forward' if self.move.meters > 0 else 'backward'}"


@dataclass
class Mission:
    text: str
    started: float
    steps: int = 0
    turns_in_row: int = 0
    bumps: int = 0
    just_bumped: bool = False     # the last step ended at a bump: back is allowed this step
    invalid: int = 0
    retry_note: str = ""
    history: list[str] = field(default_factory=list)


class OdometryProblem(RuntimeError):
    """The odometry can't be trusted (out of date, or not a number): the robot stops and the mission ends."""


# --------------------------------------------------------------------------- the app


class Scout(App):
    """Phases in ``loop()``: ``waiting`` (no mission yet), ``looking``, ``thinking``, ``moving``, ``settling``,
    ``ended``. Tests may set ``brain``, ``voice``, ``clock`` and ``inline`` (model calls on the loop's thread)."""

    brain: Any = None
    voice: Voice | None = None
    inline: bool = False

    @staticmethod
    def clock() -> float:
        return time.monotonic()

    # ----------------------------------------------------------------- setup

    def setup(self) -> None:
        install_redaction()
        if self.config.robot.type not in ROBOT_TYPES:
            self._refuse("Scout runs on the iRobot Create 2.")
        check_moves()
        self.phase = "setup"
        self.robot.stop_base()                    # still, before anything else
        self.robot.reset_odometry()               # the leash counts from here, for the whole run
        self.data = data_dir()
        self.settings, warnings = load_settings(self.data / "settings.json")
        for warning in warnings:
            log.warning(warning)
        if self.voice is None:
            self.voice = Voice(enabled=self.settings.speak)
        self.camera = (getattr(self.robot, "devices", None) or {}).get(CAMERA)
        if self.camera is None:
            self._refuse(f"Scout needs its camera, {CAMERA!r}. Add a camera to the robot in My robots.")

        pct = battery_pct(self.robot)
        if pct is None:
            self._refuse("Scout couldn't read the robot's battery. Check the cable and that the robot is on.")
        if pct < MIN_BATTERY_PCT:
            self._refuse(f"The battery reads {pct:.0f}%. Scout needs at least {MIN_BATTERY_PCT:.0f}%: charge it first.")
        log.info("Battery %.0f%%.", pct)

        self.read_sensors = self._sensor_reader()
        if self.read_sensors is not None:
            log.info("Bumpers: readable. Scout stops and backs off 10 cm on a bump, and ends at a cliff or wheel drop.")
        else:
            log.info("Bumpers: this engine doesn't pass them to the app, so Scout relies on the robot's Safe mode, "
                     "low speed and short moves.")
        # In the app's own process (isolate: false) odometry moves only when telemetry is read.
        self.poll_telemetry = not callable(getattr(self.robot, "get_latest_telemetry", None))

        if self.brain is None:
            try:
                key = read_key()
            except KeyProblem as exc:
                self._refuse(str(exc))
            install_redaction(key)
            self.brain = OpenRouter(key, model=self.settings.model, fallback=self.settings.fallback_model,
                                    effort=self.settings.effort)
        log.info("Model %s at effort %s, fallback %s.", self.settings.model, self.settings.effort,
                 self.settings.fallback_model)
        if self._worst_case() > self.settings.max_cost_usd:
            log.warning("max_cost_usd ($%.2f) is less than one step could cost ($%.2f), so no step will run.",
                        self.settings.max_cost_usd, self._worst_case())
        try:
            log.info(self.brain.check())
        except ModelError as exc:
            self._refuse(f"OpenRouter key check failed: {exc}.")

        self.requests = RequestFile(self.data / "request.txt")
        first = self.requests.read() or self.settings.mission
        now = self.clock()
        self.run_started = now
        self.pending: str | None = first or None
        self.mission: Mission | None = None
        self.moving: Moving | None = None
        self.thinking: Pending | None = None
        self.asked_at = 0.0
        self.look_since = now
        self.settle_until = now
        self.last_seq: int | None = None
        self.next_waiting_note = now
        self.spent = 0.0                          # every call's cost, an unanswered one at its most
        self.reserved = 0.0                       # held back for the call under way
        self.calls = 0
        self.ended_by_app = False
        self.guard = MoveGuard(self.robot, self.clock)
        self.phase = "waiting"

    def _refuse(self, why: str) -> None:
        log.error(why)
        raise ScoutCannotStart(why)

    def _sensor_reader(self) -> Callable[[], Mapping[str, Any] | None] | None:
        """``get_sensors`` when the engine passes the robot's sensors to the app, else None."""
        read = getattr(self.robot, "get_sensors", None)
        if not callable(read):
            return None
        try:
            first = read()
        except StoppedByUser:
            raise
        except Exception as exc:  # noqa: BLE001 - an engine without it: Scout runs without bumpers
            log.info("The robot's sensors can't be read here (%s).", type(exc).__name__)
            return None
        if not isinstance(first, Mapping) or "any_bump" not in first:
            return None

        def reader() -> Mapping[str, Any] | None:
            try:
                readings = read()
            except StoppedByUser:
                raise
            except Exception:  # noqa: BLE001 - no reading: sensor_problem says stop
                return None
            return readings if isinstance(readings, Mapping) else None

        return reader

    # ----------------------------------------------------------------- the loop

    def loop(self) -> None:
        now = self.clock()
        if now - self.run_started > RUN_TIME_S:
            self._end(f"Scout has run for {RUN_TIME_S / 60:.0f} minutes, its limit for one run.")
            return
        new = self.requests.changed(now)
        if new:
            self.pending = new
            if self.mission is not None:
                log.info('New mission received: "%s". It starts after this step.', new)
        try:
            getattr(self, f"_{self.phase}")(now)
        except OdometryProblem as exc:
            self._end(str(exc))

    def _waiting(self, now: float) -> None:
        if self.pending:
            self._start_mission(self.pending, now)
        elif now >= self.next_waiting_note:
            log.info("Waiting for a mission. In a terminal: ask find the red backpack")
            self.next_waiting_note = now + WAITING_NOTE_S

    def _start_mission(self, text: str, now: float) -> None:
        self.pending = None
        self.mission = Mission(text=text, started=now)
        log.info('Mission: "%s". Up to %d steps or %d minutes.', text, MAX_STEPS, round(MISSION_TIME_S / 60))
        self.voice.say(f"Looking for: {text}")
        self._quietly(self.robot.display, "LOOK")
        self._look(now)

    def _look(self, now: float) -> None:
        self.phase = "looking"
        self.look_since = now

    def _looking(self, now: float) -> None:
        if self.pending:
            self._start_mission(self.pending, now)
            return
        mission = self.mission
        if mission.steps >= MAX_STEPS:
            self._end(f"I used all {MAX_STEPS} steps without finding it.")
            return
        if now - mission.started > MISSION_TIME_S:
            self._end(f"{MISSION_TIME_S / 60:.0f} minutes are up and I didn't find it.")
            return
        reserve = self._worst_case()
        if self.spent + reserve > self.settings.max_cost_usd:
            self._end(f"Another step could take this run past its model budget of ${self.settings.max_cost_usd:.2f}.")
            return
        if self.read_sensors is not None:
            problem = sensor_problem(self.read_sensors())
            if problem:
                self._end(problem)
                return
        frame, seq = newest_frame(self.camera, self.last_seq)
        if frame is None:
            if now - self.look_since > NO_PICTURE_S:
                self._end("The camera sent no picture, so I'm not moving.")
            return
        self.last_seq = seq
        try:
            jpeg = encode_jpeg(frame)
        except Exception as exc:  # noqa: BLE001 - said, and nothing moves
            self._end(f"I couldn't use the camera picture ({clean_text(str(exc), 80)}), so I'm not moving.")
            return
        prompt = self._prompt(now)
        log.info("step %d | Looking...", mission.steps + 1)
        self.spent += reserve                     # held until the answer says what it cost; kept if none comes
        self.reserved = reserve
        self.asked_at = now
        self.thinking = Pending(lambda: self.brain.decide(SYSTEM_PROMPT, prompt, jpeg), inline=self.inline)
        self.phase = "thinking"

    def _prompt(self, now: float) -> str:
        mission = self.mission
        left = max(0, round(MISSION_TIME_S - (now - mission.started)))
        lines = [
            f"Mission: {mission.text}",
            f"Step {mission.steps + 1} of at most {MAX_STEPS}; about {left} s left.",
            f"Turns in a row so far: {mission.turns_in_row}.",
        ]
        if mission.history:
            lines.append("The last steps, oldest first:")
            lines += [f"- {line}" for line in mission.history[-HISTORY_STEPS:]]
        if mission.just_bumped:
            lines.append("You just bumped into something, so back (0.1 m) is allowed this step.")
        if mission.retry_note:
            lines.append(f"Your last answer could not be used: {mission.retry_note}. Answer with one JSON object only.")
            mission.retry_note = ""
        lines.append("The picture is what the robot's front camera sees now. Choose the next action.")
        return "\n".join(lines)

    def _thinking(self, now: float) -> None:
        pending = self.thinking
        if not pending.done.is_set():
            if now - self.asked_at > THINK_LIMIT_S:
                self.thinking = None
                self._end("The model took too long to answer, so I'm not moving.")
            return
        self.thinking = None
        self.calls += 1
        if pending.error is not None:
            cost = pending.error.cost_usd if isinstance(pending.error, ModelError) else self.reserved
            self._settle_cost(cost)
            self._model_failed(pending.error, now)
            return
        reply: Reply = pending.result
        self._settle_cost(reply.cost_usd)
        try:
            decision = parse_answer(reply.content)
        except InvalidAnswer as exc:
            self._log_step(reply, now, None)
            self._model_failed(exc, now)
            return
        self._log_step(reply, now, decision)
        self._act(decision, now)

    def _worst_case(self) -> float:
        """The most the next decision can cost."""
        own = getattr(self.brain, "worst_case", None)
        if callable(own):
            return float(own())
        return worst_case_decision(self.settings.model, self.settings.fallback_model)

    def _settle_cost(self, cost: float) -> None:
        """Replace the held-back cost of the call that just ended with what it cost."""
        self.spent += max(0.0, float(cost)) - self.reserved
        self.reserved = 0.0

    def _log_step(self, reply: Reply, now: float, decision: Decision | None) -> None:
        mission = self.mission
        parts = [
            f"step {mission.steps + 1}",
            f"model {reply.model}{' (fallback)' if reply.fell_back else ''}",
            f"{now - self.asked_at:.1f} s",
            f"{reply.tokens_in:,} in / {reply.tokens_out:,} out tokens",
            f"~${reply.cost_usd:.3f}",
        ]
        if decision is None:
            parts.append("answer not usable")
        else:
            parts += [f"sees: {decision.seen}", f"action: {decision.action}", f'says: "{decision.say}"']
        log.info(" | ".join(parts))

    def _model_failed(self, exc: BaseException, now: float) -> None:
        mission = self.mission
        if isinstance(exc, InvalidAnswer):
            mission.invalid += 1
            if mission.invalid == 1:
                log.warning("The model's answer couldn't be used (%s), so I'm asking once more. Nothing moved.", exc)
                mission.retry_note = str(exc)
                self._look(now)
                return
            self._end("I couldn't decide, so I'm not moving.", detail=str(exc))
        elif isinstance(exc, Refusal):
            self._end("The model declined to pick a move, so I'm not moving.", detail=str(exc))
        elif isinstance(exc, ModelError):
            self._end("I couldn't get an answer from the model, so I'm not moving.", detail=str(exc))
        else:
            self._end("Something went wrong asking the model, so I'm not moving.", detail=type(exc).__name__)

    def _act(self, decision: Decision, now: float) -> None:
        mission = self.mission
        mission.invalid = 0
        mission.steps += 1
        bumped_last, mission.just_bumped = mission.just_bumped, False
        if decision.action == FOUND:
            self._end("Found it.", found=True, spoken=decision.say)
            return
        if decision.action == GIVE_UP:
            self._end("The model gave up.", spoken=decision.say)
            return
        if decision.say:
            self.voice.say(decision.say)
        move = MOVES[decision.action]
        if move.meters < 0 and not bumped_last:
            self._note(f"{decision.action}: not done, backing up is only for right after a bump "
                       "(the camera can't see behind)")
            log.info("Not done: %s is only for right after a bump.", decision.action)
            self._look(now)
            return
        if move.is_turn and mission.turns_in_row >= MAX_TURNS_IN_A_ROW:
            self._end(f"That would be turn {mission.turns_in_row + 1} in a row with no forward move, "
                      "so I'm ending the mission.")
            return
        pose = self._pose()
        if not move.is_turn:
            end_x = pose[0] + move.meters * math.cos(pose[2])
            end_y = pose[1] + move.meters * math.sin(pose[2])
            if math.hypot(end_x, end_y) > LEASH_M:
                self._note(f"{decision.action}: not done, it would end more than {LEASH_M:.1f} m from where "
                           "the run started")
                log.info("Not done: %s would end more than %.1f m from where the run started.",
                         decision.action, LEASH_M)
                self._look(now)
                return
            if move.meters > 0 and self.read_sensors is not None:
                readings = self.read_sensors()
                if readings is not None and readings.get("any_bump"):
                    mission.just_bumped = True
                    self._note(f"{decision.action}: not done, the bumper is pressed against something")
                    self._look(now)
                    return
        self._quietly(self.robot.beep)
        self._start_move(move, decision.action, pose, now)

    def _start_move(self, move: Move, label: str, pose: tuple[float, float, float], now: float) -> None:
        self.moving = Moving(move=move, label=label, start=pose, deadline=now + move.timeout_s)
        self.guard.arm(now + move.guard_s)
        self._drive(*move.command())
        self.phase = "moving"

    def _moving(self, now: float) -> None:
        moving = self.moving
        pose = self._pose()
        done = moving.progress(pose)
        if self.read_sensors is not None:
            readings = self.read_sensors()
            problem = sensor_problem(readings)
            if problem:
                self._halt()
                self._end(problem)
                return
            if readings.get("any_bump") and moving.move.meters >= 0:
                self._bumped(moving, done, pose, now)
                return
        if done >= moving.move.goal:
            self._halt()
            self._moved(moving, done, now)
        elif now >= moving.deadline:
            self._halt()
            if done < SHORT_FRACTION * moving.move.goal:
                self._end(f"I meant to {moving.move.words} but only {moving.words(done)}: something may be in the "
                          "way, or the robot's own safety stop fired. Ending the mission.")
                return
            self._moved(moving, done, now)

    def _bumped(self, moving: Moving, done: float, pose: tuple[float, float, float], now: float) -> None:
        self._halt()
        mission = self.mission
        mission.bumps += 1
        mission.just_bumped = True
        log.warning("Bump: stopped after it %s; backing off 10 cm.", moving.words(done))
        self._note(f"{moving.label}: stopped, the bumper hit something after it {moving.words(done)}; backed off 10 cm")
        if moving.label in FORWARD:
            mission.turns_in_row = 0
        elif moving.move.is_turn:
            mission.turns_in_row += 1
        if mission.bumps >= MAX_BUMPS:
            self._end(f"I bumped into something {MAX_BUMPS} times, so I'm ending the mission.")
            return
        self._start_move(BACK_OFF, BACK_OFF.name, self._pose(), now)

    def _moved(self, moving: Moving, done: float, now: float) -> None:
        mission = self.mission
        if moving.label != BACK_OFF.name:
            self._note(f"{moving.label}: {moving.words(done)}")
            if moving.label in FORWARD:
                mission.turns_in_row = 0
            elif moving.move.is_turn:
                mission.turns_in_row += 1
        self.phase = "settling"
        self.settle_until = now + SETTLE_S

    def _settling(self, now: float) -> None:
        if now >= self.settle_until:
            self._look(now)

    def _ended(self, now: float) -> None:
        pass

    def _note(self, line: str) -> None:
        self.mission.history.append(line)

    # ----------------------------------------------------------------- the robot

    def _drive(self, vx: float, vyaw: float) -> None:
        """The only way Scout moves the robot: refused past the caps."""
        if not (math.isfinite(vx) and math.isfinite(vyaw)) or abs(vx) > MAX_LINEAR_SPEED_M_S \
                or abs(vyaw) > MAX_TURN_SPEED_RAD_S or (vx and vyaw):
            raise RuntimeError(f"Scout refused a drive outside its caps: vx={vx}, vyaw={vyaw}")
        self.robot.move_base(vx, 0.0, vyaw)

    def _halt(self) -> None:
        guard = getattr(self, "guard", None)
        if guard is not None:
            guard.disarm()
        self.moving = None
        self.robot.stop_base()

    def _pose(self) -> tuple[float, float, float]:
        """The odometry; ``OdometryProblem`` when it is out of date or not a number."""
        if self.poll_telemetry:
            self.robot.get_telemetry()
        else:
            frame = self.robot.get_latest_telemetry()
            ts = frame.get("ts") if isinstance(frame, Mapping) else None
            fresh = isinstance(ts, (int, float)) and math.isfinite(ts) and time.time() - ts <= ODOMETRY_MAX_AGE_S
            if not fresh:
                raise OdometryProblem("The robot's odometry is out of date, so I stopped.")
        try:
            x, y, theta = self.robot.get_odometry()
            pose = float(x), float(y), float(theta)
        except (TypeError, ValueError):
            raise OdometryProblem("The robot's odometry can't be read, so I stopped.") from None
        if not all(math.isfinite(v) for v in pose):
            raise OdometryProblem("The robot's odometry isn't a number, so I stopped.")
        return pose

    def _quietly(self, call: Callable[..., Any], *args: Any) -> None:
        """A sound or the display: nice to have, never a reason to stop."""
        try:
            call(*args)
        except StoppedByUser:
            raise
        except Exception as exc:  # noqa: BLE001
            log.debug("%s failed: %s", getattr(call, "__name__", "call"), exc)

    def _end(self, why: str, *, found: bool = False, spoken: str = "", detail: str = "") -> None:
        """Stop the robot, say why, and end the run."""
        self._halt()
        self.thinking = None
        if found:
            self._quietly(self.robot.play_notes, FOUND_TUNE)
            self._quietly(self.robot.display, "DONE")
        else:
            self._quietly(self.robot.display, "STOP")
        log.info("Mission ended: %s%s", why, f" ({detail})" if detail else "")
        if self.calls or self.reserved:
            log.info("Model calls this run: %d, about $%.3f%s.", self.calls + bool(self.reserved), self.spent,
                     " (the unanswered one counted at its most)" if self.reserved else "")
        self.voice.say(spoken or why)
        self.ended_by_app = True
        self.phase = "ended"
        self.finish()

    def on_shutdown(self) -> None:
        guard = getattr(self, "guard", None)
        if guard is not None:
            guard.close()
        self.thinking = None                      # a late answer moves nothing
        if self.voice is not None:
            if getattr(self, "ended_by_app", False):
                self.voice.wait(4.0)              # let the last sentence finish
            else:
                self.voice.stop()
        if getattr(self, "phase", "setup") != "setup":
            self.moving = None
            self.robot.stop_base()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    sys.exit(Scout.from_config("robot.yaml").run())
