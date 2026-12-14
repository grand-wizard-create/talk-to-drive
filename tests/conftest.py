"""Test doubles for Scout: a fake Create 2, a fake camera, a fake model, and a stand-in OpenRouter on loopback.

``main.py`` is loaded by path (listed in ``sys.modules`` as ``monorobot start`` does).

- ``FakeCreate2`` is shaped like the robot's isolated proxy and is a tiny 2D simulator: it
  integrates ``move_base`` over a clock into a pose in a square room with boxes and cliffs. It
  stops at a wall (a bump) and, as Safe mode does, stops itself and drops to Passive at a cliff.
  ``FakeCreate2WithSensors`` adds ``get_sensors()``, as the engine with the sensor update has.
- ``FakeBrain`` answers from a script, with no network.
- ``StandIn`` is an HTTP server on 127.0.0.1 that answers ``/api/v1/key`` and
  ``/api/v1/chat/completions`` from a script: good answers, OpenRouter's own fallback, errors,
  refusals, malformed JSON, slow answers. It records every request.
- ``FakeCreate2Firmware`` answers the real adapter's Open Interface bytes on a pseudo-terminal
  of the test's own, for the tests that run the real Create 2 adapter.

No test opens a real serial port, camera or microphone, reads a real key, or calls a real model.
The key in every test is a made-up one. ``/usr/bin/say`` is never run.

Run with the engine's Python: ``"$MR/.venv/bin/python" -m pytest -q``.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import select
import shutil
import struct
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

APP_DIR = Path(__file__).resolve().parents[1]
FAKE_KEY = "sk-or-v1-" + "0123456789abcdef" * 4      # made up: the shape of a key, never a real one
TOKEN_VARS = ("MONOROBOT_GITHUB_TOKEN", "MONOROBOT_SIGNING_KEY", "GH_TOKEN", "GITHUB_TOKEN", "HF_TOKEN")
SIM_ONLY_SWITCHES = {"MONOROBOT_SIM_ONLY": "1", "MONOROBOT_USB_WATCH": "0", "MONOROBOT_FAKE_CAMERAS": "0"}
OPUS = "anthropic/claude-opus-5.5"
HAIKU = "anthropic/claude-haiku-5.5"


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "slow: runs monorobot in a process of its own (tens of seconds)")


def load_main() -> ModuleType:
    name = "scout_main"
    spec = importlib.util.spec_from_file_location(name, APP_DIR / "main.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module          # dataclasses look the module up here, as under monorobot start
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def main() -> ModuleType:
    return load_main()


@pytest.fixture(autouse=True)
def _sandbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, main: ModuleType) -> None:
    """MONOROBOT_HOME in the test's temp folder, no key in the environment, no tokens, the sim-only interlock on.

    HOME is left alone: the app reads MONOROBOT_HOME first, and this checks that the key file
    and the data folder it would use are inside the temp folder before the test starts. The
    voice program is a path that doesn't exist, so nothing is ever spoken.
    """
    monkeypatch.setenv("MONOROBOT_HOME", str(tmp_path / "monorobot-home"))
    for name in ("MONOROBOT_APP_DATA", main.KEY_ENV, main.BASE_URL_ENV, "SSL_CERT_FILE", *TOKEN_VARS):
        monkeypatch.delenv(name, raising=False)
    for name, value in SIM_ONLY_SWITCHES.items():
        monkeypatch.setenv(name, value)
    for path in (main.key_file(), main.data_dir(), main.monorobot_home()):
        assert path.resolve().is_relative_to(tmp_path.resolve()), f"{path} is outside the temp folder"
    monkeypatch.setattr(main, "SAY", str(tmp_path / "no-say-here"))
    monkeypatch.setattr(main, "OPENROUTER_BASE", "http://127.0.0.1:9/api/v1")   # nothing listens there


# --------------------------------------------------------------------------- time and pictures


class FakeClock:
    """A monotonic clock a test moves by hand."""

    def __init__(self, start: float = 1000.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


def scene(n: int) -> np.ndarray:
    """A synthetic picture: a gray room with a red box whose place changes with ``n``."""
    image = np.full((360, 640, 3), 90, dtype=np.uint8)
    left = 40 + (n * 37) % 480
    image[200:300, left:left + 120] = (200, 30, 30)
    return image


class FakeCamera:
    """A camera in its own process: ``latest_frame()`` gives ``(frame, seq)``, a new frame per read."""

    def __init__(self, picture: Callable[[int], np.ndarray | None] = scene) -> None:
        self.picture = picture
        self.reads = 0
        self.connected = False

    def connect(self) -> bool:
        self.connected = True
        return True

    def disconnect(self) -> None:
        self.connected = False

    def is_connected(self) -> bool:
        return self.connected

    def latest_frame(self) -> tuple[np.ndarray | None, int]:
        self.reads += 1
        frame = self.picture(self.reads)
        return (None, 0) if frame is None else (frame, self.reads)


# --------------------------------------------------------------------------- the fake robot


class Stopped(RuntimeError):
    """What a latched driver raises: the real class when the engine has it."""


def stopped_class() -> type[Exception]:
    try:
        from monorobot.hal.rpc_protocol import StoppedByUser

        return StoppedByUser
    except ImportError:
        return Stopped


@dataclass
class Box:
    """An obstacle: ``x0 <= x <= x1``, ``y0 <= y <= y1``, in the room's frame (metres)."""

    x0: float
    y0: float
    x1: float
    y1: float

    def hits(self, x: float, y: float, r: float) -> bool:
        nx, ny = min(max(x, self.x0), self.x1), min(max(y, self.y0), self.y1)
        return math.hypot(x - nx, y - ny) < r


class FakeCreate2:
    """A Create 2 double shaped like its isolated proxy, and a tiny 2D simulator.

    The robot starts at the room's centre facing +x. ``move_base`` sets the wheels' speeds; they
    keep turning until the next command, as on the robot. The pose advances with the clock: a
    drive that would put the robot (radius 0.17 m) into a wall or a box doesn't move it, and with
    ``slip`` the encoders count anyway, as wheels spinning against a wall do. Entering a cliff
    stops the wheels and drops the robot to Passive, as Safe mode does; the next ``move_base``
    re-arms Safe, as the adapter does. ``stop_and_latch()`` is serve's Stop: the wheels stop and
    every later call but reads raises ``StoppedByUser``. Every call is recorded in ``calls`` as
    ``(time, name, args)``.
    """

    RADIUS = 0.17

    def __init__(self, clock: Callable[[], float], *, room: float = 2.5, boxes: tuple[Box, ...] = (),
                 cliffs: tuple[Box, ...] = (), battery: float = 80.0, slip: bool = False,
                 camera: FakeCamera | None = None) -> None:
        self.clock = clock
        self.room = room
        self.boxes = boxes
        self.cliffs = cliffs
        self.battery = battery
        self.slip = slip
        self.odometry_counts = True     # False: the robot moves but its odometry doesn't (a stuck encoder)
        self.telemetry_age = 0.0        # how old each telemetry frame says it is (a driver that stopped publishing)
        self.devices = {"front_cam": camera or FakeCamera()}
        self.x = self.y = self.theta = 0.0          # where the robot is
        self.ox = self.oy = self.otheta = 0.0       # odometry's dead reckoning
        self.origin = (0.0, 0.0, 0.0)
        self.vx = self.vyaw = 0.0
        self.mode = 2
        self.cliff = False
        self.wheel_drop = False
        self.latched = False
        self.closed = False
        self.calls: list[tuple[float, str, tuple[Any, ...]]] = []
        self.wheels_log: list[tuple[float, float, float]] = []   # (time, vx, vyaw) on every change
        self._t = clock()
        self._stopped = stopped_class()

    # ---- the world

    def _blocked(self, x: float, y: float) -> bool:
        edge = self.room - self.RADIUS
        return abs(x) > edge or abs(y) > edge or any(b.hits(x, y, self.RADIUS) for b in self.boxes)

    def touching_ahead(self) -> bool:
        return self._blocked(self.x + 0.01 * math.cos(self.theta), self.y + 0.01 * math.sin(self.theta))

    def advance(self) -> None:
        now = self.clock()
        dt, self._t = now - self._t, now
        steps = max(1, math.ceil(dt / 0.005))
        for _ in range(steps):
            h = dt / steps
            if self.mode != 2:
                break
            nx = self.x + self.vx * h * math.cos(self.theta)
            ny = self.y + self.vx * h * math.sin(self.theta)
            moved = not self._blocked(nx, ny)
            if moved:
                self.x, self.y = nx, ny
            if (moved or self.slip) and self.odometry_counts:
                self.ox += self.vx * h * math.cos(self.otheta)
                self.oy += self.vx * h * math.sin(self.otheta)
            self.theta += self.vyaw * h
            if self.odometry_counts:
                self.otheta += self.vyaw * h
            if any(c.hits(self.x, self.y, 0.05) for c in self.cliffs):
                self.cliff = True
                self.mode = 1                         # Safe mode's own stop: Passive, wheels off
                self._set_wheels(0.0, 0.0)
                break

    def _set_wheels(self, vx: float, vyaw: float) -> None:
        if (vx, vyaw) != (self.vx, self.vyaw):
            self.wheels_log.append((self.clock(), vx, vyaw))
        self.vx, self.vyaw = vx, vyaw

    def _call(self, name: str, *args: Any, motion: bool = True) -> None:
        self.advance()
        self.calls.append((self.clock(), name, args))
        if motion and self.latched:
            raise self._stopped("not run: stopped by the user")

    def names(self) -> list[str]:
        return [name for _, name, _ in self.calls]

    def moving(self) -> bool:
        return (self.vx, self.vyaw) != (0.0, 0.0)

    # ---- the proxy's surface

    def move_base(self, vx: float, vy: float, vyaw: float) -> None:
        self._call("move_base", vx, vy, vyaw)
        if self.mode == 1:
            self.mode = 2                             # the adapter re-enters Safe before driving
            self.cliff = any(c.hits(self.x, self.y, 0.05) for c in self.cliffs)
        self._set_wheels(float(vx), float(vyaw))

    def stop_base(self) -> None:
        self._call("stop_base")
        self._set_wheels(0.0, 0.0)

    def emergency_stop(self) -> None:
        self._call("emergency_stop", motion=False)
        self._set_wheels(0.0, 0.0)

    def stop_and_latch(self, timeout_s: float | None = None) -> None:
        self._call("stop_and_latch", motion=False)
        self.latched = True
        self._set_wheels(0.0, 0.0)

    def get_odometry(self) -> list[float]:
        self._call("get_odometry", motion=False)
        x0, y0, t0 = self.origin
        dx, dy = self.ox - x0, self.oy - y0
        c, s = math.cos(-t0), math.sin(-t0)
        return [dx * c - dy * s, dx * s + dy * c, self.otheta - t0]

    def reset_odometry(self) -> None:
        self._call("reset_odometry")
        self.origin = (self.ox, self.oy, self.otheta)

    def get_telemetry(self) -> dict[str, Any]:
        self._call("get_telemetry", motion=False)
        return self._frame()

    def get_latest_telemetry(self) -> dict[str, Any]:
        self.advance()
        return self._frame()

    def _frame(self) -> dict[str, Any]:
        return {"ts": time.time() - self.telemetry_age, "robot": "irobot_create2", "joints": [],
                "pose": [self.ox, self.oy, 0.0, 0.0, 0.0, 0.0, 1.0], "battery_pct": self.battery,
                "is_moving": self.moving()}

    def beep(self) -> None:
        self._call("beep")

    def play_notes(self, notes: list[tuple[int, int]], song_slot: int = 1) -> None:
        self._call("play_notes", notes)

    def display(self, text: str) -> None:
        self._call("display", text)

    def is_connected(self) -> bool:
        return not self.closed

    def close(self) -> None:
        self.calls.append((self.clock(), "close", ()))
        self._set_wheels(0.0, 0.0)
        self.closed = True


class FakeCreate2WithSensors(FakeCreate2):
    """``FakeCreate2`` on an engine that passes the robot's sensors to the app (``get_sensors()``)."""

    def get_sensors(self) -> dict[str, Any]:
        self._call("get_sensors", motion=False)
        bump = self.touching_ahead()
        return {
            "bump_left": bump, "bump_right": bump,
            "cliff_left": False, "cliff_front_left": self.cliff, "cliff_front_right": False, "cliff_right": False,
            "wheel_drop_left": self.wheel_drop, "wheel_drop_right": False,
            "light_bumper": 0, "oi_mode": self.mode,
            "any_bump": bump, "any_cliff": self.cliff, "any_wheel_drop": self.wheel_drop,
            "age_s": 0.01,
        }


# --------------------------------------------------------------------------- the fake model


def answer_json(action: str, seen: str = "A room with a chair.", say: str = "") -> str:
    return json.dumps({"seen": seen, "action": action, "say": say})


class FakeBrain:
    """Answers from ``script``: each item an action name, a ``Reply``, an exception, or a callable of the prompt."""

    def __init__(self, main: ModuleType, script: list[Any] | None = None, *, cost: float = 0.02,
                 delay_s: float = 0.0) -> None:
        self.main = main
        self.script = list(script or [])
        self.cost = cost
        self.delay_s = delay_s
        self.asked: list[tuple[str, str, bytes]] = []

    def check(self) -> str:
        return "Fake model ready."

    def decide(self, system: str, text: str, jpeg: bytes) -> Any:
        self.asked.append((system, text, jpeg))
        if self.delay_s:
            time.sleep(self.delay_s)
        item = self.script.pop(0) if self.script else "give_up"
        if callable(item) and not isinstance(item, type):
            item = item(text)
        if isinstance(item, BaseException):
            raise item
        if isinstance(item, str):
            item = self.main.Reply(content=answer_json(item), model=OPUS, tokens_in=1400, tokens_out=300,
                                   cost_usd=self.cost)
        return item


# --------------------------------------------------------------------------- making and running the app


def make_app(main: ModuleType, robot: Any, brain: Any, clock: Callable[[], float] | None = None) -> Any:
    """Scout on ``robot`` with ``brain``, configured from its own ``robot.yaml``; model calls on the loop's thread."""
    from monorobot.sdk.app_config import AppConfig

    app = main.Scout(AppConfig.load(APP_DIR / "robot.yaml"))
    app.robot = robot
    app.peers = {}
    app.brain = brain
    app.voice = main.Voice(enabled=False)
    if clock is not None:
        app.clock = clock
    app.inline = True
    return app


def ask(main: ModuleType, text: str) -> Path:
    """What the README's ``ask`` helper does: the mission into ``request.txt``."""
    folder = main.data_dir()
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "request.txt"
    path.write_text(text + "\n")
    return path


def write_settings(main: ModuleType, **values: Any) -> None:
    folder = main.data_dir()
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "settings.json").write_text(json.dumps(values))


def run_ticks(app: Any, clock: FakeClock, n: int, *, each: Callable[[Any], None] | None = None,
              until: Callable[[Any], bool] | None = None) -> Any:
    """``setup()``, then ``loop()`` up to ``n`` times, the clock moved one tick each time, as the SDK runs it.

    ``each(app)`` runs after every tick. Stops after the tick that calls ``finish()``.
    """
    finished: list[int] = []
    original = app.finish

    def finish() -> None:
        finished.append(app.tick)
        original()

    app.finish = finish
    app.finish_calls = finished
    app.setup()
    for _ in range(n):
        if finished:
            break
        app.loop()
        app.tick += 1
        if each is not None:
            each(app)
        clock.advance(1.0 / app.rate_hz)
        if until is not None and until(app):
            break
    return app


def still_while_thinking(app: Any) -> None:
    """Fails the test if the wheels turn while the app waits for the model."""
    if app.phase in ("thinking", "looking", "waiting"):
        assert not app.robot.moving(), f"the wheels turn during {app.phase}"


# --------------------------------------------------------------------------- the stand-in OpenRouter


def completion(content: str | None, *, model: str = OPUS, finish: str = "stop", refusal: str | None = None,
               cost: float | None = 0.0213, tokens: tuple[int, int] = (1412, 803)) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if refusal is not None:
        message["refusal"] = refusal
    usage: dict[str, Any] = {"prompt_tokens": tokens[0], "completion_tokens": tokens[1]}
    if cost is not None:
        usage["cost"] = cost
    return {"id": "gen-test", "model": model, "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": usage}


@dataclass
class Scripted:
    """One answer of the stand-in: an HTTP status and a JSON body (or raw bytes), after ``delay_s``."""

    status: int = 200
    body: Any = None
    delay_s: float = 0.0
    headers: dict[str, str] = field(default_factory=dict)
    when: Callable[[dict[str, Any]], Any] | None = None     # builds the body from the request's


@dataclass
class Seen:
    method: str
    path: str
    headers: dict[str, str]
    body: Any


class StandIn:
    """A stand-in for OpenRouter on 127.0.0.1. ``script`` answers chat completions in order; ``key`` the key check."""

    def __init__(self) -> None:
        self.script: list[Scripted] = []
        self.key = Scripted(200, {"data": {"label": "test", "limit": 20.0, "limit_remaining": 12.34, "usage": 7.66}})
        self.seen: list[Seen] = []
        self.closing = threading.Event()
        stand_in = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                pass

            def do_GET(self) -> None:
                stand_in._answer(self, "GET")

            def do_POST(self) -> None:
                stand_in._answer(self, "POST")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/api/v1"
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()

    def _answer(self, handler: BaseHTTPRequestHandler, method: str) -> None:
        length = int(handler.headers.get("Content-Length") or 0)
        raw = handler.rfile.read(length) if length else b""
        try:
            body = json.loads(raw) if raw else None
        except ValueError:
            body = raw
        self.seen.append(Seen(method, handler.path, dict(handler.headers.items()), body))
        if handler.path == "/api/v1/key" and method == "GET":
            item = self.key
        elif handler.path == "/api/v1/chat/completions" and method == "POST":
            item = self.script.pop(0) if self.script else Scripted(200, completion(answer_json("give_up")))
        else:
            item = Scripted(404, {"error": {"message": "not found", "code": 404}})
        if item.delay_s and self.closing.wait(item.delay_s):
            return
        payload = item.when(body) if item.when is not None else item.body
        data = payload if isinstance(payload, bytes) else b"" if payload is None else json.dumps(payload).encode()
        try:
            handler.send_response(item.status)
            for name, value in item.headers.items():
                handler.send_header(name, value)
            handler.send_header("Content-Type", "application/json")
            handler.send_header("Content-Length", str(len(data)))
            handler.end_headers()
            handler.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass                                  # the client gave up (a timeout test)

    def chats(self) -> list[Seen]:
        return [s for s in self.seen if s.path.endswith("/chat/completions")]

    def answer(self, action: str, **kwargs: Any) -> None:
        self.script.append(Scripted(200, completion(answer_json(action), **kwargs)))

    def close(self) -> None:
        self.closing.set()
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def stand_in() -> Iterator[StandIn]:
    server = StandIn()
    try:
        yield server
    finally:
        server.close()


# --------------------------------------------------------------------------- the real adapter on a pseudo-terminal


class FakeCreate2Firmware:
    """The robot's side of a pseudo-terminal: answers the Create 2 adapter's Open Interface bytes.

    Keeps the OI mode, both wheels' commanded speeds (mm/s) and their encoder counts, integrated
    over time. ``press_bumper()`` sets the bumpers; a cliff stops both wheels and drops to Passive,
    as Safe mode does. ``drives`` lists each DriveDirect as ``(time, right, left)``.
    """

    def __init__(self, master: int) -> None:
        from monorobot.hal.adapters.irobot_create2 import adapter as oi

        self.oi = oi
        self.master = master
        self.mode = oi.OI_MODE_OFF
        self.right = self.left = 0
        self.bump = False
        self.cliff = False
        self.display = ""
        self.songs = 0
        self.ops: list[int] = []
        self.drives: list[tuple[float, int, int]] = []
        self._enc = [0.0, 0.0]
        self._at = time.monotonic()
        self._lock = threading.Lock()
        self._buffer = b""
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True, name="fake-create2")
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)

    def press_bumper(self, on: bool = True) -> None:
        with self._lock:
            self.bump = on

    def set_cliff(self) -> None:
        with self._lock:
            self._advance()
            self.cliff = True
            if self.mode == self.oi.OI_MODE_SAFE:
                self.mode = self.oi.OI_MODE_PASSIVE
                self.right = self.left = 0

    def wheels(self) -> tuple[int, int]:
        with self._lock:
            return self.right, self.left

    def _serve(self) -> None:
        sizes = {self.oi.OP_START: 0, self.oi.OP_SAFE: 0, self.oi.OP_FULL: 0, self.oi.OP_STOP: 0,
                 self.oi.OP_DRIVE: 4, self.oi.OP_DRIVE_DIRECT: 4, self.oi.OP_PLAY: 1, self.oi.OP_DIGIT_LEDS_ASCII: 4}
        while not self._stop.is_set():
            ready, _, _ = select.select([self.master], [], [], 0.02)
            if not ready:
                continue
            try:
                data = os.read(self.master, 4096)
            except OSError:
                return
            self._buffer += data
            while self._buffer:
                op = self._buffer[0]
                if op in sizes:
                    size = 1 + sizes[op]
                elif op == self.oi.OP_QUERY_LIST:
                    size = 2 + self._buffer[1] if len(self._buffer) > 1 else 10**6
                elif op == self.oi.OP_SONG:
                    size = 3 + 2 * self._buffer[2] if len(self._buffer) > 2 else 10**6
                else:
                    self._buffer = self._buffer[1:]
                    continue
                if len(self._buffer) < size:
                    break
                command, self._buffer = self._buffer[:size], self._buffer[size:]
                self._run(command[0], bytes(command[1:]))

    def _run(self, op: int, args: bytes) -> None:
        oi = self.oi
        reply = b""
        with self._lock:
            self._advance()
            self.ops.append(op)
            if op == oi.OP_START:
                self.mode = oi.OI_MODE_PASSIVE
            elif op == oi.OP_SAFE:
                self.mode = oi.OI_MODE_SAFE
            elif op == oi.OP_STOP:
                self.mode = oi.OI_MODE_OFF
                self.right = self.left = 0
            elif op == oi.OP_DRIVE_DIRECT:
                right, left = struct.unpack(">hh", args)
                self.drives.append((time.monotonic(), right, left))
                if self.mode == oi.OI_MODE_SAFE:
                    self.right, self.left = right, left
            elif op == oi.OP_DIGIT_LEDS_ASCII:
                self.display = args.decode("ascii", "replace")
            elif op == oi.OP_PLAY:
                self.songs += 1
            elif op == oi.OP_QUERY_LIST:
                reply = b"".join(self._packet(pid) for pid in args[1:])
        if reply:
            os.write(self.master, reply)

    def _advance(self) -> None:
        now = time.monotonic()
        dt, self._at = now - self._at, now
        self._enc[0] += self.left * dt / self.oi.MM_PER_COUNT
        self._enc[1] += self.right * dt / self.oi.MM_PER_COUNT

    def _packet(self, pid: int) -> bytes:
        oi = self.oi
        if pid == oi.SENSOR_BUMPS_DROPS:
            return bytes([0x03 if self.bump else 0])
        if pid == oi.SENSOR_CLIFF_FRONT_LEFT:
            return bytes([int(self.cliff)])
        if pid in (oi.SENSOR_CLIFF_LEFT, oi.SENSOR_CLIFF_FRONT_RIGHT, oi.SENSOR_CLIFF_RIGHT):
            return b"\x00"
        if pid == oi.SENSOR_VOLTAGE:
            return struct.pack(">H", 14400)
        if pid == oi.SENSOR_CURRENT:
            return struct.pack(">h", -250)
        if pid == oi.SENSOR_BATTERY_CHARGE:
            return struct.pack(">H", 2200)
        if pid == oi.SENSOR_BATTERY_CAPACITY:
            return struct.pack(">H", 2600)
        if pid == oi.SENSOR_OI_MODE:
            return bytes([self.mode])
        if pid == oi.SENSOR_LEFT_ENCODER:
            return struct.pack(">H", int(round(self._enc[0])) % 65536)
        if pid == oi.SENSOR_RIGHT_ENCODER:
            return struct.pack(">H", int(round(self._enc[1])) % 65536)
        return bytes(oi._SENSOR_SIZES.get(pid, 0))


@contextmanager
def fake_create2_tty() -> Iterator[tuple[str, FakeCreate2Firmware]]:
    """A pseudo-terminal of the test's own, with the fake firmware on its master end: ``(slave path, firmware)``."""
    try:
        master, slave = os.openpty()
    except OSError as exc:
        pytest.skip(f"no pseudo-terminal can be made here: {exc}")
    firmware = FakeCreate2Firmware(master)
    path = os.ttyname(slave)
    assert path.startswith("/dev/") and "usbserial" not in path and "ttyUSB" not in path
    try:
        yield path, firmware
    finally:
        firmware.close()
        os.close(slave)
        os.close(master)


def engine_has_sensors() -> bool:
    from monorobot.hal.adapters.irobot_create2.adapter import Create2Adapter

    return callable(getattr(Create2Adapter, "get_sensors", None))


# --------------------------------------------------------------------------- processes the tests start


def sandbox_env(tmp_path: Path, **extra: str) -> dict[str, str]:
    """An engine process's environment: monorobot home under the temp folder, no tokens, no key but the made-up one."""
    env = {k: v for k, v in os.environ.items() if k not in (*TOKEN_VARS, "MONOROBOT_APP_DATA", "OPENROUTER_API_KEY")}
    env["MONOROBOT_HOME"] = str(tmp_path / "proc-monorobot-home")
    env.update(SIM_ONLY_SWITCHES)
    env.update(extra)
    assert Path(env["MONOROBOT_HOME"]).resolve().is_relative_to(tmp_path.resolve())
    return env


def copy_app(tmp_path: Path, where: str) -> Path:
    copy = tmp_path / where / APP_DIR.name
    shutil.copytree(APP_DIR, copy, ignore=shutil.ignore_patterns(".git", "dist", "__pycache__", ".pytest_cache"))
    return copy


class LineReader:
    """Collects a process's output lines on a thread, so a test can wait for one."""

    def __init__(self, proc: subprocess.Popen[str]) -> None:
        self.lines: list[str] = []
        self._new = threading.Condition()
        self._thread = threading.Thread(target=self._read, args=(proc,), daemon=True)
        self._thread.start()

    def _read(self, proc: subprocess.Popen[str]) -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            with self._new:
                self.lines.append(line.rstrip("\n"))
                self._new.notify_all()

    def wait_for(self, text: str, timeout_s: float) -> bool:
        deadline = time.monotonic() + timeout_s
        with self._new:
            while not any(text in line for line in self.lines):
                left = deadline - time.monotonic()
                if left <= 0:
                    return False
                self._new.wait(left)
            return True

    def text(self) -> str:
        self._thread.join(timeout=5.0)
        return "\n".join(self.lines)


@dataclass
class Waiter:
    """Polls ``condition`` until it holds or ``timeout_s`` passes."""

    timeout_s: float = 10.0
    seen: list[str] = field(default_factory=list)

    def until(self, condition: Callable[[], bool], what: str) -> None:
        deadline = time.monotonic() + self.timeout_s
        while not condition():
            assert time.monotonic() < deadline, f"timed out waiting for {what}"
            time.sleep(0.01)
