"""Test doubles and the sandbox for Talk to Drive.

``main.py`` is loaded by path. Every test runs with HOME, MONOROBOT_HOME and the app's data folder in its own
temp folder, no token or key from the real environment, and the sim-only interlock on (no serial port, no USB
watcher, no real camera). Pictures are drawn; the model is the SDK's stand-in OpenRouter on 127.0.0.1
(``monorobot.sdk.testing.openrouter.StandIn``), reached with a made-up key.

- ``FakeCreate2`` is shaped like the Create 2's isolated proxy and is a tiny 2D simulator (from Scout's tests):
  ``move_base`` sets the wheels, the pose advances with a clock, a wall or a box stops it, and a cliff stops it
  and drops it to Passive as Safe mode does. ``FakeCreate2WithSensors`` adds ``get_sensors()``.
- ``FakePepper`` is shaped like Pepper's proxy: ``move_base`` (clamped at 0.35 m/s, as the adapter does),
  ``stop_base``, ``capture_image``, ``get_battery``, and no odometry at all, as this engine has none for Pepper.
- ``FakeCreate2Firmware`` answers the real Create 2 adapter's Open Interface bytes on a pseudo-terminal of the
  test's own, for the tests that drive the real driver.

Run with the engine's Python, from the app folder: ``"$MR/.venv/bin/python" -m pytest tests -q``.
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
import tarfile
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

APP_DIR = Path(__file__).resolve().parents[1]
APP_CLASS = "TalkToDrive"
CREATE2 = "irobot_create2"
PEPPER = "softbank_pepper"
FAKE_KEY = "sk-or-v1-" + "7a1d" * 16                             # made up: the stand-in checks it
OPUS = "anthropic/claude-opus-5.5"
HAIKU = "anthropic/claude-haiku-5.5"

TOKEN_VARS = ("MONOROBOT_GITHUB_TOKEN", "MONOROBOT_SIGNING_KEY", "GH_TOKEN", "GITHUB_TOKEN", "HF_TOKEN",
              "OPENROUTER_API_KEY", "MONOROBOT_API_KEYS", "MONOROBOT_RUN_INPUT", "MONOROBOT_MODELS_URL",
              "MONOROBOT_TEST_SEAMS")
SIM_ONLY_SWITCHES = {"MONOROBOT_SIM_ONLY": "1", "MONOROBOT_USB_WATCH": "0", "MONOROBOT_FAKE_CAMERAS": "0"}


def load_main() -> ModuleType:
    name = f"{APP_DIR.name.replace('-', '_')}_main"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, APP_DIR / "main.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def main() -> ModuleType:
    pytest.importorskip("monorobot.sdk.models")
    return load_main()


@pytest.fixture(autouse=True)
def _sandbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """HOME, MONOROBOT_HOME and MONOROBOT_APP_DATA inside the test's temp folder, checked before the test runs."""
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    data = tmp_path / "app-data"
    data.mkdir(exist_ok=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("MONOROBOT_HOME", str(tmp_path / "monorobot-home"))
    monkeypatch.setenv("MONOROBOT_APP_DATA", str(data))
    for name in ("HOME", "MONOROBOT_HOME", "MONOROBOT_APP_DATA"):
        assert Path(os.environ[name]).resolve().is_relative_to(tmp_path.resolve()), f"{name} is outside the temp folder"
    assert Path.home().resolve().is_relative_to(tmp_path.resolve())
    for name in TOKEN_VARS:
        monkeypatch.delenv(name, raising=False)
    for name, value in SIM_ONLY_SWITCHES.items():
        monkeypatch.setenv(name, value)
    return data


@pytest.fixture
def data_dir(_sandbox: Path) -> Path:
    return _sandbox


@pytest.fixture
def fake_key(monkeypatch: pytest.MonkeyPatch) -> str:
    """A made-up key handed over the way serve does: the slot in MONOROBOT_API_KEYS, the value in its variable."""
    monkeypatch.setenv("MONOROBOT_API_KEYS", json.dumps({"model": {"provider": "openrouter",
                                                                   "env": "OPENROUTER_API_KEY"}}))
    monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY)
    return FAKE_KEY


@pytest.fixture
def standin() -> Iterator[Any]:
    """The SDK's stand-in OpenRouter. ``answers`` holds the model's replies; anything else answers as its defaults."""
    from monorobot.sdk.testing.openrouter import StandIn

    with StandIn(key=FAKE_KEY) as server:
        # The model's answers, in order, for chat calls only (the key check at start doesn't take one).
        server.answers = deque()
        server.policy = lambda call: (server.answers.popleft()
                                      if call.path == "/api/v1/chat/completions" and server.answers else None)
        yield server


def answer(action: str, *, seen: str = "A room with a chair and a door.", distance_m: float = 0.0,
           angle_deg: float = 0.0, place: str = "", **kw: Any) -> Any:
    """One scripted stand-in reply: the model choosing ``action``."""
    from monorobot.sdk.testing.openrouter import Reply

    return Reply.json({"seen": seen, "action": action, "distance_m": distance_m, "angle_deg": angle_deg,
                       "place": place}, **kw)


def chats(standin: Any) -> list[Any]:
    return standin.calls_to("/api/v1/chat/completions")


def user_text(call: Any) -> str:
    content = call.body["messages"][-1]["content"]
    return next(p["text"] for p in content if p.get("type") == "text")


def images_sent(call: Any) -> list[str]:
    content = call.body["messages"][-1]["content"]
    return [p["image_url"]["url"] for p in content if p.get("type") == "image_url"]


# --------------------------------------------------------------------------- time and pictures


class FakeClock:
    """A monotonic clock a test moves by hand."""

    def __init__(self, start: float = 1000.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


def scene(n: int, *, width: int = 160, height: int = 90) -> np.ndarray:
    """A drawn picture: a gray room with a red box whose place changes with ``n``."""
    image = np.full((height, width, 3), 90, dtype=np.uint8)
    left = 10 + (n * 13) % (width - 40)
    image[50:80, left:left + 30] = (200, 30, 30)
    return image


class FakeCamera:
    """A camera in its own process: ``latest_frame()`` gives ``(frame, seq)``, a new numbered frame per read."""

    def __init__(self, picture: Callable[[int], np.ndarray | None] = scene) -> None:
        self.picture = picture
        self.reads = 0

    def latest_frame(self) -> tuple[np.ndarray | None, int]:
        self.reads += 1
        frame = self.picture(self.reads)
        return (None, 0) if frame is None else (frame, self.reads)


def stopped_class() -> type[Exception]:
    try:
        from monorobot.hal.rpc_protocol import StoppedByUser

        return StoppedByUser
    except ImportError:
        return RuntimeError


# --------------------------------------------------------------------------- the fake robots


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


class _Base2D:
    """A round robot on a floor: ``move_base`` sets the wheels, the pose advances with the clock."""

    RADIUS = 0.17

    def __init__(self, clock: Callable[[], float], *, room: float = 2.5, boxes: tuple[Box, ...] = ()) -> None:
        self.clock = clock
        self.room = room
        self.boxes = boxes
        self.x = self.y = self.theta = 0.0
        self.vx = self.vyaw = 0.0
        self.latched = False
        self.calls: list[tuple[float, str, tuple[Any, ...]]] = []
        self.wheels_log: list[tuple[float, float, float]] = []
        self.max_from_start = 0.0
        self._t = clock()
        self._stopped = stopped_class()

    def _blocked(self, x: float, y: float) -> bool:
        edge = self.room - self.RADIUS
        return abs(x) > edge or abs(y) > edge or any(b.hits(x, y, self.RADIUS) for b in self.boxes)

    def touching_ahead(self) -> bool:
        return self._blocked(self.x + 0.01 * math.cos(self.theta), self.y + 0.01 * math.sin(self.theta))

    def _step(self, h: float) -> bool:
        nx = self.x + self.vx * h * math.cos(self.theta)
        ny = self.y + self.vx * h * math.sin(self.theta)
        moved = not self._blocked(nx, ny)
        if moved:
            self.x, self.y = nx, ny
        self.theta += self.vyaw * h
        self.max_from_start = max(self.max_from_start, math.hypot(self.x, self.y))
        return moved

    def advance(self) -> None:
        now = self.clock()
        dt, self._t = now - self._t, now
        steps = max(1, math.ceil(dt / 0.005))
        for _ in range(steps):
            if not self._step(dt / steps):
                pass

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

    def drives(self) -> list[tuple[float, float]]:
        """Every non-zero wheel command, in order."""
        return [(vx, vyaw) for _, vx, vyaw in self.wheels_log if (vx, vyaw) != (0.0, 0.0)]

    def stop_and_latch(self, timeout_s: float | None = None) -> None:
        self._call("stop_and_latch", motion=False)
        self.latched = True
        self._set_wheels(0.0, 0.0)


class FakeCreate2(_Base2D):
    """A Create 2 double shaped like its isolated proxy (Scout's tests' simulator).

    The odometry counts the wheels; with ``slip`` it counts even when a wall stops the robot. Entering a cliff
    stops the wheels and drops the robot to Passive, as Safe mode does; the next ``move_base`` re-arms Safe.
    """

    def __init__(self, clock: Callable[[], float], *, cliffs: tuple[Box, ...] = (), battery: float = 80.0,
                 slip: bool = False, camera: FakeCamera | None = None, **kw: Any) -> None:
        super().__init__(clock, **kw)
        self.cliffs = cliffs
        self.battery = battery
        self.slip = slip
        self.telemetry_age = 0.0
        self.devices: dict[str, Any] = {"front_cam": camera or FakeCamera()}
        self.ox = self.oy = self.otheta = 0.0
        self.origin = (0.0, 0.0, 0.0)
        self.mode = 2
        self.cliff = False
        self.wheel_drop = False

    def _step(self, h: float) -> bool:
        if self.mode != 2:
            return False
        moved = super()._step(h)
        if moved or self.slip:
            self.ox += self.vx * h * math.cos(self.otheta)
            self.oy += self.vx * h * math.sin(self.otheta)
        self.otheta += self.vyaw * h
        if any(c.hits(self.x, self.y, 0.05) for c in self.cliffs):
            self.cliff = True
            self.mode = 1
            self._set_wheels(0.0, 0.0)
        return moved

    def move_base(self, vx: float, vy: float, vyaw: float) -> None:
        self._call("move_base", vx, vy, vyaw)
        if self.mode == 1:
            self.mode = 2
            self.cliff = any(c.hits(self.x, self.y, 0.05) for c in self.cliffs)
        self._set_wheels(float(vx), float(vyaw))

    def stop_base(self) -> None:
        self._call("stop_base")
        self._set_wheels(0.0, 0.0)

    def emergency_stop(self) -> None:
        self._call("emergency_stop", motion=False)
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
                "pose": [self.ox, self.oy, 0.0, 0.0, 0.0, 0.0, 1.0], "battery_pct": self.battery}

    def beep(self) -> None:
        self._call("beep")

    def display(self, text: str) -> None:
        self._call("display", text)


class FakeCreate2WithSensors(FakeCreate2):
    """``FakeCreate2`` with ``get_sensors()``, as the engine's adapter has."""

    def get_sensors(self) -> dict[str, Any]:
        self._call("get_sensors", motion=False)
        bump = self.touching_ahead()
        return {"any_bump": bump, "any_cliff": self.cliff, "any_wheel_drop": self.wheel_drop,
                "oi_mode": self.mode, "age_s": 0.01}


class FakePepper(_Base2D):
    """A Pepper double shaped like its isolated proxy: no odometry, a head camera, a battery fraction."""

    MAX_LINEAR = 0.35        # the adapter's own clamp
    MAX_YAW = 1.0

    def __init__(self, clock: Callable[[], float], *, battery: float = 0.8,
                 picture: Callable[[int], np.ndarray | None] = scene, **kw: Any) -> None:
        super().__init__(clock, **kw)
        self.battery = battery
        self.picture = picture
        self.shots = 0
        self.limp = False
        self.devices: dict[str, Any] = {}

    def move_base(self, vx: float, vy: float, vyaw: float) -> None:
        self._call("move_base", vx, vy, vyaw)
        vx = max(-self.MAX_LINEAR, min(self.MAX_LINEAR, float(vx)))
        vyaw = max(-self.MAX_YAW, min(self.MAX_YAW, float(vyaw)))
        self._set_wheels(vx, vyaw)

    def stop_base(self) -> None:
        self._call("stop_base")
        self._set_wheels(0.0, 0.0)

    def emergency_stop(self) -> None:
        self._call("emergency_stop", motion=False)
        self.limp = True
        self._set_wheels(0.0, 0.0)

    def capture_image(self, camera: int = 0, resolution: int = 1) -> np.ndarray | None:
        self._call("capture_image", motion=False)
        self.shots += 1
        return self.picture(self.shots)

    def get_battery(self) -> float:
        self._call("get_battery", motion=False)
        return self.battery


class FakeInbox:
    """What the person types, handed to the app's ``poll()``."""

    def __init__(self) -> None:
        self.waiting: list[Any] = []
        self.seq = 0

    def say(self, text: str) -> None:
        from monorobot.sdk.inbox import Message

        self.seq += 1
        self.waiting.append(Message(seq=self.seq, text=text, kind="text", at=time.time()))

    def poll(self) -> list[Any]:
        out, self.waiting = self.waiting, []
        return out


# --------------------------------------------------------------------------- the app on a fake robot


def write_settings(data_dir: Path, **values: Any) -> None:
    (data_dir / "settings.json").write_text(json.dumps(values))


class Rig:
    """The app on a fake robot, a fake clock and a fake inbox, stepped tick by tick as the SDK runs it.

    ``models_url`` points the real SDK model client at a stand-in. While a model call is under way the rig
    waits in real time for it (the app's clock and the robot's do not move), as a slow model would look.
    """

    def __init__(self, main: ModuleType, data_dir: Path, *, robot: str = CREATE2, models_url: str | None = None,
                 settings: dict[str, Any] | None = None, sensors: bool = True, **robot_kw: Any) -> None:
        from monorobot.sdk.app_config import AppConfig

        if robot == PEPPER:
            settings = {"pepper_collision_protection_checked": True, **(settings or {})}
        if settings:
            write_settings(data_dir, **settings)
        self.clock = FakeClock()
        if robot == PEPPER:
            self.robot: Any = FakePepper(self.clock, **robot_kw)
        else:
            cls = FakeCreate2WithSensors if sensors else FakeCreate2
            self.robot = cls(self.clock, **robot_kw)
        self.inbox = FakeInbox()
        config = AppConfig.load(APP_DIR / "robot.yaml")
        config.robot.type = robot
        self.app = getattr(main, APP_CLASS)(config)
        self.app.robot = self.robot
        self.app.models_url = models_url
        self.app.clock = self.clock
        self.app.make_inbox = lambda: self.inbox
        self.data_dir = data_dir
        self.finished = False
        original = self.app.finish

        def finish() -> None:
            self.finished = True
            original()

        self.app.finish = finish
        self.set_up = False

    def setup(self) -> None:
        self.app.setup()
        self.set_up = True

    def tick(self, each: Callable[[Rig], None] | None = None) -> None:
        if not self.set_up:
            self.setup()
        pending = getattr(self.app, "pending", None)
        deadline = time.monotonic() + 15.0
        while pending is not None and not pending.done() and time.monotonic() < deadline:
            time.sleep(0.002)
        self.app.loop()
        self.app.tick += 1
        if each is not None:
            each(self)
        self.clock.advance(1.0 / self.app.rate_hz)

    def run(self, until: Callable[[Rig], bool], *, limit: int = 20000,
            each: Callable[[Rig], None] | None = None) -> int:
        for n in range(limit):
            if self.set_up and until(self):
                return n
            self.tick(each)
        raise AssertionError(f"not done after {limit} ticks; phase {getattr(self.app, 'phase', None)}, "
                             f"outcomes {getattr(self.app, 'outcomes', None)}")

    def mission(self, text: str, *, each: Callable[[Rig], None] | None = None, limit: int = 20000) -> str:
        """Types ``text`` once the app waits, runs until that mission ends; its outcome."""
        self.run(lambda r: r.app.phase in ("waiting", "ended", "halted"), each=each)
        before = len(self.app.outcomes)
        self.inbox.say(text)
        self.run(lambda r: len(r.app.outcomes) > before or r.app.phase in ("ended", "halted"), each=each,
                 limit=limit)
        return self.app.outcomes[-1] if len(self.app.outcomes) > before else self.app.phase

    def missions_saved(self) -> list[dict[str, Any]]:
        runs = self.data_dir / "runs"
        return [json.loads((d / "mission.json").read_text()) for d in sorted(runs.glob("*"))] if runs.exists() else []


def still_while_thinking(rig: Rig) -> None:
    """Fails the test if the wheels turn while the app looks or waits for the model."""
    if rig.app.phase in ("thinking", "looking", "waiting", "settling"):
        assert not rig.robot.moving(), f"the wheels turn during {rig.app.phase}"


def within_caps(rig: Rig, main: ModuleType) -> None:
    for vx, vyaw in rig.robot.drives():
        assert abs(vx) <= main.MAX_LINEAR_SPEED_M_S + 1e-9 and abs(vyaw) <= main.MAX_TURN_SPEED_RAD_S + 1e-9
        assert not (vx and vyaw), "a drive and a turn at once"


# --------------------------------------------------------------------------- the real adapter on a pseudo-terminal


class FakeCreate2Firmware:
    """The robot's side of a pseudo-terminal: answers the Create 2 adapter's Open Interface bytes (from Scout's
    tests). Keeps the OI mode, both wheels' commanded speeds and their encoder counts, integrated over time.
    ``drives`` lists each DriveDirect as ``(time, right, left)``."""

    def __init__(self, master: int) -> None:
        from monorobot.hal.adapters.irobot_create2 import adapter as oi

        self.oi = oi
        self.master = master
        self.mode = oi.OI_MODE_OFF
        self.right = self.left = 0
        self.bump = False
        self.display = ""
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

    def wheels(self) -> tuple[int, int]:
        with self._lock:
            return self.right, self.left

    def _serve(self) -> None:
        oi = self.oi
        sizes = {oi.OP_START: 0, oi.OP_SAFE: 0, oi.OP_FULL: 0, oi.OP_STOP: 0, oi.OP_DRIVE: 4, oi.OP_DRIVE_DIRECT: 4,
                 oi.OP_PLAY: 1, oi.OP_DIGIT_LEDS_ASCII: 4}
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
                elif op == oi.OP_QUERY_LIST:
                    size = 2 + self._buffer[1] if len(self._buffer) > 1 else 10**6
                elif op == oi.OP_SONG:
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
        if pid in (oi.SENSOR_CLIFF_LEFT, oi.SENSOR_CLIFF_FRONT_LEFT, oi.SENSOR_CLIFF_FRONT_RIGHT,
                   oi.SENSOR_CLIFF_RIGHT):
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


# --------------------------------------------------------------------------- build


def built_manifest(tmp_path: Path) -> tuple[dict[str, Any], list[str], Path]:
    """Run ``monorobot build`` on a copy of the app folder, in a sandbox home with no tokens; the package's
    manifest, its member names and its path."""
    copy = tmp_path / "build" / APP_DIR.name
    shutil.copytree(APP_DIR, copy, ignore=shutil.ignore_patterns(".git", "dist", "__pycache__", ".pytest_cache",
                                                                  ".ruff_cache", ".venv", "data"))
    home = tmp_path / "build-home"
    (home / "gh").mkdir(parents=True)
    env = {k: v for k, v in os.environ.items() if k not in TOKEN_VARS}
    env.update({"HOME": str(home), "MONOROBOT_HOME": str(home / ".monorobot"), "GH_CONFIG_DIR": str(home / "gh")})
    env.update(SIM_ONLY_SWITCHES)
    for name in ("HOME", "MONOROBOT_HOME"):
        assert Path(env[name]).resolve().is_relative_to(tmp_path.resolve())
    out = tmp_path / "build" / "out"
    proc = subprocess.run([sys.executable, "-m", "monorobot", "build", str(copy), "--out-dir", str(out)],
                          cwd=copy, env=env, capture_output=True, text=True, timeout=120, check=False)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    packages = list(out.glob("*.mrbot"))
    assert len(packages) == 1, packages
    with tarfile.open(packages[0], "r:gz") as tar:
        names = tar.getnames()
        member = tar.extractfile("manifest.json")
        assert member is not None
        manifest = json.loads(member.read())
    return manifest, names, packages[0]
