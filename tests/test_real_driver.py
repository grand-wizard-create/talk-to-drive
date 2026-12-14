"""The app on the engine's real Create 2 driver, in this process, talking Open Interface bytes to a fake robot
on a pseudo-terminal of the test's own. Nothing real is opened; the model is the SDK's stand-in."""

from __future__ import annotations

import math
import time

import pytest
from conftest import APP_CLASS, APP_DIR, FakeCamera, FakeInbox, answer, chats, fake_create2_tty

pytestmark = pytest.mark.slow


def _app(main, adapter, standin):
    from monorobot.sdk.app_config import AppConfig

    app = getattr(main, APP_CLASS)(AppConfig.load(APP_DIR / "robot.yaml"))
    app.robot = adapter
    app.models_url = standin.url
    inbox = FakeInbox()
    app.make_inbox = lambda: inbox
    return app, inbox


def _run(app, inbox, text, timeout_s=40.0):
    finished: list[int] = []
    app.finish = lambda: finished.append(1)
    app.setup()
    inbox.say(text)
    deadline = time.monotonic() + timeout_s
    while not app.outcomes:
        assert time.monotonic() < deadline, f"the mission took too long ({app.phase})"
        app.loop()
        app.tick += 1
        time.sleep(1.0 / app.rate_hz)
    app.on_shutdown()


def test_on_the_real_driver_the_wheels_get_the_capped_speeds_and_places_work(main, fake_key, standin):
    from monorobot.hal.adapters.irobot_create2.adapter import Create2Adapter

    standin.answers.extend([answer("save_place", place="start"), answer("turn", angle_deg=30),
                            answer("move", distance_m=0.2), answer("finish")])
    with fake_create2_tty() as (tty, firmware):
        adapter = Create2Adapter(port=tty)           # the test's own tty, by name: nothing real is opened
        adapter.attach_device("front_cam", FakeCamera())
        assert adapter.connect()
        app, inbox = _app(main, adapter, standin)
        try:
            _run(app, inbox, "remember this spot, turn a little and go ahead")
        finally:
            adapter.disconnect()
        moving = [(r, left) for _, r, left in firmware.drives if (r, left) != (0, 0)]
        assert moving == [(70, -70), (120, 120)]
        assert firmware.drives[-1][1:] == (0, 0) and firmware.display.strip() == "DONE"
        x, y, theta = adapter.get_odometry()
    assert app.outcomes == ["finished"] and len(chats(standin)) == 4
    assert math.hypot(x, y) == pytest.approx(0.2, abs=0.03)
    assert app.places["start"].pose == pytest.approx((0.0, 0.0, 0.0), abs=0.01)
