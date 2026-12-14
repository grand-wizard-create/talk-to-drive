"""``monorobot build`` packages the app, and the listing says only what is true."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest
from conftest import APP_DIR, built_manifest

THIRD_PARTY = ("RUA", "Hebbian", "Unitree", "RobotSkills", "Navi", "Roomba")
CREDIT = (
    "Tool set and safety defaults inspired by Unitree RobotSkills' g1d-r1d-navigation skill "
    "(https://github.com/unitreerobotics/unitree_robotskills/tree/8385ad7/skills/g1d-r1d-navigation, commit "
    "8385ad7, Apache-2.0). No code was copied. Not affiliated with or endorsed by Unitree. Their skill targets the "
    "wheeled R1-D/G1-D with lidar and SLAM and was tested there; this app is an independent, camera-only "
    "reimplementation: no lidar reflex, no map, slow (seconds per step), approximate when returning to places."
)


def _pyproject() -> dict:
    return tomllib.loads((APP_DIR / "pyproject.toml").read_text())


def _has(text: str, name: str) -> bool:
    return re.search(rf"\b{re.escape(name)}\b", text, re.IGNORECASE) is not None


def _readme() -> str:
    return (APP_DIR / "README.md").read_text()


def test_the_listing_names_no_third_party(main) -> None:
    project = _pyproject()
    tool = project["tool"]["monorobot"]
    for text in (project["project"]["name"], project["project"]["description"], tool["description"],
                 main.APP_TITLE, APP_DIR.name, main.SYSTEM_PROMPT, (APP_DIR / "robot.yaml").read_text()):
        assert not any(_has(text, name) for name in THIRD_PARTY), text
    before, _, credits = _readme().partition("## Credits")
    assert credits, "the README has no Credits section"
    assert not any(_has(before, name) for name in THIRD_PARTY), "a third party is named outside Credits"
    main_text = (APP_DIR / "main.py").read_text()
    assert not any(_has(main_text, name) for name in THIRD_PARTY)


def test_the_credit_is_the_proposals_word_for_word() -> None:
    credits = _readme().partition("## Credits")[2]
    assert " ".join(CREDIT.split()) in " ".join(credits.split())


def test_the_listing_claims_no_real_robot_run_and_no_mcp() -> None:
    description = _pyproject()["tool"]["monorobot"]["description"]
    readme = _readme()
    assert "stand-in" in description and "simulated" in description
    assert "not yet run on a real robot" in description and "not yet run on a real robot" in readme.lower()
    for text in (description, readme):
        assert not _has(text, "MCP") or "not MCP" in text, "the README must not call the actions MCP"
        assert "0.2-0.3 m/s" not in text and "0.2 to 0.3 m/s" not in text
        assert "frontier" not in text.lower()
    assert "Go2" not in description and "on the Go2" not in readme


def test_the_notice_credits_without_inventing_a_copyright_holder() -> None:
    notice = (APP_DIR / "NOTICE").read_text()
    assert "Apache License, Version 2.0" in notice
    assert ("Tool set and safety defaults inspired by Unitree RobotSkills g1d-r1d-navigation (Apache-2.0), "
            "https://github.com/unitreerobotics/unitree_robotskills") in " ".join(notice.split())
    assert "Copyright" not in notice.split("Unitree", 1)[1], "their LICENSE names no holder: don't invent one"
    assert "Apache License" in (APP_DIR / "LICENSE").read_text()
    assert not (APP_DIR / "licenses").exists(), "no third-party text is shipped, so no third-party licence file"


def test_the_manifest_fields() -> None:
    tool = _pyproject()["tool"]["monorobot"]
    assert tool["network"] is True and tool["whats_new"].startswith("Listed as a remix of Scout") and tool["license"] == "Apache-2.0"
    assert tool["robots"] == ["softbank_pepper"] and tool["remix_of"] == "grand-wizard-create/scout@0.1.0"


@pytest.mark.slow
def test_monorobot_build_packages_it(tmp_path: Path) -> None:
    manifest, names, _package = built_manifest(tmp_path)
    assert manifest["name"] == "talk-to-drive" and manifest["version"] == "0.1.1"
    assert manifest["compat"]["robots"] == ["irobot_create2", "softbank_pepper"]
    assert "unitree_go2" not in manifest["compat"]["robots"]
    assert manifest["permissions"]["network"] is True
    assert manifest["whats_new"].startswith("Listed as a remix of Scout") and manifest["license"] == "Apache-2.0"
    assert manifest["remix_of"] == "grand-wizard-create/scout@0.1.0"
    assert [slot["name"] for slot in manifest["api_keys"]] == ["model"]
    assert manifest["api_keys"][0]["providers"] == ["openrouter"] and manifest["api_keys"][0]["required"] is False
    for member in ("main.py", "robot.yaml", "pyproject.toml", "README.md", "LICENSE", "NOTICE"):
        assert any(n == member or n.endswith("/" + member) for n in names), member
    assert not any("/tests/" in f"/{n}" for n in names), "the tests were packaged"


def test_the_readmes_run_settings_files_fit_the_app(tmp_path):
    """The terminal section's --binding files read as the engine reads them and give the robot it says."""
    from monorobot.sdk.app_config import AppConfig
    from monorobot.sdk.bindings import apply_run_settings, load_run_settings

    section = _readme().partition("## Use it from a terminal")[2].partition("\n## ")[0]
    blocks = re.findall(r"```yaml\n(.*?)```", section, re.S)
    assert len(blocks) == 2
    config = AppConfig.load(APP_DIR / "robot.yaml")
    results = []
    for n, block in enumerate(blocks):
        path = tmp_path / f"{n}.yaml"
        path.write_text(block.replace("<Pepper's address>", "192.0.2.1"))
        results.append(apply_run_settings(config, load_run_settings(path),
                                          app_robots=["irobot_create2", "softbank_pepper"]))
    create2, pepper = results
    assert create2.robot.type == "irobot_create2" and create2.devices[0].kwargs["device_index"] == 1
    assert pepper.robot.type == "softbank_pepper" and pepper.robot.kwargs == {"ip": "192.0.2.1"}
    assert pepper.devices == []
