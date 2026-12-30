"""Unit tests for flow v3 error-proofing enhancements."""

import json
import pytest
from locater.flow import parse_step_string, normalize_step_dict
from locater.action import resolve_command


def test_parse_assert_variants():
    # Positional bare text
    s1 = parse_step_string("assert:MULTI_TASK_AUDIT_IN_PROGRESS")
    assert s1["action"] == "assert"
    assert s1["text"] == "MULTI_TASK_AUDIT_IN_PROGRESS"

    # Positional element ID
    s2 = parse_step_string("assert:E4")
    assert s2["action"] == "assert"
    assert s2["id"] == "E4"

    # Key-value text
    s3 = parse_step_string("assert:text=Success,fuzzy=0.85")
    assert s3["action"] == "assert"
    assert s3["text"] == "Success"
    assert s3["fuzzy"] == 0.85

    # Synonyms: target, query
    s4 = normalize_step_dict({"action": "assert", "target": "Ready"})
    assert s4["text"] == "Ready"

    s5 = normalize_step_dict({"action": "assert", "target": "E12"})
    assert s5["id"] == "E12"


def test_parse_click_variants():
    # Positional text
    c1 = parse_step_string("click:Submit")
    assert c1["action"] == "click"
    assert c1["text"] == "Submit"

    # Positional element ID
    c2 = parse_step_string("click:E2")
    assert c2["action"] == "click"
    assert c2["id"] == "E2"

    # Coordinates
    c3 = parse_step_string("click:150,300")
    assert c3["action"] == "click"
    assert c3["x"] == 150
    assert c3["y"] == 300

    # Synonyms
    c4 = normalize_step_dict({"action": "click", "element": "E7", "settle": 0.2})
    assert c4["id"] == "E7"
    assert c4["settle"] == 0.2


def test_parse_wait_variants():
    # Duration in seconds
    w1 = parse_step_string("wait:2s")
    assert w1["action"] == "wait"
    assert w1["seconds"] == 2.0

    w2 = parse_step_string("wait:3.5")
    assert w2["action"] == "wait"
    assert w2["seconds"] == 3.5

    # Target text
    w3 = parse_step_string("wait:Dashboard")
    assert w3["action"] == "wait"
    assert w3["text"] == "Dashboard"

    # Target element ID
    w4 = parse_step_string("wait:E1")
    assert w4["action"] == "wait"
    assert w4["id"] == "E1"


def test_parse_type_and_scroll_variants():
    # Type text
    t1 = parse_step_string("type:my password,enter=true")
    assert t1["action"] == "type"
    assert t1["text"] == "my password"
    assert t1["enter"] is True

    # Scroll directions
    sc1 = parse_step_string("scroll:down")
    assert sc1["action"] == "scroll"
    assert sc1["dy"] == -5

    sc2 = parse_step_string("scroll:up")
    assert sc2["action"] == "scroll"
    assert sc2["dy"] == 5


def test_smart_app_launcher():
    # 'terminal' alias resolves to installed terminal
    resolved = resolve_command("terminal -T Test")
    assert "xterm" in resolved or "alacritty" in resolved or "kitty" in resolved

    # Missing binary in known category provides actionable hints
    with pytest.raises(RuntimeError) as exc_info:
        resolve_command("aterm -T Test")
    err = str(exc_info.value)
    assert "aterm" in err
    assert "Available terminal programs:" in err
