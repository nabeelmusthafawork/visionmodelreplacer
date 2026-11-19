"""Tests for FlowExecutor (v6)."""

import pytest
from locater.flow import parse_step_string, FlowExecutor


def test_parse_step_string():
    s1 = parse_step_string("nav:https://example.com")
    assert s1 == {"action": "nav", "url": "https://example.com"}

    s2 = parse_step_string("click:text=Start a post,settle=0.2")
    assert s2["action"] == "click"
    assert s2["text"] == "Start a post"
    assert s2["settle"] == 0.2

    s3 = parse_step_string("type:Hello world!,enter=true")
    assert s3["action"] == "type"
    assert s3["text"] == "Hello world!"
    assert s3["enter"] is True

    s4 = parse_step_string("wait:text=Submit,timeout=5,interval=0.2")
    assert s4["action"] == "wait"
    assert s4["text"] == "Submit"
    assert s4["timeout"] == 5
    assert s4["interval"] == 0.2


def test_parse_desktop_actions():
    s_launch = parse_step_string("launch:gnome-calculator")
    assert s_launch == {"action": "launch", "cmd": "gnome-calculator"}

    s_focus = parse_step_string("focus:OpenCode")
    assert s_focus == {"action": "focus", "window": "OpenCode"}

    s_hotkey = parse_step_string("hotkey:ctrl+shift+p")
    assert s_hotkey == {"action": "key", "combo": "ctrl+shift+p"}

    s_drag = parse_step_string("drag:100,200->450,550")
    assert s_drag == {"action": "drag", "x1": 100, "y1": 200, "x2": 450, "y2": 550}

    s_rclick = parse_step_string("right_click:text=Properties")
    assert s_rclick["action"] == "right_click"
    assert s_rclick["text"] == "Properties"

    s_dclick = parse_step_string("double_click:text=Documents")
    assert s_dclick["action"] == "double_click"
    assert s_dclick["text"] == "Documents"

    s_surface = parse_step_string("surface:brave,maximize=true")
    assert s_surface["action"] == "focus"
    assert s_surface["window"] == "brave"
    assert s_surface["maximize"] is True


def test_find_desktop_app():
    # Should resolve common system apps if present
    app = FlowExecutor._find_desktop_app("brave")
    if app:
        assert "brave" in app.lower()




def test_parse_open_and_type_into():
    from locater.flow import parse_step_string

    s = parse_step_string("open:linkedin.com/feed/")
    assert s["action"] == "nav" and s["newtab"] and s["url"] == "linkedin.com/feed/"
    t = parse_step_string("type:Hello, world,into=Start a post")
    assert t["text"] == "Hello, world" and t["into"] == "Start a post"
    c = parse_step_string("click:text=Post,confirm=true")
    assert c["confirm"] is True


def test_click_irreversible_requires_confirm():
    import pytest
    from locater.flow import _IRREVERSIBLE

    assert "post" in _IRREVERSIBLE
    from locater.flow import FlowExecutor

    ex = FlowExecutor.__new__(FlowExecutor)
    ex.default_window = None
    with pytest.raises(RuntimeError, match="confirm=true"):
        ex.execute_step({"action": "click", "text": "Post"})


def test_resolve_area_names_pixels_and_fractions():
    from locater.flow import resolve_area

    assert resolve_area("right", 1920, 1080) == (960, 0, 1920, 1080)
    assert resolve_area("top-left", 1920, 1080) == (0, 0, 960, 540)
    assert resolve_area("100:200:300:400", 1920, 1080) == (100, 200, 300, 400)
    assert resolve_area("0:0:0.5:0.5", 1920, 1080) == (0, 0, 960, 540)


def test_fresh_frame_reused_until_an_acting_step_dirties_it():
    import numpy as np
    from locater.flow import FlowExecutor

    ex = FlowExecutor.__new__(FlowExecutor)
    ex.last_frame, ex.baseline = None, None
    ex._dirty, ex._frame_time, ex._in_wait = True, 0.0, False
    captures = []

    def fake_capture():
        import time

        captures.append(1)
        ex.last_frame = np.zeros((4, 4, 3), np.uint8)
        ex._frame_time = time.perf_counter()
        ex._dirty = False
        return ex.last_frame

    ex.get_frame = fake_capture
    ex.fresh_frame()
    ex.fresh_frame()
    ex.fresh_frame()
    assert len(captures) == 1          # shared by consecutive searches
    ex._dirty = True                   # an acting step ran
    ex.fresh_frame()
    assert len(captures) == 2
