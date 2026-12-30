"""Tests for flow v2 enhancements: element ID indexing and spatial queries."""

from __future__ import annotations

import cv2
import numpy as np

from locater.flow import FlowExecutor, parse_step_string


def test_parse_element_id_step():
    s1 = parse_step_string("click:E4")
    assert s1["action"] == "click"
    assert s1["id"] == "E4"

    s2 = parse_step_string("click:id=E12,settle=0.2")
    assert s2["action"] == "click"
    assert s2["id"] == "E12"
    assert s2["settle"] == 0.2

    s3 = parse_step_string("click:text=Submit,below=Password")
    assert s3["action"] == "click"
    assert s3["text"] == "Submit"
    assert s3["below"] == "Password"


def test_flow_resolve_element_id_and_spatial():
    executor = FlowExecutor()
    # Create synthetic test canvas with text
    canvas = np.zeros((400, 600, 3), dtype=np.uint8)
    cv2.putText(canvas, "Username", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(canvas, "Submit", (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    executor.last_frame = canvas
    executor._dirty = False
    executor._frame_time = 1e9

    # Resolve element ID
    c = executor._resolve_element_id("E1", canvas)
    assert c is not None
    assert len(c) == 2

    # Resolve spatial relation: Submit below Username
    step = {"text": "Submit", "below": "Username"}
    pos = executor._resolve_spatial(step, canvas)
    assert pos is not None
    # Submit y must be below Username y
    assert pos[1] > 50
