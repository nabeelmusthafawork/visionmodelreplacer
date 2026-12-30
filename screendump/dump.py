"""Core screendump processing pipeline.

Encapsulates screen capture, vision analysis, OCR extraction, semantic tree
classification, and rendering into a unified reusable function.
"""

from __future__ import annotations

import json
import shutil
from typing import Any

from screendump._lazy import lazy

cv2 = lazy("cv2")
np = lazy("numpy")

from screendump import layout, ocr, render, semantic, vision


def _thin_text(bgr: np.ndarray, lines: list[ocr.Line]) -> bool:
    """True when the extracted text cannot account for the visible screen.

    A handful of short labels on a full page means the widget pass looked in the
    wrong places. Comparing the OCR box area with the frame's glyph-stroke mass
    catches that, where a fixed "fewer than N lines" test did not: eight large
    browser labels already passed it.
    """
    if len(lines) < 5:
        return True
    covered = sum(max(0, ln.w) * max(0, ln.h) for ln in lines)
    return covered < vision.text_mass(bgr)


def _full_lines(
    bgr: np.ndarray, regions: list[vision.Region], psm: int = 11, min_conf: float = 30.0
) -> list[ocr.Line]:
    """Whole-frame OCR, split at window seams so columns stay separate."""
    words = ocr.ocr_words(bgr, psm=psm, min_conf=min_conf)
    splits = [r.x for r in regions if r.kind == "window" and r.x > 0]
    return ocr.group_lines(words, splits=splits)


def dump_image(
    bgr: np.ndarray,
    is_json: bool = False,
    fast: bool = False,
    targeted: bool = False,
    ascii_chars: bool = False,
    terminal_width: int | None = None,
    psm: int = 11,
    min_conf: float = 30.0,
    debug: dict | None = None,
    window: str | None = None,
    area: str | tuple[int, int, int, int] | None = None,
    mode: str | None = None,
    budget_ms: float | None = None,
) -> str | dict[str, Any]:
    """Run the unified screendump pipeline on a BGR image and return text or dict.

    Supports:
    - window scoping: crops directly to requested window (W1, W2, or window title)
    - area scoping: crops to named area (top, bottom, left, right, etc.) or x1:y1:x2:y2
    - modes: 'auto' (smart targeted + window aware), 'targeted', 'fast', 'full'
    - budget_ms: soft deadline for the OCR stage; bands that would start after
      it are skipped, so a slow frame returns partial text instead of blowing
      the latency target.
    """
    import os
    import time as _time

    deadline = None
    if budget_ms is None:
        env_budget = os.environ.get("VMR_BUDGET_MS")
        budget_ms = float(env_budget) if env_budget else None
    if budget_ms and budget_ms > 0:
        deadline = _time.perf_counter() + budget_ms / 1000.0
    tiny = os.environ.get("VMR_TINY") == "1"
    ultra = os.environ.get("VMR_ULTRA") == "1"
    if tiny:
        bgr = cv2.resize(bgr, (max(1, bgr.shape[1] // 4), max(1, bgr.shape[0] // 4)), interpolation=cv2.INTER_AREA)
    elif ultra:
        bgr = cv2.resize(bgr, (max(1, bgr.shape[1] // 2), max(1, bgr.shape[0] // 2)), interpolation=cv2.INTER_AREA)
    img_h, img_w = bgr.shape[:2]

    # Resolve mode flag compatibility
    resolved_mode = mode.lower() if mode else None
    if resolved_mode is None:
        if targeted:
            resolved_mode = "targeted"
        elif fast:
            resolved_mode = "fast"
        else:
            resolved_mode = "auto"

    # Window Scoping: if a specific window is requested, find and crop to it
    target_window_obj = None
    offset_x, offset_y = 0, 0
    work_bgr = bgr

    if window:
        initial_regions = vision.detect_regions(bgr, debug=debug)
        roots = layout.build_tree(initial_regions, [])
        win_candidates = [r for r in roots if r.kind == "window"]
        w_query = window.strip().lower()
        for w in win_candidates:
            if (
                w.window_id.lower() == w_query
                or w.window_id.lower() == f"w{w_query}"
                or w_query in (w.title or "").lower()
            ):
                target_window_obj = w
                break

        if target_window_obj is not None:
            offset_x, offset_y = target_window_obj.x, target_window_obj.y
            crop_x1 = min(img_w, target_window_obj.right)
            crop_y1 = min(img_h, target_window_obj.bottom)
            work_bgr = bgr[offset_y:crop_y1, offset_x:crop_x1]
            if work_bgr.size == 0:
                work_bgr = bgr
                offset_x, offset_y = 0, 0

    if area:
        from locater.flow import resolve_area
        aw, ah = work_bgr.shape[1], work_bgr.shape[0]
        if isinstance(area, str):
            ax1, ay1, ax2, ay2 = resolve_area(area, aw, ah)
        else:
            ax1, ay1, ax2, ay2 = area
        ax1 = max(0, min(aw, ax1))
        ay1 = max(0, min(ah, ay1))
        ax2 = max(ax1, min(aw, ax2))
        ay2 = max(ay1, min(ah, ay2))
        offset_x += ax1
        offset_y += ay1
        work_bgr = work_bgr[ay1:ay2, ax1:ax2]
        if work_bgr.size == 0:
            work_bgr = bgr
            offset_x, offset_y = 0, 0

    cur_h, cur_w = work_bgr.shape[:2]
    import time as _t

    _t0 = _t.perf_counter()

    # 1. Vision: partition detection and UI contour detection
    regions = vision.detect_regions(work_bgr, debug=debug)
    _t1 = _t.perf_counter()

    # 2. OCR: text extraction based on resolved mode (skipped in tiny/ESP32 profile)
    if tiny or ultra:
        lines = []
    elif resolved_mode in ("targeted", "auto"):
        from screendump import targeted_ocr
        lines = targeted_ocr.extract_targeted_lines(work_bgr, regions, min_conf=min_conf, psm=6)
        if resolved_mode == "auto" and _thin_text(work_bgr, lines):
            # Widget OCR found almost no text: either a document/terminal-style
            # screen, or a page whose cards the contour pass did not segment
            # (dark themes, flat card borders). Re-read the whole frame at full
            # resolution; that is the same read "full" mode does, so quality
            # cannot be worse than asking for full mode deliberately.
            lines = _full_lines(work_bgr, regions, psm=psm, min_conf=min_conf)
    elif resolved_mode == "fast":
        # Fast mode: downsample 2x for global OCR (4x reduction in pixel area)
        small = cv2.resize(work_bgr, (max(1, cur_w // 2), max(1, cur_h // 2)), interpolation=cv2.INTER_AREA)
        raw_words = ocr.ocr_words(small, psm=psm, min_conf=min_conf * 0.9)
        rescaled_words = [
            ocr.Word(text=w.text, x=w.x * 2, y=w.y * 2, w=w.w * 2, h=w.h * 2, conf=w.conf)
            for w in raw_words
        ]
        splits = [r.x for r in regions if r.kind == "window" and r.x > 0]
        lines = ocr.group_lines(rescaled_words, splits=splits)
    else:
        # Full mode: standard deep multi-pass OCR
        lines = _full_lines(work_bgr, regions, psm=psm, min_conf=min_conf)

    # 3. Layout & Semantic tree
    _t2 = _t.perf_counter()
    roots = layout.build_tree(regions, lines)
    semantic.classify(roots)
    if debug is not None:
        _t3 = _t.perf_counter()
        debug["timings"] = {
            "vision_ms": round((_t1 - _t0) * 1000, 1),
            "ocr_ms": round((_t2 - _t1) * 1000, 1),
            "layout_ms": round((_t3 - _t2) * 1000, 1),
        }

    # If scoped to a window or area, remap coordinates back to global desktop space for JSON output
    if (offset_x != 0 or offset_y != 0 or target_window_obj is not None) and is_json:
        res_dict = semantic.to_dict(roots, cur_w, cur_h)
        # Remap coordinates in elements
        for el in res_dict.get("elements", []):
            bx, by, bw, bh = el.get("bbox", [0, 0, 0, 0])
            el["bbox"] = [bx + offset_x, by + offset_y, bw, bh]
        res_dict["screen"] = {"width": img_w, "height": img_h}
        if target_window_obj is not None:
            res_dict["window"] = {
                "id": target_window_obj.window_id,
                "title": target_window_obj.title,
                "bbox": [offset_x, offset_y, cur_w, cur_h],
            }
        return res_dict

    # 4. Serialization / Rendering
    if is_json:
        return semantic.to_dict(roots, cur_w, cur_h)

    width = terminal_width or shutil.get_terminal_size((80, 24)).columns
    return render.render(roots, cur_w, cur_h, width=width, ascii_chars=ascii_chars)

