"""flow.py: Autonomous Multi-Step Action Pipeline for v6.

Executes end-to-end multi-step agent plans in a single local execution loop,
collapsing multi-turn conversational back-and-forth into a single sub-3-second call.

Supported Step Types:
  - nav: URL (focuses URL bar, types URL, hits enter)
  - click: query (text, coordinates, or spatial)
  - type: text (with optional enter=true, verify=true)
  - wait: query (polls local frame until target appears or timeout)
  - key: key combination (ctrl+l, enter, esc, etc.)
  - scroll: ticks (dy=-5)
  - dump: captures final screen representation
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time
from typing import Any

from screendump._lazy import lazy

cv2 = lazy("cv2")
np = lazy("numpy")

from locater import action, match, spatial, windows
from locater.capture import capture_screen
from screendump import dump, layout, vision
from screendump.diff import compute_region_diff, find_dirty_rects


def _decode(raw: bytes) -> np.ndarray | None:
    return cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)


# Labels whose click publishes/sends/destroys something; require confirm=true.
_IRREVERSIBLE = {
    "post", "send", "submit", "publish", "delete", "remove", "tweet", "share",
    "confirm", "pay", "buy", "purchase", "place order",
}


_AREAS = {  # name -> (x1, y1, x2, y2) as fractions of the screen
    "left": (0, 0, 0.5, 1), "right": (0.5, 0, 1, 1),
    "top": (0, 0, 1, 0.5), "bottom": (0, 0.5, 1, 1),
    "top-left": (0, 0, 0.5, 0.5), "top-right": (0.5, 0, 1, 0.5),
    "bottom-left": (0, 0.5, 0.5, 1), "bottom-right": (0.5, 0.5, 1, 1),
    "center": (0.25, 0.25, 0.75, 0.75),
    "topbar": (0, 0, 1, 0.15), "bottombar": (0, 0.85, 1, 1),
}


def resolve_area(spec: str, width: int, height: int) -> tuple[int, int, int, int]:
    """Turn an area hint into a pixel box.

    ``spec`` is a name (left, right, top, bottom, top-left, ..., center,
    topbar), or ``x1:y1:x2:y2`` in pixels, or in fractions (all values <= 1).
    """
    spec = spec.strip().lower()
    if spec in _AREAS:
        fx1, fy1, fx2, fy2 = _AREAS[spec]
    else:
        try:
            a, b, c, d = (float(v) for v in spec.replace(",", ":").split(":"))
        except ValueError:
            raise ValueError(f"bad area {spec!r}: use a name like 'right' or x1:y1:x2:y2")
        if max(a, b, c, d) <= 1:
            fx1, fy1, fx2, fy2 = a, b, c, d
        else:
            return (int(a), int(b), int(c), int(d))
    return (int(fx1 * width), int(fy1 * height), int(fx2 * width), int(fy2 * height))


FRAME_MAX_AGE = 3.0  # seconds a captured frame may be reused by search steps


class FlowExecutor:
    """High-speed chained action pipeline."""

    def __init__(self, default_window: str | None = None, verbose: bool = False):
        self.default_window = default_window
        self.verbose = verbose
        self.last_frame: np.ndarray | None = None
        self.baseline: np.ndarray | None = None
        self._dirty = True
        self._frame_time = 0.0
        self._in_wait = False
        self._window_region_cache: dict[str, tuple[int, int, int, int] | None] = {}
        self._region_cache_frame: np.ndarray | None = None
        self._match_cache: dict[tuple, Any] = {}
        self._match_cache_frame: np.ndarray | None = None
        self._deadline: float | None = None
        self.execution_log: list[dict[str, Any]] = []

    def get_frame(self) -> np.ndarray:
        raw = capture_screen()
        bgr = _decode(raw)
        if bgr is None:
            raise RuntimeError("Failed to capture and decode screen frame")
        self.last_frame = bgr
        self._frame_time = time.perf_counter()
        self._dirty = False
        if not self._in_wait:
            # frame from before/while the current action ran; wait_change
            # diffs against it so changes that happen *during* the action
            # (slow OCR, fast page loads) are not missed
            self.baseline = bgr
        return bgr

    def fresh_frame(self) -> np.ndarray:
        """Frame for a search step, reused while the screen is known unchanged.

        Consecutive searches (assert -> click -> wait ...) with no acting step
        between them share one capture and, via the OCR band cache, one OCR.
        Acting steps mark the frame stale; frames also expire after
        ``FRAME_MAX_AGE`` seconds since pages animate/load on their own.
        """
        if (
            not self._dirty
            and self.last_frame is not None
            and time.perf_counter() - self._frame_time < FRAME_MAX_AGE
        ):
            if not self._in_wait:
                self.baseline = self.last_frame
            return self.last_frame
        return self.get_frame()

    def _region(self, step: dict[str, Any], bgr: np.ndarray, window: str | None):
        """Search area for a step: ``in=`` hint first, else the ``window``, else all."""
        spec = step.get("in")
        if spec:
            h, w = bgr.shape[:2]
            return resolve_area(str(spec), w, h)
        return self.get_window_region(bgr, window) if window else None

    def _search(
        self,
        bgr: np.ndarray,
        region,
        text: str,
        fuzzy: float,
        max_n: int | None = 1,
        fast: bool = False,
        coarse_only: bool = False,
        deadline: float | None = None,
    ):
        """match.locate with a per-frame cache and coarse-to-fine OCR."""
        if self._match_cache_frame is not bgr:
            self._match_cache = {}
            self._match_cache_frame = bgr
        key = (
            tuple(region) if region else None,
            text,
            float(fuzzy),
            max_n,
            bool(fast),
            bool(coarse_only),
        )
        hit = self._match_cache.get(key)
        if hit is None:
            dl = deadline if deadline is not None else self._deadline
            hit = match.locate(
                bgr,
                region=region,
                text=text,
                fuzzy=float(fuzzy),
                max_n=max_n,
                fast=fast,
                coarse_only=coarse_only,
                deadline=dl,
            )
            if not (dl is not None and not hit[0]):
                self._match_cache[key] = hit
        return hit

    def get_window_region(self, bgr: np.ndarray, window_id: str) -> tuple[int, int, int, int] | None:
        if self._region_cache_frame is not bgr:
            self._window_region_cache = {}
            self._region_cache_frame = bgr
        key = window_id.strip().lower()
        if key in self._window_region_cache:
            return self._window_region_cache[key]

        regs = vision.detect_regions(bgr)
        roots = layout.build_tree(regs, [])
        windows = [r for r in roots if r.kind == "window"]
        w_query = key
        result = None
        for w in windows:
            if (
                w.window_id.lower() == w_query
                or w.window_id.lower() == f"w{w_query}"
                or w_query in (w.title or "").lower()
            ):
                result = (w.x, w.y, w.right, w.bottom)
                break
        self._window_region_cache[key] = result
        return result

    @staticmethod
    def _find_desktop_app(q: str) -> str | None:
        """Resolve query to a FreeDesktop .desktop application name."""
        desktop_dirs = [
            "/usr/share/applications",
            os.path.expanduser("~/.local/share/applications"),
            "/var/lib/flatpak/exports/share/applications",
            os.path.expanduser("~/.local/share/flatpak/exports/share/applications"),
        ]
        q_clean = q.lower().strip()
        candidates: list[tuple[int, str]] = []
        for d in desktop_dirs:
            if not os.path.isdir(d):
                continue
            for p in glob.glob(os.path.join(d, "*.desktop")):
                base = os.path.splitext(os.path.basename(p))[0].lower()
                if q_clean == base:
                    return base
                if q_clean in base or base in q_clean:
                    candidates.append((abs(len(base) - len(q_clean)), base))
                else:
                    try:
                        with open(p, "r", encoding="utf-8", errors="ignore") as f:
                            for line in f:
                                line_s = line.strip().lower()
                                if line_s.startswith("name=") and q_clean in line_s[5:]:
                                    candidates.append((abs(len(line_s[5:]) - len(q_clean)) + 5, base))
                                    break
                    except Exception:
                        pass
        if candidates:
            candidates.sort(key=lambda x: x[0])
            return candidates[0][1]
        return None

    def surface_target(self, query: str, maximize: bool = False) -> dict[str, Any]:
        """Universal Multi-Strategy Window Surfacing across Wayland, X11, GNOME, KDE:
        1. FreeDesktop .desktop activation (gtk-launch / gio launch): activates native Wayland apps cleanly.
        2. Detected Window Header: clicks visible title bar if segmented.
        3. Visible Tab / Title OCR Matching: finds tabs or titles across display and clicks them.
        4. Window Manager fallbacks (wmctrl, xdotool).
        5. Optional Maximize (super+up).
        """
        q = str(query).strip()
        q_lower = q.lower()
        res: dict[str, Any] = {"target": q, "status": "ok"}

        # Strategy 0: exact focus through the windowctl GNOME extension (if loaded)
        if windows.activate(q):
            time.sleep(0.2)
            res["strategy"] = "windowctl"
            if maximize:
                action.press_key("super+up")
                time.sleep(0.15)
            return res

        bgr = self.get_frame()

        # Strategy 1: Detected Window Region (via Screendump layout segmentation)
        w_reg = self.get_window_region(bgr, q)
        if w_reg:
            wx1, wy1, wx2, wy2 = w_reg
            click_x = wx1 + min(80, max(20, (wx2 - wx1) // 4))
            click_y = wy1 + 15
            action.click(click_x, click_y)
            time.sleep(0.2)
            res["strategy"] = "window_header"
            res["coords"] = [click_x, click_y]
            if maximize:
                action.press_key("super+up")
                time.sleep(0.15)
            return res

        # Strategy 2: Tab / Title OCR matching (finds browser tabs or window headings)
        matches, _ = self._search(bgr, None, q, 0.6, max_n=3)
        if matches:
            best = min(matches, key=lambda m: m.bbox[1])
            cx, cy = best.center
            action.click(cx, cy)
            time.sleep(0.25)
            res["strategy"] = "tab_title_ocr"
            res["coords"] = [cx, cy]
            res["matched_text"] = best.criteria.get("text", q)
            if maximize:
                action.press_key("super+up")
                time.sleep(0.15)
            return res

        # Strategy 3: Window Manager IPC (wmctrl, xdotool)
        if shutil.which("wmctrl"):
            r = subprocess.run(["wmctrl", "-a", q], capture_output=True)
            if r.returncode == 0:
                res["strategy"] = "wmctrl"
                time.sleep(0.2)
                return res

        if shutil.which("xdotool"):
            r = subprocess.run(["xdotool", "search", "--name", q, "windowactivate"], capture_output=True)
            if r.returncode == 0:
                res["strategy"] = "xdotool"
                time.sleep(0.2)
                return res

        # Strategy 4: Alt-Tab cycle fallback
        action.press_key("alt+tab")
        time.sleep(0.2)
        res["strategy"] = "alt_tab"
        return res

    def execute_step(self, step: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        act = step.get("action", "").lower()
        step_window = step.get("window", self.default_window)
        res: dict[str, Any] = {"action": act, "status": "ok"}
        self._in_wait = act in ("wait", "wait_change", "assert")

        if act == "nav":
            # Fast navigation: focuses address bar, writes URL, sends enter
            url = step.get("url") or step.get("target")
            if not url:
                raise ValueError("nav step requires 'url'")
            before = self.get_frame()
            if step.get("newtab") and action.open_url(url):
                # opened + raised by the desktop's own launcher; no focus juggling
                res["via"] = "launcher"
            else:
                # If target window is given, click near top of window to focus it
                if step_window:
                    w_reg = self.get_window_region(before, step_window)
                    if w_reg:
                        wx1, wy1, wx2, wy2 = w_reg
                        action.click(wx1 + (wx2 - wx1) // 3, wy1 + 50)
                        time.sleep(0.08)
                if step.get("newtab"):
                    action.press_key("ctrl+t")
                    time.sleep(0.15)
                else:
                    action.press_key("ctrl+l")
                    time.sleep(0.08)
                    action.press_key("ctrl+a")
                    time.sleep(0.05)
                action.type_text(url)
                time.sleep(0.05)
                action.press_key("enter")
            res["navigated_to"] = url
            # block until the page actually repaints, so the next step sees it
            deadline = time.perf_counter() + float(step.get("timeout", 6.0))
            while time.perf_counter() < deadline:
                time.sleep(0.2)
                if np.count_nonzero(cv2.absdiff(before, self.get_frame())) > 5000:
                    break

        elif act == "click":
            x = step.get("x")
            y = step.get("y")
            text = step.get("text")
            settle = float(step.get("settle", 0.15))
            button = step.get("button", "left")

            if x is not None and y is not None:
                action.click(int(x), int(y), button=button)
                res["clicked_coords"] = [int(x), int(y)]
            elif text:
                if text.strip().lower() in _IRREVERSIBLE and not step.get("confirm"):
                    raise RuntimeError(
                        f"refusing to click {text!r}: it may publish/send/delete; "
                        "add confirm=true to allow"
                    )
                bgr = self.fresh_frame()
                region = self._region(step, bgr, step_window)
                matches, _ = self._search(
                    bgr, region, text, float(step.get("fuzzy", 0.8)), max_n=1
                )
                if not matches:
                    # One retry on a fresh frame: the previous capture may be stale.
                    bgr = self.get_frame()
                    region = self._region(step, bgr, step_window)
                    matches, _ = self._search(
                        bgr, region, text, float(step.get("fuzzy", 0.8)), max_n=1
                    )
                if not matches:
                    raise RuntimeError(f"click failed: element with text {text!r} not found")
                top = matches[0]
                cx, cy = top.center
                action.click(cx, cy, button=button)
                res["clicked_text"] = text
                res["matched_text"] = top.criteria.get("matched", text)
                res["match_score"] = round(top.score, 2)
                res["target"] = [cx, cy]
                res["bbox"] = list(top.bbox)
            else:
                raise ValueError("click step requires either [x, y] or 'text'")
            time.sleep(settle)

        elif act == "type":
            text = step.get("text", "")
            x = step.get("x")
            y = step.get("y")
            press_enter = bool(step.get("enter", False))
            verify = bool(step.get("verify", False))

            into = step.get("into")
            if into and x is None:
                bgr = self.fresh_frame()
                region = self._region(step, bgr, step_window)
                found, _ = self._search(
                    bgr, region, into, float(step.get("fuzzy", 0.8)), max_n=1
                )
                if not found:
                    raise RuntimeError(f"type failed: field {into!r} not found")
                x, y = found[0].center
                res["target"] = [x, y]
                res["matched_text"] = found[0].criteria.get("matched", into)

            if x is not None and y is not None:
                action.click(int(x), int(y))
                time.sleep(0.08)

            t_info = action.type_text(text, verify=verify)
            res["type_result"] = t_info
            if press_enter:
                time.sleep(0.05)
                action.press_key("enter")
                res["pressed_enter"] = True

        elif act == "wait":
            # Ultra-fast local polling loop
            text = step.get("text")
            timeout = float(step.get("timeout", 6.0))
            poll_interval = float(step.get("interval", 0.15))
            start_t = time.perf_counter()
            found = False

            first_poll = True
            while time.perf_counter() - start_t < timeout:
                bgr = self.fresh_frame() if first_poll else self.get_frame()
                first_poll = False
                region = self._region(step, bgr, step_window)
                matches, _ = self._search(
                    bgr, region, text, float(step.get("fuzzy", 0.8)), max_n=1
                )
                if matches:
                    found = True
                    res["found"] = True
                    res["wait_time_seconds"] = round(time.perf_counter() - start_t, 3)
                    res["target"] = list(matches[0].center)
                    res["bbox"] = list(matches[0].bbox)
                    break
                time.sleep(poll_interval)

            if not found:
                raise TimeoutError(f"wait timed out after {timeout}s: element {text!r} not found")

        elif act == "launch":
            cmd = step.get("cmd") or step.get("command")
            if not cmd:
                raise ValueError("launch step requires 'cmd'")
            action.launch_app(cmd)
            res["launched"] = cmd

        elif act in ("focus", "surface"):
            win_q = step.get("window") or step.get("target") or step.get("title") or step.get("app")
            if not win_q:
                raise ValueError("focus/surface step requires 'window', 'target', or 'app'")
            maximize = bool(step.get("maximize", False))
            surf_res = self.surface_target(str(win_q), maximize=maximize)
            res.update(surf_res)
            time.sleep(0.15)

        elif act in ("right_click", "double_click", "middle_click"):
            btn = "right" if act == "right_click" else "middle" if act == "middle_click" else "left"
            is_double = act == "double_click"
            x = step.get("x")
            y = step.get("y")
            text = step.get("text")
            settle = float(step.get("settle", 0.15))

            if x is not None and y is not None:
                cx, cy = int(x), int(y)
            elif text:
                bgr = self.fresh_frame()
                region = self._region(step, bgr, step_window)
                matches, _ = self._search(bgr, region, text, float(step.get("fuzzy", 0.8)), max_n=1)
                if not matches:
                    raise RuntimeError(f"{act} failed: element {text!r} not found")
                cx, cy = matches[0].center
                res["target"] = [cx, cy]
            else:
                raise ValueError(f"{act} requires either [x, y] or 'text'")

            if is_double:
                action.double_click(cx, cy)
            else:
                action.click(cx, cy, button=btn)
            res[f"performed_{act}"] = [cx, cy]
            time.sleep(settle)

        elif act == "drag":
            x1, y1 = int(step["x1"]), int(step["y1"])
            x2, y2 = int(step["x2"]), int(step["y2"])
            action.drag(x1, y1, x2, y2)
            res["dragged"] = {"from": [x1, y1], "to": [x2, y2]}

        elif act == "wait_change":
            timeout = float(step.get("timeout", 5.0))
            poll = float(step.get("interval", 0.1))
            start_t = time.perf_counter()
            prev_bgr = self.baseline if self.baseline is not None else self.get_frame()
            changed = False
            while time.perf_counter() - start_t < timeout:
                cur_bgr = self.get_frame()
                # ignore the top panel (clock/tray tick on their own)
                diff = cv2.absdiff(prev_bgr[32:], cur_bgr[32:])
                if np.count_nonzero(diff) > int(step.get("min_pixels", 1500)):
                    changed = True
                    res["changed"] = True
                    res["wait_time_seconds"] = round(time.perf_counter() - start_t, 3)
                    break
            if not changed:
                raise TimeoutError("wait_change timed out: no screen pixels changed")

        elif act == "assert":
            text = step.get("text")
            if not text:
                raise ValueError("assert step requires 'text'")
            bgr = self.fresh_frame()
            region = self._region(step, bgr, step_window)
            matches, _ = self._search(
                bgr, region, text, float(step.get("fuzzy", 0.8)), max_n=1,
            )
            if not matches:
                raise AssertionError(f"assert failed: text {text!r} not found on screen")
            res["asserted_text"] = text
            res["bbox"] = list(matches[0].bbox)

        elif act == "key" or act == "hotkey":
            combo = step.get("combo") or step.get("key")
            if not combo:
                raise ValueError("key step requires 'combo' or 'key'")
            action.press_key(combo)
            res["pressed"] = combo

        elif act == "scroll":
            dy = int(step.get("dy", -5))
            action.scroll(dy)
            res["scrolled_ticks"] = dy

        elif act == "move":
            x = step.get("x")
            y = step.get("y")
            if x is None or y is None:
                raise ValueError("move step requires x and y")
            action.move(int(x), int(y))
            res["moved_to"] = [int(x), int(y)]

        elif act == "sleep":
            sec = float(step.get("duration", 0.5))
            time.sleep(sec)
            res["slept_seconds"] = sec

        res["duration_seconds"] = round(time.perf_counter() - t0, 3)
        self.execution_log.append(res)
        return res

    def run_flow(
        self,
        steps: list[dict[str, Any]],
        post_dump: bool = True,
        budget: float | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        results: list[dict[str, Any]] = []
        error: str | None = None
        self._deadline = (t0 + budget) if budget else None

        for idx, step in enumerate(steps):
            try:
                if budget:
                    remaining = budget - (time.perf_counter() - t0)
                    if remaining <= 0.05:
                        raise TimeoutError(f"budget {budget}s exceeded")
                    step = dict(step)
                    if str(step.get("action", "")).lower() == "wait":
                        step["timeout"] = min(float(step.get("timeout", 6.0)), remaining)
                    elif str(step.get("action", "")).lower() == "sleep":
                        step["duration"] = min(float(step.get("duration", 0.5)), remaining)
                out = self.execute_step(step)
                if str(step.get("action", "")).lower() not in ("wait", "wait_change", "assert"):
                    self._dirty = True  # the step acted on the screen
                results.append(out)
            except Exception as exc:
                error = f"Step {idx + 1} ({step.get('action')}): {exc}"
                results.append({"step_index": idx, "action": step.get("action"), "error": str(exc), "status": "failed"})
                break

        final_dump = None
        if post_dump and error is None:
            bgr = self.fresh_frame()
            final_dump = dump.dump_image(
                bgr,
                is_json=True,
                window=self.default_window,
                mode="targeted",
            )

        total_elapsed = round(time.perf_counter() - t0, 3)
        self._deadline = None
        return {
            "ok": error is None,
            "total_elapsed_seconds": total_elapsed,
            "steps_executed": len(results),
            "step_results": results,
            "error": error,
            "final_dump": final_dump,
        }


def parse_step_string(s: str) -> dict[str, Any]:
    """Parse concise step format, e.g.:

    'nav:https://example.com'
    'click:text=Start a post,settle=0.2'
    'type:Hello world!,enter=true'
    'wait:text=Submit,timeout=5'
    """
    if ":" not in s:
        return {"action": s.strip()}
    act, rest = s.split(":", 1)
    act = act.strip().lower()
    step: dict[str, Any] = {"action": act}

    if act == "nav" and "=" not in rest:
        step["url"] = rest.strip()
        return step

    if act == "open":
        step["action"] = "nav"
        step["newtab"] = True
        step["url"] = rest.strip()
        return step

    if act in ("launch", "run") and "=" not in rest:
        step["action"] = "launch"
        step["cmd"] = rest.strip()
        return step

    if act in ("focus", "surface"):
        step["action"] = "focus"
        parts = rest.split(",")
        for p in parts:
            if "=" in p:
                k, v = p.split("=", 1)
                k, v = k.strip(), v.strip()
                if v.lower() == "true":
                    step[k] = True
                elif v.lower() == "false":
                    step[k] = False
                else:
                    step[k] = v
            elif "window" not in step:
                step["window"] = p.strip()
        return step

    if act in ("key", "hotkey"):
        step["action"] = "key"
        parts = rest.split(",")
        for p in parts:
            if "=" in p:
                k, v = p.split("=", 1)
                k, v = k.strip(), v.strip()
                step[k] = float(v) if v.replace(".", "", 1).isdigit() else v
            elif "combo" not in step and "key" not in step:
                step["combo"] = p.strip()
        return step

    if act == "drag" and "->" in rest:
        # e.g. drag:100,200->400,500
        p1, p2 = rest.split("->", 1)
        x1, y1 = (int(v.strip()) for v in p1.split(","))
        x2, y2 = (int(v.strip()) for v in p2.split(","))
        step["x1"], step["y1"], step["x2"], step["y2"] = x1, y1, x2, y2
        return step

    if act == "type":
        text_val = rest
        if ",enter=true" in text_val:
            step["enter"] = True
            text_val = text_val.replace(",enter=true", "")
        if ",verify=true" in text_val:
            step["verify"] = True
            text_val = text_val.replace(",verify=true", "")
        m = re.search(r",into=([^,]+)$", text_val)
        if m:
            step["into"] = m.group(1).strip()
            text_val = text_val[: m.start()]
        if text_val.startswith("text="):
            text_val = text_val[5:]
        step["text"] = text_val.strip()
        return step

    if act == "move":
        nums = []
        for p in rest.replace(",", " ").split():
            if p.isdigit():
                nums.append(int(p))
        if len(nums) >= 2:
            step["x"], step["y"] = nums[0], nums[1]
        for p in rest.split(","):
            if "=" in p:
                k, v = p.split("=", 1)
                k, v = k.strip(), v.strip()
                try:
                    step[k] = int(v)
                except ValueError:
                    step[k] = v
        return step

    # Key-value options separated by comma
    parts = rest.split(",")
    for p in parts:
        if "=" in p:
            k, v = p.split("=", 1)
            k, v = k.strip(), v.strip()
            if v.lower() == "true":
                step[k] = True
            elif v.lower() == "false":
                step[k] = False
            else:
                try:
                    step[k] = int(v) if v.isdigit() else float(v)
                except ValueError:
                    step[k] = v
        else:
            # Positional fallback
            if act in ("click", "wait", "type") and "text" not in step:
                step["text"] = p.strip()
    return step


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="flow",
        description="Autonomous Multi-Step Action Pipeline (v6)",
    )
    parser.add_argument(
        "--step",
        dest="steps",
        action="append",
        help="action step specification (e.g. 'nav:https://...', 'click:text=Post', 'type:Hello')",
    )
    parser.add_argument("--json-flow", help="JSON string or path to JSON file containing step list")
    parser.add_argument("--window", help="default window scope (e.g. W1, W2, W3)")
    parser.add_argument("--no-dump", action="store_true", help="do not dump final screen state")
    parser.add_argument("--summary", action="store_true", help="print concise step status only")
    parser.add_argument("--compact", action="store_true", help="token-cheap one-line output")
    parser.add_argument("--max-steps", type=int, default=20, help="cap steps per command (default 20)")
    parser.add_argument("--budget", type=float, default=5.0, help="wall-clock budget per command in seconds (0 = off)")
    parser.add_argument("--replan-context", action="store_true", help="include tiny targeted dump on failure")
    parser.add_argument("--no-daemon", action="store_true", help="run in-process even if visiond is up")
    parser.add_argument("-j", "--json", action="store_true", help="output structured JSON")
    args = parser.parse_args(argv)

    steps: list[dict[str, Any]] = []
    if args.json_flow:
        raw_str = args.json_flow
        if os.path.exists(raw_str):
            raw_str = open(raw_str).read()
        loaded = json.loads(raw_str)
        steps = loaded if isinstance(loaded, list) else loaded.get("steps", [])
    elif args.steps:
        for s in args.steps:
            steps.append(parse_step_string(s))
    else:
        raise SystemExit("error: specify at least one --step or a --json-flow file")

    steps = steps[: max(0, args.max_steps)]
    post_dump = (
        args.replan_context
        and not args.no_dump
        and not args.summary
        and not args.compact
    )
    executor = None
    result = None
    if not args.no_daemon:
        from screendump.daemon import send_daemon_request
        resp = send_daemon_request(
            {
                "cmd": "flow",
                "steps": steps,
                "window": args.window,
                "post_dump": post_dump,
                "replan_context": args.replan_context,
                "budget": args.budget or None,
            },
            timeout=120.0,
        )
        if resp and resp.get("ok"):
            result = resp["result"]
            if resp.get("context"):
                result["_context"] = resp["context"]
    if result is None:
        executor = FlowExecutor(default_window=args.window)
        result = executor.run_flow(steps, post_dump=post_dump, budget=args.budget or None)

    if args.compact:
        if result["ok"]:
            print(f'OK steps={result["steps_executed"]} time={result["total_elapsed_seconds"]}')
        else:
            failed_idx = result["steps_executed"] - 1
            failed = result["step_results"][-1] if result["step_results"] else {}
            ctx = ""
            if result.get("_context"):
                ctx = " context=" + result["_context"]
            elif args.replan_context and executor is not None:
                bgr = executor.fresh_frame()
                dump_text = dump.dump_image(bgr, is_json=False, mode="targeted", window=args.window)
                ctx = " context=" + " | ".join(line.strip() for line in dump_text.splitlines() if line.strip())[:500]
            print(
                f'FAIL step={failed_idx + 1} action={failed.get("action", "?")} '
                f'error={failed.get("error") or result["error"]}{ctx}',
                file=sys.stderr,
            )
        return 0 if result["ok"] else 1

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"Flow {'COMPLETED' if result['ok'] else 'FAILED'} in {result['total_elapsed_seconds']}s ({result['steps_executed']} steps)")
        for idx, res in enumerate(result.get("step_results", [])):
            print(f"  Step {idx+1}: {res.get('action')} -> {res.get('status')} ({res.get('duration_seconds', 0)}s)")
        if result.get("error"):
            print(f"Error: {result['error']}", file=sys.stderr)
            return 1
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
