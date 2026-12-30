"""Screen capture: grab the current display as PNG bytes.

Shells out to whatever screenshot tool the system has (grim, scrot, maim,
ImageMagick import, gnome-screenshot, spectacle, xdg-desktop-portal...).
Set ``SCREENDUMP_CAPTURE_CMD`` to a command template with ``{out}`` as the
output path to force a specific tool.
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

# name -> command builder, each writing a PNG to the given path
_CANDIDATES: list[tuple[str, list[str]]] = [
    ("gnome-screenshot", ["gnome-screenshot", "-f", "{out}"]),
    ("grim", ["grim", "{out}"]),
    ("spectacle", ["spectacle", "-b", "-n", "-o", "{out}"]),
    ("scrot", ["scrot", "{out}"]),
    ("maim", ["maim", "{out}"]),
    ("import", ["import", "-window", "root", "{out}"]),
    ("gnome-shell portal", ["gdbus"]),  # handled by _portal_capture below
]


class CaptureError(RuntimeError):
    pass


def capture_screen_bgr():
    """Ultra-fast zero-tempfile frame capture directly into BGR numpy array.

    On X11 (including headless :99), queries the X server via xwd, bypassing
    disk I/O and PNG encoding entirely (~11ms vs ~170ms).
    """
    disp = os.environ.get("DISPLAY", "")
    if (disp == ":99" or (disp.startswith(":") and not os.environ.get("WAYLAND_DISPLAY"))) and shutil.which("xwd"):
        try:
            import struct
            import numpy as np
            proc = subprocess.run(["xwd", "-root", "-silent"], capture_output=True, env=os.environ, timeout=2)
            raw = proc.stdout
            if proc.returncode == 0 and len(raw) > 100:
                hdr_size = struct.unpack(">I", raw[:4])[0]
                ncolors = struct.unpack(">I", raw[76:80])[0]
                w = struct.unpack(">I", raw[16:20])[0]
                h = struct.unpack(">I", raw[20:24])[0]
                pixel_offset = hdr_size + ncolors * 12
                expected = w * h * 4
                if len(raw) >= pixel_offset + expected:
                    return np.frombuffer(raw[pixel_offset:pixel_offset + expected], dtype=np.uint8).reshape((h, w, 4))[:, :, :3].copy()
        except Exception:
            pass
    return None


def _available_commands() -> list[tuple[str, list[str]]]:
    commands = []
    env = os.environ.get("SCREENDUMP_CAPTURE_CMD")
    if env:
        # Override is tried first
        commands.append((env, shlex.split(env)))

    disp = os.environ.get("DISPLAY", "")
    is_x11 = bool(disp and disp.startswith(":"))
    is_wayland = bool(os.environ.get("WAYLAND_DISPLAY"))

    for name, cmd in _CANDIDATES:
        if not shutil.which(cmd[0]):
            continue
        # If running on an X11 virtual display without Wayland, exclude DBus/Wayland portal tools
        # that capture the host's physical compositor instead of DISPLAY
        if is_x11 and not is_wayland and name in ("grim", "gnome-screenshot", "spectacle", "gnome-shell portal"):
            continue
        commands.append((name, cmd))

    # On GNOME without explicit X11, the portal is the only reliable path; try it first.
    if os.environ.get("XDG_CURRENT_DESKTOP", "").upper() == "GNOME" and not is_x11:
        commands = [c for c in commands if c[0] == "gnome-shell portal"] + [
            c for c in commands if c[0] != "gnome-shell portal"
        ]
    return commands


def _run(cmd: list[str], timeout: float = 8) -> bool:
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout,
        )
        return proc.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _portal_capture(out: str, deadline: float) -> bool:
    """GNOME: request a screenshot through xdg-desktop-portal.

    gnome-shell captures the screen and saves it as ``~/Pictures/
    Screenshot-N.png`` (auto-incremented). For callers without stored
    screenshot permission the portal never delivers its response signal,
    so watch for the new file instead.

    The shell writes the file after a variable delay (1-9s) and rejects
    a new request while a previous one is still in flight ("ongoing
    operation"), so on no-show we settle briefly and retry.
    """
    pics_dir = Path.home() / "Pictures"

    def shots() -> set[str]:
        try:
            with os.scandir(pics_dir) as it:
                return {e.name for e in it if e.name.startswith("Screenshot-")}
        except OSError:
            return set()

    before = shots()
    while time.monotonic() < deadline:
        try:
            subprocess.run(
                ["gdbus", "call", "--session", "--dest", "org.freedesktop.portal.Desktop",
                 "--object-path", "/org/freedesktop/portal/desktop",
                 "--method", "org.freedesktop.portal.Screenshot.Screenshot",
                 "", "{'handle_token': <'screendump'>, 'interactive': <false>}"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
            )
        except (OSError, subprocess.TimeoutExpired):
            return False

        wait_until = min(time.monotonic() + 8, deadline)
        while time.monotonic() < wait_until:
            new = shots() - before
            for name in new:
                path = pics_dir / name
                try:
                    data = path.read_bytes()
                except OSError:
                    continue
                # the shell creates the file empty and fills it in; a PNG is
                # complete once its IEND chunk (12 bytes) is at the end
                if data[-8:-4] == b"IEND":
                    try:
                        Path(out).write_bytes(data)
                    finally:
                        # we created this file; don't litter ~/Pictures
                        path.unlink(missing_ok=True)
                    return True
            time.sleep(0.01)
        time.sleep(5)  # let any in-flight capture finish before retrying
    return False


def capture_screen() -> bytes:
    """Capture the whole screen and return PNG bytes (first tool that works)."""
    # 1. Direct memory capture via xwd if available (avoids disk writes)
    fast_bgr = capture_screen_bgr()
    if fast_bgr is not None:
        try:
            from screendump._lazy import lazy
            cv2 = lazy("cv2")
            ok, buf = cv2.imencode(".png", fast_bgr)
            if ok:
                return buf.tobytes()
        except Exception:
            pass

    # 2. Pipe capture via import png:- if on X11
    disp = os.environ.get("DISPLAY", "")
    if (disp == ":99" or (disp.startswith(":") and not os.environ.get("WAYLAND_DISPLAY"))) and shutil.which("import"):
        try:
            proc = subprocess.run(["import", "-window", "root", "png:-"], capture_output=True, env=os.environ, timeout=3)
            if proc.returncode == 0 and len(proc.stdout) > 100:
                return proc.stdout
        except Exception:
            pass

    commands = _available_commands()
    if not commands:
        raise CaptureError(
            "no screenshot tool found; install one of: grim, scrot, maim, "
            "import, gnome-screenshot, spectacle"
        )
    with tempfile.TemporaryDirectory(prefix="screendump-") as tmp:
        out = str(Path(tmp) / "shot.png")
        for name, cmd in commands:
            if name == "gnome-shell portal":
                ok = _portal_capture(out, time.monotonic() + 30)
            else:
                resolved = [part.replace("{out}", out) for part in cmd]
                ok = _run(resolved)
            if ok and Path(out).exists() and Path(out).stat().st_size > 0:
                return Path(out).read_bytes()
    raise CaptureError(
        "all screenshot tools failed; make sure the desktop session is "
        "unlocked and active, then run with an image path instead"
    )
