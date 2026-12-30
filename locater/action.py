"""Action dispatcher for UI automation (mouse clicks, typing, key combinations).

Interacts directly with ydotool (for cursor movement and clicks) and vtype
(for uinput-level keystrokes), with optional pre/post visual verification.
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import time
from typing import Any

from screendump.capture import capture_screen
from screendump.diff import verify_text_input

# App aliases for smart launching
_APP_ALIASES: dict[str, list[str]] = {
    "terminal": ["xterm", "alacritty", "kitty", "xfce4-terminal", "gnome-terminal", "konsole", "foot", "urxvt", "aterm", "st"],
    "browser": ["google-chrome-stable", "google-chrome", "chromium", "firefox", "brave-browser"],
    "editor": ["gedit", "mousepad", "kate", "xed", "pluma", "code", "nano"],
}


def resolve_command(cmd: str | list[str]) -> str:
    """Resolve aliases (e.g. 'terminal', 'browser') and validate binary existence.

    Raises RuntimeError with actionable hints if binary is missing.
    """
    if isinstance(cmd, list):
        parts = list(cmd)
    else:
        parts = shlex.split(cmd)
    if not parts:
        raise ValueError("empty launch command")
    exe = parts[0]

    # 1. Alias expansion
    if exe.lower() in _APP_ALIASES:
        candidates = _APP_ALIASES[exe.lower()]
        for c in candidates:
            if shutil.which(c):
                parts[0] = c
                if c == "xterm" and "-fa" not in parts:
                    parts[1:1] = ["-fa", "DejaVu Sans Mono", "-fs", "11"]
                return shlex.join(parts)
        raise RuntimeError(
            f"No installed program found for alias {exe!r}. Checked: {candidates}"
        )

    # 2. Direct binary check
    if shutil.which(exe):
        if exe == "xterm" and "-fa" not in parts:
            parts[1:1] = ["-fa", "DejaVu Sans Mono", "-fs", "11"]
        return shlex.join(parts)

    # 3. Missing binary: check if it belongs to a known category to provide suggestions
    for cat, members in _APP_ALIASES.items():
        if exe.lower() in members:
            installed = [m for m in members if shutil.which(m)]
            hint = f" Available {cat} programs: {installed}." if installed else ""
            raise RuntimeError(
                f"Executable {exe!r} is not installed on this system.{hint} "
                f"Try using alias 'launch:{cat}' or one of the installed binaries."
            )

    raise RuntimeError(f"Executable {exe!r} is not installed or not in PATH.")


def launch_app(command: str | list[str]) -> str:
    """Launch a native desktop app or binary detached in the background.

    Resolves aliases and validates binary before spawning.
    Returns the resolved command string.
    """
    resolved = resolve_command(command)
    subprocess.Popen(
        resolved,
        shell=True,
        start_new_session=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return resolved

# Absolute ydotool coordinates are already screen pixels on a 1:1 Wayland
# desktop (verified by hovering a known nav icon and reading its tooltip).
# A stale default of 2 halved every click, so the click missed its target.
# Set YDOTOOL_SCALE if a scaled desktop really needs the division.
_DIV = int(os.environ.get("YDOTOOL_SCALE", "1"))  # ydotool coordinate divisor
_VTYPE = os.path.expanduser("~/.local/bin/vtype")

# ydotoold's virtual device has EV_REL only, so ydotool's absolute moves are
# dropped and clicks drift. The absptr daemon owns a uinput device with EV_ABS
# and is the primary pointer; ydotool stays as a fallback.
_ABSPTR = os.environ.get("ABSPTR_SOCKET") or os.path.join(
    os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}"), "absptr-lite.sock"
)


def _use_xdotool() -> bool:
    """Return True if targeting an isolated X11 display (e.g. :99) or an X11 session with xdotool."""
    disp = os.environ.get("DISPLAY")
    if not disp or not shutil.which("xdotool"):
        return False
    # If explicitly on virtual display :99, or WAYLAND_DISPLAY is unset, or forced via VMR_X11
    if disp == ":99" or not os.environ.get("WAYLAND_DISPLAY") or os.environ.get("VMR_X11") == "1":
        return True
    return False


def _to_xdotool_key(combo: str) -> str:
    """Map common human-friendly key names to X11 keysyms for xdotool."""
    KEY_MAP = {
        "enter": "Return",
        "return": "Return",
        "esc": "Escape",
        "escape": "Escape",
        "backspace": "BackSpace",
        "tab": "Tab",
        "space": "space",
        "up": "Up",
        "down": "Down",
        "left": "Left",
        "right": "Right",
        "pageup": "Page_Up",
        "pagedown": "Page_Down",
        "home": "Home",
        "end": "End",
        "f4": "F4",
        "super": "Super_L",
    }
    tokens = [t.strip() for t in combo.split("+")]
    mapped = [KEY_MAP.get(t.lower(), t) for t in tokens]
    return "+".join(mapped)


def _absptr(*cmds: str, timeout: float = 0.5) -> bool:
    """Send one or more commands to the absolute-pointer daemon."""
    import socket

    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(timeout)
            sock.connect(_ABSPTR)
            sock.sendall(("\n".join(cmds) + "\n").encode())
            buf = b""
            while buf.count(b"\n") < len(cmds):
                chunk = sock.recv(256)
                if not chunk:
                    break
                buf += chunk
        return b"err" not in buf
    except (OSError, socket.timeout):
        return False


def _find_socket() -> str:
    env = os.environ.get("YDOTOOL_SOCKET")
    if env:
        return env
    candidates = (
        f"/run/user/{os.getuid()}/.ydotool_socket",  # systemd user service
        "/run/ydotool/.ydotool_socket",
        "/tmp/.ydotool_socket",
    )
    return next((c for c in candidates if os.path.exists(c)), candidates[1])


_SOCKET = _find_socket()

BUTTONS = {
    "left": "0xC0",
    "right": "0xC1",
    "middle": "0xC2",
}


def _ydotool(*args: str) -> None:
    env = dict(os.environ)
    env["YDOTOOL_SOCKET"] = _SOCKET
    try:
        subprocess.run(["ydotool", *args], env=env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"ydotool failed ({exc.returncode}); is ydotoold running at {_SOCKET}?") from exc
    except FileNotFoundError:
        raise RuntimeError("ydotool executable not found on PATH") from None


def move(x: int, y: int) -> None:
    """Move mouse pointer to logical display coordinates."""
    if _use_xdotool():
        subprocess.run(["xdotool", "mousemove", "--sync", str(int(x)), str(int(y))], env=os.environ, check=False)
        return
    if _absptr(f"move {int(x)} {int(y)}"):
        return
    _ydotool("mousemove", "-a", "-x", str(int(x) // _DIV), "-y", str(int(y) // _DIV))


def click(x: int | None = None, y: int | None = None, button: str = "left") -> None:
    """Move (optional) and click mouse button (left, right, middle)."""
    button = button.lower()
    if _use_xdotool():
        btn = {"left": "1", "middle": "2", "right": "3"}.get(button, "1")
        if x is not None and y is not None:
            subprocess.run(["xdotool", "mousemove", "--sync", str(int(x)), str(int(y)), "click", btn], env=os.environ, check=False)
        else:
            subprocess.run(["xdotool", "click", btn], env=os.environ, check=False)
        return
    if x is not None and y is not None:
        if _absptr(f"click {int(x)} {int(y)} {button}"):
            return
        move(x, y)
        time.sleep(0.05)
    elif _absptr(f"tap {button}"):
        return
    btn_code = BUTTONS.get(button, "0xC0")
    _ydotool("click", btn_code)


def right_click(x: int | None = None, y: int | None = None) -> None:
    """Perform a right mouse click (e.g. for context menus)."""
    click(x, y, button="right")


def middle_click(x: int | None = None, y: int | None = None) -> None:
    """Perform a middle mouse click (e.g. paste selection, close tab)."""
    click(x, y, button="middle")


def double_click(x: int | None = None, y: int | None = None) -> None:
    """Perform a rapid double click (e.g. opening desktop icons, files)."""
    if _use_xdotool():
        if x is not None and y is not None:
            subprocess.run(["xdotool", "mousemove", "--sync", str(int(x)), str(int(y)), "click", "--repeat", "2", "--delay", "80", "1"], env=os.environ, check=False)
        else:
            subprocess.run(["xdotool", "click", "--repeat", "2", "--delay", "80", "1"], env=os.environ, check=False)
        return
    click(x, y, button="left")
    time.sleep(0.08)
    click(None, None, button="left")


def mouse_down(button: str = "left") -> None:
    """Press mouse button down without releasing."""
    if _use_xdotool():
        btn = {"left": "1", "middle": "2", "right": "3"}.get(button.lower(), "1")
        subprocess.run(["xdotool", "mousedown", btn], env=os.environ, check=False)
        return
    if _absptr(f"down {button.lower()}"):
        return
    code = "0x40" if button == "left" else "0x41" if button == "right" else "0x42"
    _ydotool("click", code)


def mouse_up(button: str = "left") -> None:
    """Release mouse button up."""
    if _use_xdotool():
        btn = {"left": "1", "middle": "2", "right": "3"}.get(button.lower(), "1")
        subprocess.run(["xdotool", "mouseup", btn], env=os.environ, check=False)
        return
    if _absptr(f"up {button.lower()}"):
        return
    code = "0x80" if button == "left" else "0x81" if button == "right" else "0x82"
    _ydotool("click", code)


def drag(x1: int, y1: int, x2: int, y2: int, steps: int = 12, delay: float = 0.015) -> None:
    """Drag mouse from (x1, y1) to (x2, y2) with button held down.

    Essential for file dragging, window moving, slider adjusting, and text selection.
    """
    if _use_xdotool():
        subprocess.run([
            "xdotool",
            "mousemove", "--sync", str(int(x1)), str(int(y1)),
            "mousedown", "1",
            "mousemove", "--sync", str(int(x2)), str(int(y2)),
            "mouseup", "1",
        ], env=os.environ, check=False)
        return
    move(x1, y1)
    time.sleep(0.06)
    mouse_down("left")
    time.sleep(0.04)
    for i in range(1, steps + 1):
        cur_x = int(x1 + (x2 - x1) * (i / steps))
        cur_y = int(y1 + (y2 - y1) * (i / steps))
        move(cur_x, cur_y)
        time.sleep(delay)
    time.sleep(0.05)
    mouse_up("left")
    time.sleep(0.05)


def scroll(dy: int = -5) -> None:
    """Scroll mouse wheel (e.g. dy=-5 for scroll down, dy=+5 for scroll up)."""
    if _use_xdotool():
        btn = "5" if dy < 0 else "4"
        count = max(1, abs(int(dy)))
        subprocess.run(["xdotool", "click", "--repeat", str(count), btn], env=os.environ, check=False)
        return
    if _absptr(f"scroll {int(dy)}"):
        return
    _ydotool("mousemove", "-w", "--", "0", str(dy))  # "--": negative dy is not an option


def type_text(
    text: str,
    target_bbox: tuple[int, int, int, int] | list[int] | None = None,
    verify: bool = False,
) -> dict[str, Any]:
    """Type string via uinput virtual keyboard or xdotool.

    If verify is True and target_bbox is provided, captures the screen before
    and after typing to confirm that text rendered into the input area.
    """
    before_bgr = None
    if verify and target_bbox:
        try:
            import cv2
            import numpy as np
            raw_before = capture_screen()
            before_bgr = cv2.imdecode(np.frombuffer(raw_before, dtype=np.uint8), cv2.IMREAD_COLOR)
        except Exception:
            before_bgr = None

    if _use_xdotool():
        cmd = ["xdotool", "type", "--clearmodifiers", "--delay", "12", "--", text]
        try:
            subprocess.run(cmd, env=os.environ, check=True)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"typing failed ({exc.returncode})") from exc
    elif os.path.exists(_VTYPE):
        cmd = ["sudo", "-n", "python3", _VTYPE, "type", text]
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"typing failed ({exc.returncode}): {exc.stderr}") from exc
    else:
        cmd = ["kbm", "type", text]
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"typing failed ({exc.returncode}): {exc.stderr}") from exc

    result: dict[str, Any] = {"text": text, "status": "typed"}
    if before_bgr is not None and target_bbox is not None:
        try:
            import cv2
            import numpy as np
            time.sleep(0.1)
            raw_after = capture_screen()
            after_bgr = cv2.imdecode(np.frombuffer(raw_after, dtype=np.uint8), cv2.IMREAD_COLOR)
            diff_info = verify_text_input(before_bgr, after_bgr, input_bbox=target_bbox)
            result["input_verified"] = diff_info["verified"]
            result["change_details"] = diff_info["details"]
        except Exception as exc:
            result["input_verified"] = None
            result["verify_error"] = str(exc)

    return result


def press_key(combo: str) -> None:
    """Send key combination (e.g. 'ctrl+l', 'enter', 'esc')."""
    if _use_xdotool():
        cmd = ["xdotool", "key", "--clearmodifiers", _to_xdotool_key(combo)]
        try:
            subprocess.run(cmd, env=os.environ, check=True)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"key combo failed ({exc.returncode})") from exc
    elif os.path.exists(_VTYPE):
        cmd = ["sudo", "-n", "python3", _VTYPE, "key", combo]
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"key combo failed ({exc.returncode}): {exc.stderr}") from exc
    else:
        cmd = ["kbm", "key", combo]
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"key combo failed ({exc.returncode}): {exc.stderr}") from exc


def open_url(url: str) -> bool:
    """Open ``url`` in the default browser's running session and raise it.

    Uses the browser's .desktop launcher (gtk-launch), which carries a Wayland
    activation token, so the window really comes to the front.
    """
    if not shutil.which("gtk-launch") or not shutil.which("xdg-settings"):
        return False
    if "://" not in url and not url.startswith("about:"):
        url = "https://" + url
    try:
        desktop = subprocess.run(
            ["xdg-settings", "get", "default-web-browser"],
            capture_output=True, text=True, timeout=3,
        ).stdout.strip()
        if not desktop:
            return False
        subprocess.run(
            ["gtk-launch", desktop.removesuffix(".desktop"), url],
            check=True, capture_output=True, timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return True
