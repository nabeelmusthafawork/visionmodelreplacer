"""Screen capture for locater (reuses the screendump capture conventions).

Returns PNG bytes of the whole display. Honors ``SCREENDUMP_CAPTURE_CMD``;
otherwise tries grim (wayland), scrot/maim (x11), ImageMagick import, then
the gnome-screenshot fallback.

Tools that only support writing to a file (import, gnome-screenshot) go
through a temp file; stdout-capable tools are read directly.
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import tempfile
from pathlib import Path

# name -> command template writing a PNG to {out}
_FILE_TOOLS = {
    "grim": ["grim", "{out}"],
    "scrot": ["scrot", "{out}"],
    "maim": ["maim", "{out}"],
    "import": ["import", "-window", "root", "{out}"],
    "gnome-screenshot": ["gnome-screenshot", "-f", "{out}"],
}


def _run(cmd: list[str], timeout: float = 15) -> bytes:
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(
            f"{cmd[0]} failed ({proc.returncode}): "
            + proc.stderr.decode("utf-8", "replace")[:300]
        )
    if not proc.stdout:
        raise RuntimeError(f"{cmd[0]} produced empty output")
    return proc.stdout


def _capture_file(cmd: list[str]) -> bytes:
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        path = f.name
    # Remove the placeholder file first so tools like scrot do not divert to _000.png
    try:
        Path(path).unlink(missing_ok=True)
    except OSError:
        pass
    try:
        proc = subprocess.run(
            [part.replace("{out}", path) for part in cmd],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=20,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"{cmd[0]} failed ({proc.returncode}): "
                + proc.stderr.decode("utf-8", "replace")[:300]
            )
        # Check target path, or fallback to _000.png if tool appended a suffix
        target = Path(path)
        if not target.exists() or target.stat().st_size == 0:
            alt = Path(path.replace(".png", "_000.png"))
            if alt.exists() and alt.stat().st_size > 0:
                target = alt
        data = target.read_bytes()
        if not data:
            raise RuntimeError(f"{cmd[0]} produced empty output")
        return data
    finally:
        Path(path).unlink(missing_ok=True)
        Path(path.replace(".png", "_000.png")).unlink(missing_ok=True)


def capture_screen() -> bytes:
    """Capture the whole display as PNG bytes with resilient fallback.

    Raises RuntimeError if no capture tool works.
    """
    try:
        from screendump import capture as _sd_capture
        return _sd_capture.capture_screen()
    except Exception:
        pass

    cmd = os.environ.get("SCREENDUMP_CAPTURE_CMD")
    if cmd:
        try:
            return _capture_file(shlex.split(cmd))
        except (RuntimeError, subprocess.TimeoutExpired):
            # Fall through to fallback capture mechanisms instead of crashing
            pass

    # Direct memory pipe via ImageMagick import on X11 if available (fastest, no temp file)
    if shutil.which("import") and os.environ.get("DISPLAY"):
        try:
            data = _run(["import", "-window", "root", "png:-"], timeout=5)
            if data and data.startswith(b"\x89PNG"):
                return data
        except (RuntimeError, subprocess.TimeoutExpired):
            pass

    for name, template in _FILE_TOOLS.items():
        if not shutil.which(name):
            continue
        try:
            return _capture_file(template)
        except (RuntimeError, subprocess.TimeoutExpired):
            continue
    try:
        from screendump import capture as _sd_capture

        return _sd_capture.capture_screen()
    except Exception:
        pass
    raise RuntimeError(
        "no capture tool found; install grim/scrot/maim/import or set SCREENDUMP_CAPTURE_CMD"
    )
