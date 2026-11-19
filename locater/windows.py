"""Window listing/focus through the optional windowctl GNOME Shell extension.

Falls back gracefully (returns None / False) when the extension isn't loaded,
so callers can use the OCR-based strategies instead.
"""

from __future__ import annotations

import json
import shutil
import subprocess

_DEST = "org.visionmodelreplacer.WindowCtl"
_PATH = "/org/visionmodelreplacer/WindowCtl"


def _call(method: str, *args: str) -> str | None:
    if not shutil.which("gdbus"):
        return None
    try:
        proc = subprocess.run(
            ["gdbus", "call", "--session", "--dest", _DEST, "--object-path", _PATH,
             "--method", f"{_DEST}.{method}", *args],
            capture_output=True, text=True, timeout=3,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return proc.stdout.strip() if proc.returncode == 0 else None


def list_windows() -> list[dict] | None:
    out = _call("List")
    if out is None:
        return None
    # gdbus prints e.g. ('[{"id":1,...}]',)
    start, end = out.find("'"), out.rfind("'")
    try:
        return json.loads(out[start + 1 : end].replace("\\'", "'"))
    except ValueError:
        return None


def activate(query: str) -> bool:
    out = _call("Activate", query)
    return out is not None and "true" in out
