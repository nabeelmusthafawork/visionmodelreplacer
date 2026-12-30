#!/usr/bin/env python3
"""Minimal unified desktop + CDP tool for visionmodelreplacer_litev4.

  desktop                      Inspect screen (wireframe; add --json for element tree)
  desktop --find "Submit"      Locate element on screen
  desktop --step "focus:App"   Act and automatically return updated screen
  desktop --tabs               List open browser tabs via CDP (127.0.0.1:9222)
  desktop --open "https://..." Open URL in browser via CDP
  desktop --eval "<js>"        Evaluate JS on active CDP tab (no screenshots)
  desktop --stdin              Read a JSON request payload from stdin
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from typing import Any

CDP_BASE = os.environ.get("DESKTOP_CDP_URL", "http://127.0.0.1:9222").rstrip("/")


def _resolve_tool(name: str) -> list[str]:
    sibling = os.path.join(os.path.dirname(sys.executable), name)
    if os.path.isfile(sibling) and os.access(sibling, os.X_OK):
        return [sibling]
    exe = shutil.which(name)
    if exe:
        return [exe]
    return [sys.executable, "-m", "locater.flow" if name == "flow" else name]


def _run_json(cmd: list[str], stdin_data: str | None = None) -> tuple[dict[str, Any], float]:
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, input=stdin_data, text=True, capture_output=True, check=False)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    out = proc.stdout.strip()
    if out:
        try:
            parsed = json.loads(out)
            if isinstance(parsed, dict):
                parsed.setdefault("ok", proc.returncode == 0)
                return parsed, elapsed_ms
            return {"ok": proc.returncode == 0, "data": parsed}, elapsed_ms
        except json.JSONDecodeError:
            return {"ok": proc.returncode == 0, "output": out}, elapsed_ms
    return {
        "ok": proc.returncode == 0,
        "returncode": proc.returncode,
        **({"stderr": proc.stderr.strip()} if proc.stderr.strip() else {}),
    }, elapsed_ms


def _screendump(as_json: bool) -> tuple[dict[str, Any], float]:
    cmd = _resolve_tool("screendump") + (["-j", "--mode", "auto"] if as_json else ["-s"])
    data, ms = _run_json(cmd)
    empty = (not data.get("output") and not data.get("elements") and not data.get("windows"))
    if data.get("ok") and empty:
        hint = " (Wayland session detected; use --tabs / --open / --eval for browsers)" if os.environ.get("WAYLAND_DISPLAY") else ""
        return {"ok": False, "error": f"empty_capture{hint}"}, ms
    return data, ms


def _locate(query: str) -> tuple[dict[str, Any], float]:
    return _run_json(_resolve_tool("locater") + [query, "--json"])


def _flow(steps: list[Any]) -> tuple[dict[str, Any], float]:
    cmd = _resolve_tool("flow")
    if steps and isinstance(steps[0], dict):
        return _run_json(cmd + ["--stdin", "--json"], stdin_data=json.dumps(steps))
    args: list[str] = []
    for step in steps:
        args.extend(["--step", str(step)])
    return _run_json(cmd + args + ["--json"])


def _cdp_tabs() -> tuple[dict[str, Any], float]:
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(f"{CDP_BASE}/json/list", timeout=3) as r:
            tabs = [
                {"id": t.get("id"), "title": t.get("title", ""), "url": t.get("url", "")}
                for t in json.loads(r.read().decode())
                if t.get("type") == "page"
            ]
        return {"ok": True, "tabs": tabs}, round((time.perf_counter() - t0) * 1000, 1)
    except Exception as exc:
        return {"ok": False, "error": f"cdp_unavailable: {exc}"}, round((time.perf_counter() - t0) * 1000, 1)


def _cdp_open(url: str) -> tuple[dict[str, Any], float]:
    t0 = time.perf_counter()
    try:
        req = urllib.request.Request(f"{CDP_BASE}/json/new?{urllib.parse.quote(url, safe=':/?=&')}", method="PUT")
        with urllib.request.urlopen(req, timeout=5) as r:
            t = json.loads(r.read().decode())
        return {"ok": True, "id": t.get("id"), "url": t.get("url")}, round((time.perf_counter() - t0) * 1000, 1)
    except Exception as exc:
        return {"ok": False, "error": f"cdp_open_failed: {exc}"}, round((time.perf_counter() - t0) * 1000, 1)


def _cdp_eval(expr: str) -> tuple[dict[str, Any], float]:
    """Minimal stdlib WebSocket CDP Runtime.evaluate on the first matching page tab."""
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(f"{CDP_BASE}/json/list", timeout=3) as r:
            pages = [t for t in json.loads(r.read().decode()) if t.get("type") == "page" and t.get("webSocketDebuggerUrl")]
        if not pages:
            return {"ok": False, "error": "no_cdp_tabs"}, round((time.perf_counter() - t0) * 1000, 1)
        ws_url = pages[0]["webSocketDebuggerUrl"]
        u = urllib.parse.urlparse(ws_url)
        key = base64.b64encode(os.urandom(16)).decode()
        with socket.create_connection((u.hostname, u.port or 80), timeout=5) as sock:
            path = u.path + (f"?{u.query}" if u.query else "")
            sock.sendall(
                f"GET {path} HTTP/1.1\r\nHost: {u.hostname}:{u.port or 80}\r\n"
                f"Upgrade: websocket\r\nConnection: Upgrade\r\n"
                f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n".encode()
            )
            hdr = b""
            while b"\r\n\r\n" not in hdr:
                hdr += sock.recv(4096)
            payload = json.dumps({"id": 1, "method": "Runtime.evaluate", "params": {"expression": expr, "returnByValue": True}}).encode()
            mask = os.urandom(4)
            frame = bytearray([0x81])
            n = len(payload)
            if n < 126:
                frame.append(0x80 | n)
            elif n < 65536:
                frame.append(0x80 | 126)
                frame.extend(struct.pack("!H", n))
            else:
                frame.append(0x80 | 127)
                frame.extend(struct.pack("!Q", n))
            frame.extend(mask)
            frame.extend(b ^ mask[i & 3] for i, b in enumerate(payload))
            sock.sendall(frame)

            buf = b""
            while True:
                buf += sock.recv(65536)
                if len(buf) < 2:
                    continue
                length = buf[1] & 0x7F
                off = 2
                if length == 126:
                    if len(buf) < 4:
                        continue
                    length = struct.unpack("!H", buf[2:4])[0]
                    off = 4
                elif length == 127:
                    if len(buf) < 10:
                        continue
                    length = struct.unpack("!Q", buf[2:10])[0]
                    off = 10
                if len(buf) >= off + length:
                    msg = json.loads(buf[off:off + length].decode())
                    break
        value = msg.get("result", {}).get("result", {}).get("value")
        return {"ok": True, "url": pages[0].get("url"), "value": value}, round((time.perf_counter() - t0) * 1000, 1)
    except Exception as exc:
        return {"ok": False, "error": f"cdp_eval_failed: {exc}"}, round((time.perf_counter() - t0) * 1000, 1)


def run_request(payload: dict[str, Any]) -> dict[str, Any]:
    t_total = time.perf_counter()
    as_json = bool(payload.get("json", False))
    find = payload.get("find")
    steps = payload.get("steps") or []
    result: dict[str, Any] = {"ok": True}
    timing: dict[str, float] = {}

    if payload.get("tabs"):
        result["cdp"], timing["tabs_ms"] = _cdp_tabs()
        result["ok"] = bool(result["cdp"].get("ok"))
    elif payload.get("open"):
        result["cdp"], timing["open_ms"] = _cdp_open(str(payload["open"]))
        result["ok"] = bool(result["cdp"].get("ok"))
    elif payload.get("eval"):
        result["cdp"], timing["eval_ms"] = _cdp_eval(str(payload["eval"]))
        result["ok"] = bool(result["cdp"].get("ok"))
    else:
        if find:
            result["locate"], timing["locate_ms"] = _locate(str(find))
            result["ok"] = result["ok"] and bool(result["locate"].get("ok"))
        if steps:
            result["flow"], timing["flow_ms"] = _flow(steps)
            result["ok"] = result["ok"] and bool(result["flow"].get("ok"))
        if not find:
            result["screen"], timing["screen_ms"] = _screendump(as_json)
            result["ok"] = result["ok"] and bool(result["screen"].get("ok"))

    timing["total_ms"] = round((time.perf_counter() - t_total) * 1000, 1)
    result["timing_ms"] = timing
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="desktop", description="Minimal unified desktop + CDP tool.")
    parser.add_argument("--json", action="store_true", help="Return JSON element tree instead of wireframe")
    parser.add_argument("--find", help="Locate text/element on screen")
    parser.add_argument("--step", action="append", default=[], help="Action step (repeatable; always returns screen)")
    parser.add_argument("--tabs", action="store_true", help="List open browser tabs via CDP")
    parser.add_argument("--open", help="Open URL in browser via CDP")
    parser.add_argument("--eval", help="Evaluate JS on active CDP tab (no screenshots)")
    parser.add_argument("--stdin", action="store_true", help="Read JSON payload from stdin")
    args = parser.parse_args(argv)

    payload = (
        json.loads(sys.stdin.read() or "{}")
        if args.stdin
        else {
            "json": args.json,
            "find": args.find,
            "steps": args.step,
            "tabs": args.tabs,
            "open": args.open,
            "eval": args.eval,
        }
    )

    result = run_request(payload)
    print(json.dumps(result, indent=2))
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
