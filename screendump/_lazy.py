"""Defer heavy imports (cv2, numpy) until first attribute access.

Thin CLI clients that only talk to the warm ``visiond`` daemon never touch
OpenCV, so they skip ~0.5s of import time.
"""

from __future__ import annotations

import importlib


class _Proxy:
    def __init__(self, name: str):
        self.__dict__["_name"] = name

    def __getattr__(self, attr: str):
        mod = importlib.import_module(self.__dict__["_name"])
        self.__dict__.update(mod.__dict__)
        return getattr(mod, attr)


def lazy(name: str) -> _Proxy:
    return _Proxy(name)
