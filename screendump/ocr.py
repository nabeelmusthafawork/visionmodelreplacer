"""OCR via the tesseract CLI (no python wrapper dependency needed)."""

from __future__ import annotations

import atexit
import csv
import hashlib
import ctypes
import ctypes.util
import io
import os
import shutil
import subprocess
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Iterable

from screendump._lazy import lazy

cv2 = lazy("cv2")
np = lazy("numpy")

TESSERACT_BIN = os.environ.get("TESSERACT_BIN") or shutil.which("tesseract")


@dataclass(frozen=True)
class Word:
    text: str
    x: int
    y: int
    w: int
    h: int
    conf: float

    @property
    def right(self) -> int:
        return self.x + self.w

    @property
    def bottom(self) -> int:
        return self.y + self.h


@dataclass(frozen=True)
class Line:
    """A logical text line: words merged by tesseract's block/par/line ids."""

    text: str
    x: int
    y: int
    w: int
    h: int
    conf: float
    words: tuple[Word, ...]

    @property
    def right(self) -> int:
        return self.x + self.w

    @property
    def bottom(self) -> int:
        return self.y + self.h

    @property
    def cx(self) -> float:
        return self.x + self.w / 2

    @property
    def cy(self) -> float:
        return self.y + self.h / 2


class TesseractError(RuntimeError):
    pass


def _tesseract_cmd(png_bytes: bytes, extra_args: Iterable[str]) -> bytes:
    if not TESSERACT_BIN:
        raise TesseractError(
            "tesseract binary not found; install it or set TESSERACT_BIN"
        )
    proc = subprocess.run(
        [TESSERACT_BIN, "stdin", "stdout", *extra_args],
        input=png_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if proc.returncode != 0:
        raise TesseractError(
            f"tesseract failed ({proc.returncode}): "
            + proc.stderr.decode("utf-8", "replace")[:500]
        )
    return proc.stdout


# One OpenMP thread per engine: we parallelise across image bands instead,
# which scales much better than tesseract's own threading.
os.environ.setdefault("OMP_THREAD_LIMIT", "1")


def _normalize_polarity(img: np.ndarray, tile: int = 48) -> np.ndarray:
    """Flip dark tiles to light so tesseract always reads dark-on-light.

    Screenshots mix polarities (light panel next to a dark terminal). Deciding
    once per image loses one half; deciding per tile keeps both.
    """
    h, w = img.shape[:2]
    if h < tile or w < tile:
        return 255 - img if float(img.mean()) < 128 else img
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    small = cv2.resize(gray, (max(1, w // tile), max(1, h // tile)), interpolation=cv2.INTER_AREA)
    mask = cv2.resize((small < 128).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    if not mask.any():
        return img
    if mask.all():
        return 255 - img
    return np.where(mask[..., None] == 1, 255 - img, img) if img.ndim == 3 else np.where(mask == 1, 255 - img, img)


class _NativeTesseract:
    """Warm in-process tesseract via libtesseract's C API (ctypes).

    Avoids the per-call cost of spawning the CLI and reloading the language
    model, and skips PNG encode/decode.
    """

    RIL_WORD = 3

    def __init__(self) -> None:
        path = ctypes.util.find_library("tesseract") or "libtesseract.so.5"
        lib = ctypes.CDLL(path)
        vp, ci, cp = ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p
        ip = ctypes.POINTER(ci)
        lib.TessBaseAPICreate.restype = vp
        lib.TessBaseAPIInit3.argtypes = [vp, cp, cp]
        lib.TessBaseAPIInit3.restype = ci
        lib.TessBaseAPISetPageSegMode.argtypes = [vp, ci]
        lib.TessBaseAPISetImage.argtypes = [vp, vp, ci, ci, ci, ci]
        lib.TessBaseAPIRecognize.argtypes = [vp, vp]
        lib.TessBaseAPIGetIterator.argtypes = [vp]
        lib.TessBaseAPIGetIterator.restype = vp
        lib.TessBaseAPIClear.argtypes = [vp]
        lib.TessResultIteratorGetPageIteratorConst.argtypes = [vp]
        lib.TessResultIteratorGetPageIteratorConst.restype = vp
        lib.TessResultIteratorGetUTF8Text.argtypes = [vp, ci]
        lib.TessResultIteratorGetUTF8Text.restype = vp
        lib.TessResultIteratorConfidence.argtypes = [vp, ci]
        lib.TessResultIteratorConfidence.restype = ctypes.c_float
        lib.TessResultIteratorNext.argtypes = [vp, ci]
        lib.TessResultIteratorNext.restype = ci
        lib.TessResultIteratorDelete.argtypes = [vp]
        lib.TessPageIteratorBoundingBox.argtypes = [vp, ci, ip, ip, ip, ip]
        lib.TessPageIteratorBoundingBox.restype = ci
        lib.TessDeleteText.argtypes = [vp]
        lib.TessBaseAPISetVariable.argtypes = [vp, cp, cp]
        lib.TessBaseAPIEnd.argtypes = [vp]
        lib.TessBaseAPIDelete.argtypes = [vp]
        self.lib = lib
        self.handle = lib.TessBaseAPICreate()
        prefix = os.environ.get("TESSDATA_PREFIX")
        if lib.TessBaseAPIInit3(
            self.handle, prefix.encode() if prefix else None, b"eng"
        ):
            raise TesseractError("libtesseract init failed")
        lib.TessBaseAPISetVariable(self.handle, b"debug_file", b"/dev/null")
        lib.TessBaseAPISetVariable(self.handle, b"user_defined_dpi", b"96")
        # We normalise polarity below; a second inverted pass doubles OCR time.
        lib.TessBaseAPISetVariable(self.handle, b"tessedit_do_invert", b"0")
        self.lock = threading.Lock()
        atexit.register(self.close)

    def close(self) -> None:
        if self.handle:
            self.lib.TessBaseAPIEnd(self.handle)
            self.lib.TessBaseAPIDelete(self.handle)
            self.handle = None

    def words(self, bgr, psm: int) -> list[tuple[str, float, int, int, int, int]]:
        # Normalise polarity per tile, not per image: a screenshot can mix a
        # light panel and a dark terminal. A single global flip (mean < 128)
        # loses every word in whichever half has the opposite polarity.
        if bgr.ndim == 2:
            src = _normalize_polarity(bgr)
            rgb = np.ascontiguousarray(cv2.cvtColor(src, cv2.COLOR_GRAY2RGB))
        else:
            src = _normalize_polarity(bgr)
            rgb = np.ascontiguousarray(cv2.cvtColor(src, cv2.COLOR_BGR2RGB))
        h, w = rgb.shape[:2]
        out = []
        lvl = self.RIL_WORD
        with self.lock:
            lib = self.lib
            lib.TessBaseAPISetPageSegMode(self.handle, psm)
            lib.TessBaseAPISetImage(self.handle, rgb.ctypes.data, w, h, 3, w * 3)
            lib.TessBaseAPIRecognize(self.handle, None)
            it = lib.TessBaseAPIGetIterator(self.handle)
            if it:
                pit = lib.TessResultIteratorGetPageIteratorConst(it)
                l, t, r, b = (ctypes.c_int() for _ in range(4))
                while True:
                    ptr = lib.TessResultIteratorGetUTF8Text(it, lvl)
                    if ptr:
                        text = ctypes.string_at(ptr).decode("utf-8", "replace")
                        lib.TessDeleteText(ptr)
                        conf = lib.TessResultIteratorConfidence(it, lvl)
                        lib.TessPageIteratorBoundingBox(
                            pit, lvl,
                            ctypes.byref(l), ctypes.byref(t),
                            ctypes.byref(r), ctypes.byref(b),
                        )
                        out.append(
                            (text, conf, l.value, t.value, r.value - l.value, b.value - t.value)
                        )
                    if not lib.TessResultIteratorNext(it, lvl):
                        break
                lib.TessResultIteratorDelete(it)
            lib.TessBaseAPIClear(self.handle)
        return out


_pool: list[_NativeTesseract] = []
_pool_lock = threading.Lock()
_native_failed = os.environ.get("SCREENDUMP_OCR_CLI") == "1"
_executor: ThreadPoolExecutor | None = None

# Unchanged bands (static panels while polling for a change) are not re-OCR'd.
_band_cache: OrderedDict = OrderedDict()
_cache_lock = threading.Lock()
_CACHE_SIZE = 64

_MAX_BANDS = max(1, min(int(os.environ.get("VMR_OCR_BANDS", os.cpu_count() or 1)), 4))
_BAND_OVERLAP = 40  # px shared between neighbouring bands so no word is cut
_MIN_BAND_PIXELS = 400_000  # smaller images are not worth splitting


def _get_native(index: int = 0) -> _NativeTesseract | None:
    """Engine ``index`` of the warm pool (created lazily), or None if unusable."""
    global _native_failed
    if _native_failed:
        return None
    with _pool_lock:
        try:
            while len(_pool) <= index:
                _pool.append(_NativeTesseract())
        except (OSError, TesseractError, AttributeError):
            _native_failed = True
            return None
    return _pool[index]


def _ensure_pool(n: int) -> None:
    """Create engines 0..n-1 concurrently (libtesseract init releases the GIL)."""
    global _native_failed
    with _pool_lock:
        missing = n - len(_pool)
    if missing <= 0 or _native_failed:
        return
    try:
        with ThreadPoolExecutor(missing) as ex:
            engines = list(ex.map(lambda _: _NativeTesseract(), range(missing)))
    except (OSError, TesseractError, AttributeError):
        _native_failed = True
        return
    with _pool_lock:
        _pool.extend(engines[: max(0, n - len(_pool))])


def _band_plan(h: int, w: int) -> list[tuple[int, int]]:
    """Core (non-overlapping) row ranges to OCR in parallel."""
    n = _MAX_BANDS if h * w >= _MIN_BAND_PIXELS and h >= 6 * _BAND_OVERLAP else 1
    return [(i * h // n, (i + 1) * h // n) for i in range(n)]


def _normalized_words(raw, min_conf: float, dy: int = 0) -> list[Word]:
    words = []
    for text, conf, x, y, w, h in raw:
        text = _normalize(text)
        if text and conf >= min_conf and w > 0 and h > 0:
            words.append(Word(text=text, x=x, y=y + dy, w=w, h=h, conf=float(conf)))
    return words


def ocr_word_batches(image, psm: int = 11, min_conf: float = 30.0, deadline=None):
    """Yield ``(band_index, words)`` as each parallel band finishes (any order).

    Words are in full-image coordinates; each word is reported by exactly one
    band (the one whose core range holds its vertical centre).  With a
    ``deadline`` (perf_counter value), bands that have not started yet are
    skipped and pending jobs are cancelled once it passes.
    """
    global _executor
    if isinstance(image, (bytes, bytearray)):
        image = cv2.imdecode(np.frombuffer(image, dtype="uint8"), cv2.IMREAD_COLOR)
    h, w = image.shape[:2]
    plan = _band_plan(h, w)
    _ensure_pool(len(plan))
    if _get_native(0) is None:
        yield 0, ocr_words(image, psm, min_conf)
        return

    def job(i: int):
        if deadline is not None and time.perf_counter() > deadline:
            return i, []
        c0, c1 = plan[i]
        top = max(0, c0 - _BAND_OVERLAP) if i > 0 else 0
        bottom = min(h, c1 + _BAND_OVERLAP) if i < len(plan) - 1 else h
        band = image[top:bottom]
        key = (psm, min_conf, top, c0, c1, band.shape, hashlib.blake2b(
            np.ascontiguousarray(band), digest_size=8).digest())
        with _cache_lock:
            hit = _band_cache.get(key)
            if hit is not None:
                _band_cache.move_to_end(key)
                return i, hit
        raw = _get_native(i).words(band, psm)
        words = [
            wd for wd in _normalized_words(raw, min_conf, dy=top)
            if c0 <= wd.y + wd.h / 2 < c1 or (i == 0 and wd.y + wd.h / 2 < c0)
            or (i == len(plan) - 1 and wd.y + wd.h / 2 >= c1)
        ]
        with _cache_lock:
            _band_cache[key] = words
            while len(_band_cache) > _CACHE_SIZE:
                _band_cache.popitem(last=False)
        return i, words

    if len(plan) == 1:
        yield job(0)
        return
    with _pool_lock:
        if _executor is None:
            _executor = ThreadPoolExecutor(_MAX_BANDS, thread_name_prefix="ocr")
    futures = [_executor.submit(job, i) for i in range(len(plan))]
    try:
        for fut in as_completed(futures):
            yield fut.result()
            if deadline is not None and time.perf_counter() > deadline:
                break
    finally:
        for fut in futures:
            fut.cancel()


def _normalize(text: str) -> str:
    """Clean tesseract artifacts: typographic quotes, stray bytes, spaces."""
    out = []
    for ch in text:
        if ch in "\u2018\u2019\u201a\u2032":
            ch = "'"
        elif ch in "\u201c\u201d\u201e\u2033":
            ch = '"'
        elif ch == "\u00a0":
            ch = " "
        if ch.isprintable() and (ch == " " or not ch.isspace()):
            out.append(ch)
    return " ".join("".join(out).split())


def _trim_memory() -> None:
    """Return freed tesseract/OpenCV arenas to the OS (glibc only, best effort)."""
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        return


def ocr_words(image, psm: int = 11, min_conf: float = 30.0, deadline: float | None = None) -> list[Word]:
    """Run tesseract with TSV output; return word-level results with geometry.

    ``image`` is a BGR ndarray (fast, in-process) or encoded PNG bytes.
    With ``deadline`` (perf_counter value), bands that have not started yet are
    skipped so a slow frame degrades to partial text instead of breaking the
    latency budget.
    """
    if _get_native(0) is not None:
        batches = sorted(
            ocr_word_batches(image, psm, min_conf, deadline=deadline), key=lambda b: b[0]
        )
        words = [wd for _, band_words in batches for wd in band_words]
        _trim_memory()
        return words

    if not isinstance(image, (bytes, bytearray)):
        image = cv2.imencode(".png", image)[1].tobytes()
    tsv = _tesseract_cmd(image, ["--psm", str(psm), "tsv"]).decode("utf-8", "replace")
    words: list[Word] = []
    for row in csv.DictReader(io.StringIO(tsv), delimiter="\t"):
        text = _normalize(row.get("text") or "")
        if not text:
            continue
        try:
            conf = float(row["conf"])
            x, y, w, h = (int(row[k]) for k in ("left", "top", "width", "height"))
        except (KeyError, ValueError):
            continue
        if conf < min_conf or w <= 0 or h <= 0:
            continue
        words.append(Word(text=text, x=x, y=y, w=w, h=h, conf=conf))
    return words


def group_lines(words: list[Word], splits: Iterable[int] | None = None) -> list[Line]:
    """Group word boxes into lines using tesseract's block/par/line grouping.

    Words arrive in reading order from tesseract; consecutive words that
    belong to the same line (overlap in y, reasonable x gap, and not crossing
    window splits) are merged.
    """
    if not words:
        return []
    split_set = tuple(splits) if splits else ()
    lines: list[Line] = []
    current: list[Word] = [words[0]]
    prev = words[0]

    def flush() -> None:
        if not current:
            return
        x = min(w.x for w in current)
        y = min(w.y for w in current)
        right = max(w.right for w in current)
        bottom = max(w.bottom for w in current)
        conf = sum(w.conf for w in current) / len(current)
        text = " ".join(w.text for w in current)
        lines.append(
            Line(
                text=text,
                x=x,
                y=y,
                w=right - x,
                h=bottom - y,
                conf=conf,
                words=tuple(current),
            )
        )

    for word in words[1:]:
        y_overlap = min(prev.bottom, word.bottom) - max(prev.y, word.y)
        max_gap = max(32, int(2.5 * max(prev.h, word.h)))
        x_gap = word.x - prev.right
        crosses_split = any(prev.right <= s <= word.x for s in split_set)
        same_line = (
            y_overlap >= 0.3 * min(prev.h, word.h)
            and abs(word.y - prev.y) <= 0.6 * max(prev.h, word.h)
            and 0 <= x_gap <= max_gap
            and not crosses_split
        )
        if same_line:
            current.append(word)
        else:
            flush()
            current = [word]
        prev = word
    flush()
    return lines


def ocr_lines(png_bytes, psm: int = 11, min_conf: float = 30.0) -> list[Line]:
    return group_lines(ocr_words(png_bytes, psm=psm, min_conf=min_conf))