"""Offline accuracy + latency benchmark on synthetic scenes (no real screen).

Run:  uv run python -m locater.tests.bench_synthetic
"""

from __future__ import annotations

import random
import re
import time

from locater import match
from locater.tests import synth
from screendump import ocr


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _inside(pt, bbox, pad=6):
    x, y, w, h = bbox
    return x - pad <= pt[0] <= x + w + pad and y - pad <= pt[1] <= y + h + pad


def eval_scene(scene, n_queries=25, seed=1):
    rng = random.Random(seed)
    t = time.perf_counter()
    words = ocr.ocr_words(scene.image)
    ocr_s = time.perf_counter() - t

    # word recall: a GT word counts if an OCR word with the same text overlaps its centre
    found = 0
    for g in scene.words:
        cx, cy = g.bbox[0] + g.bbox[2] / 2, g.bbox[1] + g.bbox[3] / 2
        if any(_norm(w.text) == _norm(g.text) and _inside((cx, cy), (w.x, w.y, w.w, w.h), 4) for w in words):
            found += 1
    # duplicates (band overlap bug): same text at ~same place more than once
    seen, dups = set(), 0
    for w in words:
        k = (_norm(w.text), w.x // 6, w.y // 6)
        dups += k in seen
        seen.add(k)

    # locate accuracy: 2-word phrases from random lines
    hits = misses = wrong = 0
    q_s = []
    for line in rng.sample(scene.lines, min(n_queries, len(scene.lines))):
        if len(line) < 3:
            continue
        i = rng.randrange(len(line) - 1)
        a, b = line[i], line[i + 1]
        phrase = f"{a.text} {b.text}"
        x0, y0 = min(a.bbox[0], b.bbox[0]), min(a.bbox[1], b.bbox[1])
        x1 = max(a.bbox[0] + a.bbox[2], b.bbox[0] + b.bbox[2])
        y1 = max(a.bbox[1] + a.bbox[3], b.bbox[1] + b.bbox[3])
        t = time.perf_counter()
        m, _ = match.locate(scene.image, text=phrase, fuzzy=0.8, max_n=1)
        q_s.append(time.perf_counter() - t)
        if not m:
            misses += 1
        elif _inside(m[0].center, (x0, y0, x1 - x0, y1 - y0), 12):
            hits += 1
        else:
            wrong += 1  # clicked somewhere else: the dangerous case
    # absent queries must not match (false-positive clicks)
    fp = 0
    absent = ["quantum entanglement", "zebra crossing", "invoice payment due", "hello universe"]
    for q in absent:
        m, _ = match.locate(scene.image, text=q, fuzzy=0.8, max_n=1)
        fp += bool(m)
    return {
        "scene": scene.name, "words": len(scene.words), "ocr_s": ocr_s,
        "recall": found / max(1, len(scene.words)), "dups": dups,
        "q_hit": hits, "q_miss": misses, "q_wrong": wrong,
        "q_med_s": sorted(q_s)[len(q_s) // 2] if q_s else 0.0,
        "false_pos": fp, "n_absent": len(absent),
    }


def main():
    print(f"{'scene':14}{'words':>6}{'ocr s':>7}{'recall':>8}{'dups':>5}{'hit':>5}{'miss':>5}{'WRONG':>6}{'q med s':>8}{'FP':>4}")
    for name in synth.SCENES:
        r = eval_scene(synth.make_scene(name))
        print(f"{r['scene']:14}{r['words']:>6}{r['ocr_s']:>7.2f}{r['recall']:>8.2f}{r['dups']:>5}"
              f"{r['q_hit']:>5}{r['q_miss']:>5}{r['q_wrong']:>6}{r['q_med_s']:>8.2f}{r['false_pos']:>3}/{r['n_absent']}")


if __name__ == "__main__":
    main()
