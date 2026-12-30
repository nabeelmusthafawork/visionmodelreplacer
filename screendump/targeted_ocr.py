"""Targeted / Lazy OCR: extracts text only from detected interactive boxes.

Instead of running full-screen OCR on 2M pixels (8-10s), targeted OCR:
1. Filters detected regions for text-bearing candidates (buttons, inputs, tabs, headings).
2. Stacks the cropped regions vertically into a single consolidated image strip.
3. Runs a single fast OCR pass on the small composite strip (~50-80ms).
4. Remaps the detected words and lines back to their original screen coordinates.
"""

from __future__ import annotations

import os

from screendump._lazy import lazy

cv2 = lazy("cv2")
np = lazy("numpy")

from screendump import ocr, vision


def extract_content_lines(
    bgr: np.ndarray,
    regions: list[vision.Region],
    min_conf: float = 20.0,
    psm: int = 11,
    deadline: float | None = None,
    scale: float = 1.1,
) -> list[ocr.Line]:
    """OCR the text content of the largest window/panel, not just its widgets.

    Targeted OCR only reads small interactive boxes, so a full-screen terminal
    or chat window returns nothing. This is the fallback for that case: pick
    the largest content region (or the whole frame) and read it.
    """
    img_h, img_w = bgr.shape[:2]
    best = None
    best_area = 0
    for r in regions:
        if r.kind not in ("window", "panel", "box"):
            continue
        if r.w < 120 or r.h < 60:
            continue
        area = r.w * r.h
        if area > best_area:
            best, best_area = r, area
    # A "largest region" that covers only a slice of the frame is usually a
    # mis-detected strip, not the content area. Reading the whole frame is the
    # honest fallback for a page whose cards the contour pass did not segment.
    if best is None or best_area < 0.35 * img_w * img_h:
        x0, y0, x1, y1 = 0, 0, img_w, img_h
    else:
        inset = 6
        x0 = max(0, best.x + inset)
        y0 = max(0, best.y + inset)
        x1 = min(img_w, best.right - inset)
        y1 = min(img_h, best.bottom - inset)
    if x1 - x0 < 40 or y1 - y0 < 20:
        return []

    crop = bgr[y0:y1, x0:x1]
    if scale != 1.0:
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    words = ocr.ocr_words(crop, psm=psm, min_conf=min_conf, deadline=deadline)
    if not words:
        return []
    inv = 1.0 / scale
    remapped = [
        ocr.Word(
            text=w.text,
            x=x0 + w.x * inv,
            y=y0 + w.y * inv,
            w=max(1, w.w * inv),
            h=max(1, w.h * inv),
            conf=w.conf,
        )
        for w in words
    ]
    from screendump import layout

    remapped = [w for w in remapped if layout._wordy(w.text)]
    splits = [r.x for r in regions if r.kind == "window" and r.x > 0]
    return ocr.group_lines(remapped, splits=splits)


def extract_targeted_lines(
    bgr: np.ndarray,
    regions: list[vision.Region],
    min_conf: float = 20.0,
    psm: int = 11,
    deadline: float | None = None,
) -> list[ocr.Line]:
    """Perform targeted OCR only within candidate bounding boxes."""
    img_h, img_w = bgr.shape[:2]

    # Filter regions that are candidates for containing labels/text
    candidates = [
        r for r in regions
        if r.kind in ("button", "input", "tab", "panel", "window", "box")
        and 10 <= r.h <= 300
        and 15 <= r.w <= 1400
    ]

    if not candidates:
        return []

    # Sort candidates top-to-bottom, then drop any box already covered by a
    # larger one: a button inside a panel would otherwise be OCR'd twice.
    candidates.sort(key=lambda r: (-r.w * r.h, r.y, r.x))
    kept: list[vision.Region] = []
    for r in candidates:
        if any(
            r.x >= k.x and r.y >= k.y and r.right <= k.right and r.bottom <= k.bottom
            for k in kept
        ):
            continue
        kept.append(r)
    candidates = sorted(kept, key=lambda r: (r.y, r.x))

    # Build stacked strip
    pad = 4
    strip_pad = 8
    crops: list[tuple[vision.Region, int, int, int, int]] = []
    total_h = 0
    max_w = 0
    max_composite_px = int(os.environ.get("VMR_MAX_COMPOSITE_PX", 900_000))

    for r in candidates:
        inset = 5 if r.w >= 30 and r.h >= 20 else 0
        x0 = max(0, r.x + inset)
        y0 = max(0, r.y + inset)
        x1 = min(img_w, r.right - inset)
        y1 = min(img_h, r.bottom - inset)
        w = x1 - x0
        h = y1 - y0
        if w < 10 or h < 8:
            continue
        if (total_h + h) * max(max_w, w) > max_composite_px:
            break
        crop = bgr[y0:y1, x0:x1]
        # Quick variance filter: skip solid flat color boxes with no text/edges
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        if cv2.Laplacian(gray, cv2.CV_64F).var() < 15.0:
            continue

        crops.append((r, x0, y0, w, h))
        total_h += h + strip_pad
        max_w = max(max_w, w)

    if not crops or total_h == 0 or max_w == 0:
        return []

    # Assemble stacked composite image
    composite = np.full((total_h, max_w, 3), 255, dtype=np.uint8)
    curr_y = 0
    crop_mappings: list[tuple[int, int, int, int, int]] = []  # (comp_y, orig_x0, orig_y0, w, h)

    for r, x0, y0, w, h in crops:
        composite[curr_y : curr_y + h, 0:w] = bgr[y0 : y0 + h, x0 : x0 + w]
        crop_mappings.append((curr_y, x0, y0, w, h))
        curr_y += h + strip_pad

    # Add border margin and upscale so Tesseract sees standard DPI glyphs.
    # Large composites get a smaller factor: 2x on a tall strip is the single
    # most expensive thing this function can do.
    margin = 30
    padded = cv2.copyMakeBorder(
        composite, margin, margin, margin, margin, cv2.BORDER_CONSTANT, value=(255, 255, 255)
    )
    composite_px = padded.shape[0] * padded.shape[1]
    scale = 2.0 if composite_px <= 300_000 else 1.2
    big = cv2.resize(padded, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    raw_words = ocr.ocr_words(big, psm=psm, min_conf=min_conf, deadline=deadline)
    if not raw_words:
        # Fallback segmentation modes often recover text on dense UI strips.
        for fallback_psm in (7, 11, 4):
            raw_words = ocr.ocr_words(
                big,
                psm=fallback_psm,
                min_conf=max(10.0, min_conf * 0.7),
                deadline=deadline,
            )
            if raw_words:
                break
    if not raw_words:
        return []

    # Remap words from composite space back to original screen space
    m2 = margin * scale
    inv = 1.0 / scale
    remapped_words: list[ocr.Word] = []
    for w in raw_words:
        comp_x = (w.x - m2) * inv
        comp_y = (w.y - m2) * inv
        word_w = max(1, w.w * inv)
        word_h = max(1, w.h * inv)

        # Find which crop contains this word
        for cy, orig_x0, orig_y0, cw, ch in crop_mappings:
            if cy - 4 <= comp_y < cy + ch + 8:
                local_y = comp_y - cy
                local_x = comp_x
                remapped_words.append(
                    ocr.Word(
                        text=w.text,
                        x=orig_x0 + local_x,
                        y=orig_y0 + local_y,
                        w=word_w,
                        h=word_h,
                        conf=w.conf,
                    )
                )
                break

    splits = [r.x for r in regions if r.kind == "window" and r.x > 0]
    from screendump import layout
    remapped_words = [w for w in remapped_words if layout._wordy(w.text)]
    return ocr.group_lines(remapped_words, splits=splits)
