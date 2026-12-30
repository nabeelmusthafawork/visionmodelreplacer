# visionmodelreplacer

**A local, vision-model-free stack for reading and controlling a Linux desktop.**
No cloud API, no GPU, no model weights. A screenshot becomes structured text
(windows, regions, elements, exact bounding boxes), and those boxes become real
clicks and keystrokes.

```
screen ──▶ capture ──▶ layout + OCR ──▶ text/JSON/ASCII ──▶ locater ──▶ input
             │                              │                    │
        grim / scrot /               windows, boxes,      ydotool / kbm
        gnome-screenshot            labels, spatial         (uinput)
```

Everything runs on CPU and stays on the machine. Measured on a 1080p GNOME
Wayland desktop: ~0.6–0.9 s for a full-screen dump, ~0.1–0.25 s for a
window-scoped or cached dump, ~13 ms for a click.

---

## 1. What is in the box

| Component | Command | Role |
|---|---|---|
| `screendump` | `screendump` | Screenshot → ASCII wireframe, text tree, or JSON with boxes and labels |
| `locater` | `locater` | Find one element by text / colour / shape / spatial relation, then click or type into it |
| `flow` | `flow` | Chained action engine: run several locate+act steps in one process, with retries and budgets |
| `visiond` | `visiond` | Background daemon that caches frames so repeated queries skip capture and OCR |
| `windowctl` (optional) | — | GNOME Shell extension for deterministic window focus on Wayland |

Python packages: `screendump/` (capture, layout, OCR, diff, daemon) and
`locater/` (match, spatial, action, flow).

---

## 2. Requirements

- **OS:** Linux. Wayland (GNOME tested) or X11.
- **Python:** 3.10 or newer.
- **Tesseract OCR:** required for any text query.
- **A screenshot tool:** at least one of `grim`, `gnome-screenshot`, `spectacle`,
  `scrot`, `maim`, ImageMagick `import`, or `xdg-desktop-portal`.
- **An input injector:** `kbm` (recommended) or `ydotool` + `ydotoold`.
- **Optional:** GNOME Shell, for the `windowctl` extension (reliable focus).

### System packages

Arch / CachyOS / Manjaro:

```bash
sudo pacman -S python-tesseract tesseract tesseract-data-eng grim \
               ydotool imagemagick
```

Ubuntu / Debian:

```bash
sudo apt install tesseract-ocr tesseract-ocr-eng grim ydotool imagemagick
```

Fedora:

```bash
sudo dnf install tesseract tesseract-langpack-eng grim ydotool ImageMagick
```

Input injection needs the uinput device to be writable. For `ydotool`:

```bash
sudo systemctl enable --now ydotool
```

`kbm` is used automatically when present at `~/.local/bin/kbm` (or on `PATH`);
it talks to uinput directly and needs `sudo -n` to be allowed for the helper.

---

## 3. Install

```bash
git clone https://github.com/nabeelmusthafawork/visionmodelreplacer.git
cd visionmodelreplacer

# recommended: uv
uv sync
source .venv/bin/activate        # or prefix every command with: uv run

# plain pip works too
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

Installed entry points: `screendump`, `locater`, `visiond`, `flow`, `desktop`.

`desktop` is the unified single-command CLI wrapper added in `litev4` (`0.2.0`), combining screen inspection, element lookup, window control, and chained `flow` actions.

### Verify the install

```bash
# 1. can it see the screen?
screendump -s --time | head -30

# 2. does OCR read real text?
screendump -s -j | jq '.elements[] | select(.text != "") | .text' | head

# 3. does input injection work? (move the cursor to 500,500)
locater -s --text "Search" --click -j
```

If step 1 fails, see **Troubleshooting → capture**.

---

## 4. Quick start

```bash
# Read the screen as an ASCII wireframe
screendump -s

# Read it as JSON: windows, regions, elements with pixel boxes
screendump -s -j > /tmp/ui.json

# Only one window (much faster)
screendump -s -j --window "Brave"

# Click something by label
locater -s --text "Sign in" --click

# Type into a field, then verify the screen changed
locater -s --text "Email" --type "me@example.com" --verify -j

# Find an input to the right of a label
locater -s --right-of "Password" --type "hunter2" --type-and-enter

# Start the cache daemon (drops repeat query latency to ~0.1–0.25 s)
visiond start --background
visiond status
```

---

## 5. `screendump` — perception

```
screendump [IMAGE] [-s] [-j] [--mode auto|targeted|fast|full] [--window ID_OR_NAME]
```

| Flag | Meaning |
|---|---|
| `-s`, `--screenshot` | Capture the screen instead of reading an image file |
| `-j`, `--json` | Structured JSON instead of the ASCII map |
| `--ascii` | Pure-ASCII box characters (no Unicode) |
| `--mode auto` | Default. Widget and window detection, then OCR |
| `--mode targeted` | OCR only detected interactive boxes (fastest) |
| `--mode fast` | 2× downsampled, single OCR pass (3–5× faster) |
| `--mode full` | Deep OCR, includes inverted passes for dark buttons |
| `--window ID_OR_NAME` | Scope to `W1`/`W2`… or a window title |
| `--click X Y`, `--double-click X Y` | Act before dumping |
| `--type TEXT`, `--key COMBO` | Type or send a key before dumping |
| `--button left\|right\|middle` | Mouse button for the action |
| `--settle MS` | Wait after the action before dumping (default 150) |
| `--verify` | Confirm the typed text actually rendered |
| `--psm`, `--min-conf` | Tesseract page-segmentation mode / confidence floor |
| `--tiny`, `--ultra` | Low-resource profiles (4× / 2× downsample, no OCR) |
| `--debug PREFIX` | Write `PREFIX.json` + annotated `PREFIX.png` |
| `--out FILE`, `--time` | Write output to a file / print elapsed time |

JSON shape (abridged):

```json
{
  "screen": {"width": 1920, "height": 1080},
  "windows": [
    {"id": "W1", "title": "Brave", "type": "window",
     "bbox": [0, 0, 1920, 1040], "elements": [ ... ]}
  ],
  "regions": [ ... ],
  "elements": [
    {"type": "button", "text": "Sign in", "bbox": [840, 512, 96, 32], "confidence": 88}
  ]
}
```

`bbox` is `[x, y, width, height]` in pixels. With `--window`, an extra
`"window"` object describes the crop, and all boxes are in screen coordinates.

---

## 6. `locater` — a single element, then act

```
locater [-s] [--region X1,Y1,X2,Y2] [--window ID_OR_NAME]
        (--text T | --color #RRGGBB | --shape circle|square|rect|triangle
         | --right-of T | --below T | --left-of T | --above T)
        [--click | --double-click | --type TEXT | --type-and-enter | --key COMBO]
```

| Flag | Meaning |
|---|---|
| `--text` | Fuzzy label match (default threshold 0.75, `--fuzzy`) |
| `--color HEX` + `--tol` | Colour match with per-channel tolerance (default 40) |
| `--shape` | Restrict blobs to a shape |
| `--right-of/--below/--left-of/--above` | Spatially constrained search around a label |
| `--scroll-until N` | Scroll up to N times while looking for the target |
| `--click`, `--double-click`, `--button` | Act on the best match |
| `--type`, `--type-and-enter`, `--key` | Send text or keys after matching |
| `--verify` | Confirm the action changed the screen |
| `--dump`, `--mode fast` | Print the post-action screen state |
| `--step '...'` | Run inline flow steps instead of a single locate |
| `-j`, `--json`, `--out`, `--debug`, `--time` | Output control |

`--region` is the biggest single speed-up: crop to the panel you care about
before OCR runs.

---

## 7. `flow` — chained actions

One process, many steps, shared frame cache. Steps are strings or JSON.

```bash
flow --step 'focus:brave' \
     --step 'click:text=New issue' \
     --step 'type:Reproduce bug,enter=true' \
     --step 'wait:text=Comment,timeout=5' \
     --step 'assert:text=Reproduce bug' \
     --summary
```

Supported actions: `nav`, `open`, `launch`, `focus`, `click`, `double_click`,
`right_click`, `middle_click`, `move`, `drag`, `scroll`, `type`, `key`,
`hotkey`, `wait`, `wait_change`, `assert`, `sleep`.

Step syntax:

| Form | Example |
|---|---|
| `act:value` | `nav:https://example.com`, `launch:code` |
| `act:key=value,key2=value2` | `click:text=Save,settle=0.3`, `type:hello,enter=true` |
| JSON list | `flow --json-flow steps.json` |

Useful flags: `--window W1` (default scope), `--budget 5.0` (wall clock per
command), `--max-steps 20`, `--compact` (one-line output), `--replan-context`
(tiny dump on failure), `--no-dump`, `--no-daemon`.

---

## 8. `visiond` — background cache

```bash
visiond start --background   # fork a daemon
visiond status               # running?
visiond ping                 # round-trip health check
visiond capabilities         # which backends it found
visiond stop                 # shut it down
visiond ensure               # start if not running
```

When the daemon is up, `screendump` and `locater` transparently query it over a
Unix socket, so a repeated dump reuses the last frame and re-OCRs only what
changed. The daemon is optional; every command works without it.

---

## 9. Environment variables

| Variable | Purpose |
|---|---|
| `VISIOND_SOCKET` | Override the daemon socket path |
| `SCREENDUMP_CAPTURE_CMD` | Replace the capture backend, e.g. `cp /tmp/frame.png {out}` — useful for tests and for headless CI |
| `SCREENDUMP_OCR_CLI` | Override the OCR command |
| `TESSERACT_BIN`, `TESSDATA_PREFIX` | Point at a specific tesseract binary or language data |
| `YDOTOOL_SOCKET`, `YDOTOOL_SCALE` | ydotool socket path and coordinate scale |
| `VMR_TINY`, `VMR_ULTRA` | Low-resource perception profiles (same as `--tiny` / `--ultra`) |

On Wayland, export the session environment before running from a script or
systemd unit, otherwise capture and input both fail:

```bash
export XDG_RUNTIME_DIR=/run/user/$(id -u)
export WAYLAND_DISPLAY=wayland-0
export DBUS_SESSION_BUS_ADDRESS=unix:path=$XDG_RUNTIME_DIR/bus
export XAUTHORITY=$(ls $XDG_RUNTIME_DIR/.mutter-Xwaylandauth.* 2>/dev/null | head -1)
```

---

## 10. Optional: GNOME window-control extension

`flow focus:<app>` needs a way to raise a window deterministically. On Wayland a
plain X11-style activate is refused, so this extension exposes the operation
GNOME allows.

```bash
./extension/install.sh
# log out and back in once, then:
flow --step 'focus:brave'
```

Installs to `~/.local/share/gnome-shell/extensions/windowctl@visionmodelreplacer`.
X11 sessions do not need it.

---

## 11. Recipes

```bash
# Open a URL in the running browser and read what loaded
flow --step 'nav:https://github.com' --step 'wait:text=Sign in,timeout=8' --summary

# Drive a native editor: command palette, then type
flow --step 'focus:code' --step 'key:ctrl+shift+p' \
     --step 'type:Format Document,enter=true' --summary

# Fill a login form by relative position, not absolute pixels
locater -s --below "Email" --type "me@example.com" --verify -j
locater -s --below "Password" --type-and-enter "hunter2" -j

# Click a toolbar button found by colour, when OCR cannot read it
locater -s --color "#FF7A00" --shape circle --click -j

# Assert the UI reached a state, fail loudly if not
flow --step 'assert:text=Payment successful' --budget 10 --summary
```

---

## 12. Performance notes

- **Scope before you search.** `--window` or `--region` cuts OCR work by 5–20×;
  the full-screen pass is dominated by tesseract, not by capture.
- **Use `--mode fast` for layout questions** ("where is the sidebar"), and
  `--mode full` only when small or low-contrast text matters.
- **Keep `visiond` running** during a multi-step task: repeated dumps reuse the
  cached frame and the diff engine tells the caller what actually changed.
- **Batch with `flow`** instead of separate CLI calls; process start-up and
  capture are paid once.

---

## 13. Troubleshooting

**`all screenshot tools failed` / `CaptureError`**
The session environment is missing. Export `XDG_RUNTIME_DIR`,
`WAYLAND_DISPLAY`, `DBUS_SESSION_BUS_ADDRESS`, and `XAUTHORITY` (see §9). Check
`visiond capabilities` to see which backend was detected. As a fallback, pass a
saved image and bypass capture entirely:

```bash
screendump shot.png -j
```

**Clicks land in the wrong place**
The injector is moving relatively, not absolutely. Verify the virtual device
advertises `EV_ABS`:

```bash
sudo libinput list-devices | grep -A3 -i ydotool
```

If it shows only `EV_KEY`/`EV_REL`, absolute moves are silently dropped. Install
`kbm` (`~/.local/bin/kbm`) so `action.click()` uses absolute pointing, or keep
`ydotoold` running and set `YDOTOOL_SCALE` to match the display scale.

**OCR misses text that is clearly on screen**
Raise the recall: lower `--min-conf`, try `--psm 7` for single lines or
`--psm 11` for sparse UI, or run `--mode full` so dark-on-dark buttons get an
inverted pass. Check the language pack is installed (`tesseract --list-langs`).

**`locater` finds the label but the wrong element**
Constrain it: add `--region`, or use `--right-of` / `--below`. Add `--max 1` to
return only the best match.

**Daemon returns stale data**
The cache is per-frame; after a big layout change restart it:

```bash
visiond stop && visiond start --background
```

**`focus:` does nothing on Wayland**
Install the extension (§10) and log out/in once, or act on the window that
already has focus.

---

## 14. Testing

```bash
uv run pytest -q                     # unit tests
locater/tests/bench_synthetic.py     # deterministic OCR/locate benchmark
```

Benchmarks run offline against saved frames, so they do not depend on the live
desktop.

---

## 15. Project layout

```
screendump/        capture, layout, OCR, diff, ASCII render, daemon
  capture.py       screenshot backends + fallbacks
  vision.py        window/region/widget detection
  ocr.py           tesseract wrapper, line grouping, inverted passes
  layout.py        region merging, text trees
  diff.py          dirty rectangles between frames
  daemon.py        visiond: frame cache over a Unix socket
locater/           matching and action
  match.py         text/colour/shape scoring
  spatial.py       right-of / below / left-of / above queries
  action.py        click, type, key, scroll, drag, launch, open_url
  flow.py          chained step executor
extension/         optional GNOME Shell window-control extension
```

---

## License

See the repository for license terms.
