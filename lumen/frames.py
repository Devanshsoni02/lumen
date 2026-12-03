"""The frame engine: turns ~20k raw frames into a few dozen meaningful moments.

How it works:
  1. ffmpeg streams small frames at SAMPLE_FPS (cheap, no full-res decoding work for us).
  2. Each frame is compared to the previous one with a *block* diff: the image is cut
     into a grid, and we count how many blocks changed. Codec noise smears across a
     block and averages out; a real slide change lights up whole blocks at once.
  3. A slide is only kept once the screen has *settled* (still for SETTLE_SECONDS),
     so we never save a half-faded transition.
  4. If the screen keeps changing for a while without settling, that's an animation:
     it becomes a "motion" moment with a start/middle/end frame.
  5. Frames dominated by a face are "talk" moments; back-to-back talk shots
     (camera cutting between two speakers) collapse into one.
  6. A slide that reappears later gets linked to its first appearance via pHash.

This module is deliberately self-contained so it can be rewritten in Rust later
with the same inputs/outputs.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2
import imagehash
import numpy as np
from PIL import Image

from .manifest import Moment

SAMPLE_FPS = 2            # frames per second we actually look at
SMALL_W = 320             # analysis width
GRID = (32, 18)           # block grid for diffs
PIXEL_THRESH = 25         # gray-level jump for a pixel to count as changed
BLOCK_PIXEL_FRAC = 0.01   # >1% of a block's pixels changed = block changed
MOVING_FRAC = 0.01        # >1% of blocks changed vs previous sample = still moving
NEW_FRAC = 0.01           # >1% of blocks changed vs last kept moment = new content
SETTLE_SECONDS = 1.0      # screen must hold still this long before we keep it
MOTION_MIN_SECONDS = 2.5  # continuous change this long = animation
FACE_AREA_FRAC = 0.025    # face covering >2.5% of frame = talking-head shot
REVISIT_HAMMING = 6       # pHash distance to call a slide "the same one again"
PRESENCE_FRAC = 0.25      # block changing in >25% of all samples = a person standing there
MASK_DILATE = 1           # grow the people mask by this many blocks for safety
NOISE_MULT = 3.0          # a real change must beat the video's calm-state wiggle by this much
DRIFT_SECONDS = 3.0       # lag used to measure slow drift (people shifting position)
LOCAL_WINDOW_SECONDS = 10.0  # memory for spots that keep changing (tickers, gestures)
LOCAL_MIN_HITS = 4          # changed in at least this many samples within the window = ignore it
LOCAL_MAX_FRAC = 0.30       # ...unless it's more than 30% of the watched area (= real animation)
CAPTION_STRIP = 0.18        # bottom share of the frame where captions/tickers live
GESTURE_REACH = 4           # blocks around the people where arms can wave


@dataclass
class _Sample:
    t: float
    gray: np.ndarray  # blurred small grayscale for diffing
    bgr: np.ndarray   # small color frame (for face detection / phash)


def _probe(video: Path) -> tuple[int, int, float]:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height:format=duration", "-of", "json", str(video)],
        capture_output=True, text=True, check=True, stdin=subprocess.DEVNULL,
    )
    data = json.loads(out.stdout)
    s = data["streams"][0]
    return int(s["width"]), int(s["height"]), float(data["format"]["duration"])


def _stream_samples(video: Path):
    w, h, duration = _probe(video)
    sh = int(round(SMALL_W * h / w / 2) * 2)
    proc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", str(video),
         "-vf", f"fps={SAMPLE_FPS},scale={SMALL_W}:{sh}",
         "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
        stdout=subprocess.PIPE,
        stdin=subprocess.DEVNULL,  # never let ffmpeg read the terminal (it ate batch links)
    )
    frame_bytes = SMALL_W * sh * 3
    i = 0
    while True:
        buf = proc.stdout.read(frame_bytes)
        if len(buf) < frame_bytes:
            break
        bgr = np.frombuffer(buf, np.uint8).reshape(sh, SMALL_W, 3)
        gray = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        yield _Sample(t=i / SAMPLE_FPS, gray=gray, bgr=bgr)
        i += 1
    proc.wait()
    return duration


def _block_changes(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Bool grid of blocks where a meaningful share of pixels really changed.
    Pixels must move by more than PIXEL_THRESH (codec noise doesn't), and a block
    counts if more than BLOCK_PIXEL_FRAC of its pixels did. Thin new text lines
    still light up the blocks they sit in, which a plain mean diff would miss."""
    changed = (cv2.absdiff(a, b) > PIXEL_THRESH).astype(np.float32)
    blocks = cv2.resize(changed, GRID, interpolation=cv2.INTER_AREA)  # per-block share
    return blocks > BLOCK_PIXEL_FRAC


def _changed_frac(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Share of *watched* blocks that changed. Masked blocks (people) are ignored."""
    ch = _block_changes(a, b)
    if mask is None or mask.all():
        return float(ch.mean())
    return float(ch[~mask].mean())


def _presence_mask(samples: list[_Sample]) -> np.ndarray:
    """Find the regions that fidget all video long (presenters standing in place)
    and mask them, so only the background/slides decide what's a new moment.
    Real background changes are brief bursts; people move in a steady drizzle."""
    if len(samples) < 3:
        return np.zeros((GRID[1], GRID[0]), bool)
    freq = np.mean([_block_changes(b.gray, a.gray) for a, b in zip(samples, samples[1:])], axis=0)
    mask = (freq > PRESENCE_FRAC).astype(np.uint8)
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=MASK_DILATE).astype(bool)
    # Standing people reach the floor: if a masked column already extends into the
    # lower part of the frame, mask it all the way down (legs, feet). A webcam bubble
    # in a top corner never reaches that low, so it doesn't get stretched.
    rows = mask.shape[0]
    for c in range(mask.shape[1]):
        hit = np.flatnonzero(mask[:, c])
        if hit.size and hit.max() >= rows * 0.6:
            mask[hit.min():, c] = True
    return mask


def _noise_floor(samples: list[_Sample], mask: np.ndarray, lag: int) -> float:
    """Typical change between samples `lag` apart. Median, because most of any
    lecture is "nothing new is happening", so this measures the calm-state wiggle."""
    if len(samples) <= lag:
        return 0.0
    vals = [_changed_frac(b.gray, a.gray, mask) for a, b in zip(samples, samples[lag:])]
    return float(np.median(vals))


def _save_mask_debug(samples: list[_Sample], mask: np.ndarray, out: Path) -> None:
    img = cv2.resize(samples[len(samples) // 2].bgr, (640, 360))
    overlay = img.copy()
    big = cv2.resize(mask.astype(np.uint8), (640, 360), interpolation=cv2.INTER_NEAREST).astype(bool)
    overlay[big] = (0, 0, 220)
    cv2.imwrite(str(out), cv2.addWeighted(img, 0.6, overlay, 0.4, 0))


_face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def _is_talk(bgr: np.ndarray) -> bool:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    faces = _face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(20, 20))
    if len(faces) == 0:
        return False
    area = max(fw * fh for (_, _, fw, fh) in faces)
    return area / (gray.shape[0] * gray.shape[1]) > FACE_AREA_FRAC


def _save_full_frame(cap: cv2.VideoCapture, t: float, out: Path) -> None:
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, frame = cap.read()
    if ok:
        cv2.imwrite(str(out), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])


def extract_moments(video: Path, out_dir: Path) -> tuple[list[Moment], float, np.ndarray]:
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    for old in frames_dir.glob("*.jpg"):
        old.unlink()

    settle_n = max(1, int(SETTLE_SECONDS * SAMPLE_FPS))
    motion_n = int(MOTION_MIN_SECONDS * SAMPLE_FPS)

    duration = _probe(video)[2]
    samples = list(_stream_samples(video))
    mask = _presence_mask(samples)
    if samples:
        _save_mask_debug(samples, mask, frames_dir / "_mask.jpg")
    print(f"  {len(samples)} samples, people mask covers {mask.mean():.0%} of the frame")

    # Self-calibrate: a static slide deck has ~0 calm-state wiggle and keeps the
    # sensitive defaults; a video with people moving in front gets tolerant ones.
    move_floor = _noise_floor(samples, mask, lag=1)
    drift_floor = _noise_floor(samples, mask, lag=int(DRIFT_SECONDS * SAMPLE_FPS))
    moving_thr = max(MOVING_FRAC, NOISE_MULT * move_floor)
    new_thr = max(NEW_FRAC, NOISE_MULT * drift_floor)
    print(f"  calm wiggle {move_floor:.1%}/{drift_floor:.1%} -> thresholds moving>{moving_thr:.1%} new>{new_thr:.1%}")

    # raw events: (kind, start, sample, [extra samples])
    events: list[tuple[str, float, _Sample, list[_Sample]]] = []
    prev: _Sample | None = None
    last_kept_gray: np.ndarray | None = None
    still_run: list[_Sample] = []
    motion_run: list[_Sample] = []

    # Local persistent change (a crawling caption, an arm that keeps gesturing in one
    # spot) gets masked on the fly. A *large* area changing continuously is a real
    # animation, so the dynamic mask is dropped if it would cover too much.
    from collections import deque
    recent: deque[np.ndarray] = deque(maxlen=max(2, int(LOCAL_WINDOW_SECONDS * SAMPLE_FPS)))
    watched = max(1, int((~mask).sum()))
    eff = mask
    # Only these zones may be ignored on the fly: the caption strip along the bottom,
    # and the area around the people (arms reaching out). A small animation in the
    # middle of the frame is real content and always stays watched.
    rows = mask.shape[0]
    may_ignore = np.zeros_like(mask)
    may_ignore[int(rows * (1 - CAPTION_STRIP)):, :] = True
    if mask.any():
        near = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=GESTURE_REACH)
        may_ignore |= near.astype(bool)

    for s in samples:
        moving = False
        if prev is not None:
            ch = _block_changes(s.gray, prev.gray)
            recent.append(ch & ~mask)
            # A spot that changed many separate times recently is a ticker/gesture.
            # A one-off change (new slide line) only hits once or twice, so it survives.
            dyn = (np.sum(recent, axis=0) >= LOCAL_MIN_HITS) & may_ignore
            eff = mask | dyn if dyn.sum() / watched <= LOCAL_MAX_FRAC else mask
            moving = float(ch[~eff].mean()) > moving_thr if (~eff).any() else False
        if moving:
            still_run = []
            motion_run.append(s)
        else:
            if len(motion_run) >= motion_n:
                run = motion_run
                # run[-1] is often the cut *out* of the animation (already showing the
                # next scene), so the animation's real last frame is run[-2].
                last = run[-2] if len(run) > 1 else run[-1]
                if _changed_frac(run[0].gray, s.gray, eff) <= new_thr:
                    # Settled on the same picture it started with: not an animation,
                    # just a hiccup (e.g. a ticker being learned right after a cut).
                    kind = "talk" if _is_talk(run[0].bgr) else "visual"
                    if last_kept_gray is None or _changed_frac(run[0].gray, last_kept_gray, eff) > new_thr:
                        events.append((kind, run[0].t, s, []))
                        last_kept_gray = s.gray
                elif not any(_is_talk(x.bgr) for x in (run[0], run[len(run) // 2], last)):
                    events.append(("motion", run[0].t, run[0], [run[len(run) // 2], last]))
                    last_kept_gray = last.gray
            motion_run = []
            still_run.append(s)
            if len(still_run) == settle_n:
                first = still_run[0]
                if last_kept_gray is None or _changed_frac(first.gray, last_kept_gray, eff) > new_thr:
                    kind = "talk" if _is_talk(first.bgr) else "visual"
                    events.append((kind, first.t, first, []))
                    last_kept_gray = first.gray
        prev = s

    # collapse back-to-back talk shots into one moment
    merged: list[tuple[str, float, _Sample, list[_Sample]]] = []
    for ev in events:
        if merged and ev[0] == "talk" and merged[-1][0] == "talk":
            continue
        merged.append(ev)

    cap = cv2.VideoCapture(str(video))
    moments: list[Moment] = []
    seen: list[tuple[imagehash.ImageHash, np.ndarray, str]] = []

    for idx, (kind, start, sample, extras) in enumerate(merged):
        mid = f"m{idx + 1:03d}"
        end = merged[idx + 1][1] if idx + 1 < len(merged) else duration
        img_rel = f"frames/{mid}.jpg"
        _save_full_frame(cap, start + 0.25, out_dir / img_rel)

        extra_rel = []
        for j, ex in enumerate(extras):
            rel = f"frames/{mid}_{j + 1}.jpg"
            _save_full_frame(cap, ex.t, out_dir / rel)
            extra_rel.append(rel)

        ph = imagehash.phash(Image.fromarray(cv2.cvtColor(sample.bgr, cv2.COLOR_BGR2RGB)))
        revisit = None
        if kind == "visual":
            # pHash is a quick filter, but it's too coarse to notice one added line,
            # so a revisit also has to pass the fine block diff.
            for old_hash, old_gray, old_id in seen:
                if ph - old_hash <= REVISIT_HAMMING and _changed_frac(sample.gray, old_gray, mask) <= new_thr:
                    revisit = old_id
                    break
            if revisit is None:
                seen.append((ph, sample.gray, mid))

        moments.append(Moment(
            id=mid, kind=kind, start=round(start, 2), end=round(end, 2),
            image=img_rel, extra_images=extra_rel, revisit_of=revisit, phash=str(ph),
        ))

    cap.release()
    return moments, duration, mask
