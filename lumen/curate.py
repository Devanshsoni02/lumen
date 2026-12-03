"""The curator: turns the frame engine's raw candidates into the moments a human
would actually want to see. Rule-based, free and instant. The frame engine is
tuned to over-collect (never miss anything); this step tidies up.

Rules, in order:
  1. Sequence  - 3+ short moments in a row that include animation are one
                 continuous thing (e.g. a simulation): shown as a filmstrip.
  2. Pose      - if almost all of the change between two stills sits right next
                 to the people, the picture didn't change, the people moved: merge.
                 (On a slide lecture nobody is masked, so two slides never merge.)
  3. Empty     - a moment whose background is basically blank is conversation.
  4. Blip      - a tiny moment with almost no words folds into the previous one.

Nothing is thrown away: every original id is kept in `merged_from`, every word
and sentence is carried over, and alternative frames are kept in `alt_images`.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .frames import GRID, _block_changes
from .manifest import Moment

SEQ_MIN_PARTS = 3
SEQ_MAX_SECONDS = 15.0     # each part of a sequence is shorter than this
SEQ_MAX_FRAMES = 8         # filmstrip length shown on the page
SEQ_SIMILAR = 0.85         # neighbouring parts must share a colour fingerprint this much
POSE_REACH = 2             # blocks around the people counted as "arm reach"
POSE_HUG = 0.97            # share of the change that must hug the people
POSE_MAX_FRAC = 0.08       # ...and the change must be small overall
POSE_FAR = 0.04            # or: <4% change beyond arm's reach = same picture
FAKE_ANIM = 0.05           # "animation" changing <5% beyond arm's reach = just people moving
EMPTY_LIT = 0.01           # <1% of background pixels lit up = blank background
CAPTION_ROWS = 0.17        # bottom share of the frame ignored by the blank check
BLIP_SECONDS = 2.5
BLIP_WORDS = 6


def _gray(lecture_dir: Path, rel: str) -> np.ndarray:
    img = cv2.imread(str(lecture_dir / rel))
    small = cv2.resize(img, (320, 180))
    return cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)


def _lit_fraction(gray: np.ndarray, mask: np.ndarray) -> float:
    """Share of background pixels clearly brighter than the typical background.
    Brightness, not edges, so a faint diffuse galaxy still counts as content.
    The bottom caption strip is skipped so a time counter alone doesn't count."""
    h, w = gray.shape
    px_mask = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    keep = ~px_mask
    keep[int(h * (1 - CAPTION_ROWS)):, :] = False
    if not keep.any():
        return 1.0
    vals = gray[keep].astype(np.float32)
    # either direction: light glow on dark sky, or dark text on a white slide
    return float((np.abs(vals - np.median(vals)) > 20).mean())


def _scene_sig(img_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Colour fingerprint of the background (people masked out)."""
    small = cv2.resize(img_bgr, (320, 180))
    px_mask = cv2.resize(mask.astype(np.uint8), (320, 180), interpolation=cv2.INTER_NEAREST)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1, 2], (1 - px_mask) * 255, [8, 4, 6], [0, 180, 0, 256, 0, 256])
    cv2.normalize(h, h)
    return h


def _merge(group: list[Moment], kind: str, image: str, extra: list[str], alt: list[str]) -> Moment:
    first = group[0]
    return Moment(
        id=first.id, kind=kind, start=first.start, end=group[-1].end,
        image=image, extra_images=extra, alt_images=alt,
        revisit_of=first.revisit_of if len(group) == 1 else None,
        phash=first.phash,
        text=" ".join(m.text for m in group if m.text),
        sentence_ids=[s for m in group for s in m.sentence_ids],
        merged_from=[i for m in group for i in (m.merged_from or [m.id])],
    )


def _pick_distinct(frames: list[str], grays: dict[str, np.ndarray], k: int) -> list[str]:
    """Keep the k frames that differ most from each other, in time order."""
    if len(frames) <= k:
        return frames
    chosen = [0, len(frames) - 1]
    while len(chosen) < k:
        best, best_d = None, -1.0
        for i in range(len(frames)):
            if i in chosen:
                continue
            d = min(_block_changes(grays[frames[i]], grays[frames[j]]).mean() for j in chosen)
            if d > best_d:
                best, best_d = i, d
        chosen.append(best)
    return [frames[i] for i in sorted(chosen)]


def curate(moments: list[Moment], lecture_dir: Path, mask: np.ndarray) -> list[Moment]:
    if not moments:
        return moments
    if mask is None or mask.shape != (GRID[1], GRID[0]):
        mask = np.zeros((GRID[1], GRID[0]), bool)

    all_imgs = {p for m in moments for p in [m.image, *m.extra_images]}
    grays = {p: _gray(lecture_dir, p) for p in all_imgs}
    dur = lambda m: m.end - m.start  # noqa: E731
    empty = {m.id: _lit_fraction(grays[m.image], mask) < EMPTY_LIT for m in moments}

    # Change measured only *well away* from the people (beyond arm's reach). With
    # people on screen this is what tells a real picture change from someone
    # walking or pointing. Without people it's just the whole frame.
    reach = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8),
                       iterations=POSE_REACH).astype(bool)
    far = ~reach if mask.any() else np.ones_like(mask)
    has_people = bool(mask.any()) and far.any()

    def far_change(a: str, b: str) -> float:
        return float(_block_changes(grays[a], grays[b])[far].mean())

    # 0. fake animations: "motion" where nothing changed away from the people is
    # really someone gesturing in front of a still picture
    if has_people:
        for m in moments:
            if m.kind != "motion":
                continue
            fr = [m.image, *m.extra_images]
            if max(far_change(fr[k], fr[k + 1]) for k in range(len(fr) - 1)) < FAKE_ANIM:
                m.kind = "visual"
                m.alt_images = m.alt_images + m.extra_images
                m.extra_images = []

    sigs = {m.id: _scene_sig(cv2.imread(str(lecture_dir / m.image)), mask) for m in moments}

    def related(a: Moment, b: Moment) -> bool:
        return cv2.compareHist(sigs[a.id], sigs[b.id], cv2.HISTCMP_CORREL) >= SEQ_SIMILAR

    # 1. sequences
    out: list[Moment] = []
    i = 0
    while i < len(moments):
        j = i
        while (j < len(moments) and dur(moments[j]) < SEQ_MAX_SECONDS and not empty[moments[j].id]
               and (j == i or related(moments[j - 1], moments[j]))):
            j += 1
        run = moments[i:j]
        if len(run) >= SEQ_MIN_PARTS and any(m.kind == "motion" for m in run):
            frames = [p for m in run for p in [m.image, *m.extra_images]]
            strip = _pick_distinct(frames, grays, SEQ_MAX_FRAMES)
            out.append(_merge(run, "sequence", strip[0], strip[1:], []))
            i = j
        else:
            out.append(moments[i])
            i += 1

    # 1b. back-to-back animations are one continuous animation
    joined: list[Moment] = []
    for m in out:
        if joined and m.kind == "motion" and joined[-1].kind == "motion":
            prev = joined[-1]
            frames = [prev.image, *prev.extra_images, m.image, *m.extra_images]
            strip = _pick_distinct(frames, grays, SEQ_MAX_FRAMES)
            joined[-1] = _merge([prev, m], "motion", strip[0], strip[1:], prev.alt_images + m.alt_images)
            continue
        joined.append(m)
    out = joined

    # 2. pose changes (same picture, people moved)
    near = reach & ~mask
    watched = max(1, int((~mask).sum()))
    merged: list[list[Moment]] = []
    for m in out:
        if merged and has_people and m.kind == "visual" and merged[-1][-1].kind == "visual":
            ch = _block_changes(grays[m.image], grays[merged[-1][-1].image]) & ~mask
            n = int(ch.sum())
            hug = (ch & near).sum() / n if n else 1.0
            same_far = far_change(m.image, merged[-1][-1].image) <= POSE_FAR
            if (hug >= POSE_HUG and n / watched <= POSE_MAX_FRAC) or same_far:
                merged[-1].append(m)
                continue
        merged.append([m])
    out = []
    for group in merged:
        if len(group) == 1:
            out.append(group[0])
            continue
        best = max(group, key=dur)  # the frame that stayed up longest
        alts = [g.image for g in group if g is not best]
        out.append(_merge(group, "visual", best.image, [], alts))

    # 3. blank background = conversation
    for m in out:
        if m.kind == "visual" and empty.get(m.id, False) and not m.merged_from:
            m.kind = "talk"

    # 4. blips
    final: list[Moment] = []
    for m in out:
        if final and dur(m) < BLIP_SECONDS and len(m.text.split()) < BLIP_WORDS:
            prev = final[-1]
            final[-1] = _merge([prev, m], prev.kind, prev.image, prev.extra_images,
                               prev.alt_images + [m.image])
            continue
        final.append(m)

    for n, m in enumerate(final, 1):
        if not m.merged_from:
            m.merged_from = [m.id]
        m.id = f"m{n:03d}"
    return final
