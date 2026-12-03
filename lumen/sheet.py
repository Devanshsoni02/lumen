"""Audit view: one frame every few seconds across the whole video, with the
moment each one belongs to. The lesson page only shows what was kept; this
shows what was *there*, so missed changes become visible at a glance.

Each tile is labelled with its timestamp and moment id. A thick coloured bar on
top changes colour whenever a new moment starts.
"""

from __future__ import annotations

from bisect import bisect_right
from pathlib import Path

import cv2
import numpy as np

from .manifest import Manifest

TILE_W, TILE_H = 240, 135
COLS = 6
MAX_TILES = 72

PALETTE = [(183, 74, 83), (86, 158, 29), (165, 95, 24), (55, 138, 221), (122, 75, 216),
           (48, 117, 186), (153, 53, 86), (15, 110, 86)]


def build_sheet(lecture_dir: Path) -> Path:
    manifest = Manifest.load(lecture_dir / "manifest.json")
    video = lecture_dir / "video.mp4"
    cap = cv2.VideoCapture(str(video))
    duration = manifest.duration or cap.get(cv2.CAP_PROP_FRAME_COUNT) / max(1, cap.get(cv2.CAP_PROP_FPS))

    step = max(5.0, duration / MAX_TILES)
    times = list(np.arange(1.0, duration, step))
    starts = [m.start for m in manifest.moments]

    tiles = []
    for t in times:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, frame = cap.read()
        tile = cv2.resize(frame, (TILE_W, TILE_H)) if ok else np.zeros((TILE_H, TILE_W, 3), np.uint8)
        idx = max(0, bisect_right(starts, t) - 1)
        m = manifest.moments[idx] if manifest.moments else None
        color = PALETTE[idx % len(PALETTE)]
        cv2.rectangle(tile, (0, 0), (TILE_W, 7), color, -1)
        mm, ss = divmod(int(t), 60)
        label = f"{mm}:{ss:02d}  {m.id if m else '-'} {m.kind if m else ''}"
        cv2.rectangle(tile, (0, TILE_H - 20), (TILE_W, TILE_H), (0, 0, 0), -1)
        cv2.putText(tile, label, (5, TILE_H - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
        tiles.append(tile)
    cap.release()

    while len(tiles) % COLS:
        tiles.append(np.full((TILE_H, TILE_W, 3), 30, np.uint8))
    rows = [np.hstack(tiles[i:i + COLS]) for i in range(0, len(tiles), COLS)]
    out = lecture_dir / "sheet.jpg"
    cv2.imwrite(str(out), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 78])
    return out
