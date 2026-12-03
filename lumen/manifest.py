"""The manifest is the product. Everything else (the web page, markdown exports,
later AI passes) is just a view of this file, so it should always be the single
source of truth for a lecture."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

SCHEMA_VERSION = 3


def read_json(path: Path, default=None):
    """A missing or half-written file just counts as missing."""
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, ValueError):
        return default


def write_json(path: Path, data, indent: int | None = 2) -> None:
    """Write to a temp file then swap it in, so a crash never leaves a half-written file."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=indent, ensure_ascii=False))
    os.replace(tmp, path)


@dataclass
class Moment:
    id: str
    kind: str  # "visual" (stable slide/board), "motion" (animation), "talk" (people talking)
    start: float
    end: float
    image: str  # path relative to the lecture folder
    extra_images: list[str] = field(default_factory=list)  # motion moments keep a few frames
    revisit_of: str | None = None  # set when an earlier slide comes back on screen
    phash: str | None = None
    text: str = ""  # exact words spoken while this moment is on screen
    sentence_ids: list[str] = field(default_factory=list)  # sentences that start here
    alt_images: list[str] = field(default_factory=list)  # other frames of the same picture
    merged_from: list[str] = field(default_factory=list)  # raw candidate ids this came from


@dataclass
class Manifest:
    video_id: str
    title: str
    channel: str
    duration: float
    source_url: str
    moments: list[Moment] = field(default_factory=list)
    transcript_source: str = ""
    sentences: list[dict] = field(default_factory=list)  # {id, start, end, text}
    people_mask: list[str] = field(default_factory=list)  # grid rows of 0/1, 1 = person
    raw_moment_count: int = 0  # candidates the frame engine found before curating
    schema_version: int = SCHEMA_VERSION

    def save(self, path: Path) -> None:
        write_json(path, asdict(self))

    @classmethod
    def load(cls, path: Path) -> "Manifest":
        data = json.loads(path.read_text())
        moments = [Moment(**m) for m in data.pop("moments", [])]
        return cls(moments=moments, **data)
