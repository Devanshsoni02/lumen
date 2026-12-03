"""Download a YouTube video (720p is plenty for reading slides) plus its metadata."""

from __future__ import annotations

from .manifest import write_json

import json
import time
from pathlib import Path

import yt_dlp


def fetch(url: str, library: Path) -> tuple[Path, dict]:
    """Returns (lecture_dir, info). Skips the download if it's already there.
    YouTube throws random 403s, so every network step gets a few tries."""
    for tries in range(4):
        try:
            with yt_dlp.YoutubeDL({"quiet": True, "skip_download": True}) as ydl:
                info = ydl.extract_info(url, download=False)
            break
        except yt_dlp.utils.DownloadError:
            if tries == 3:
                raise
            print(f"  YouTube said no, retrying in {15 * (tries + 1)}s ...")
            time.sleep(15 * (tries + 1))

    lecture_dir = library / info["id"]
    lecture_dir.mkdir(parents=True, exist_ok=True)
    video_path = lecture_dir / "video.mp4"

    opts = {
        "format": "bv*[height<=720][ext=mp4]+ba[ext=m4a]/b[height<=720][ext=mp4]/b[height<=720]",
        "merge_output_format": "mp4",
        "outtmpl": str(lecture_dir / "video.%(ext)s"),
        "quiet": True,
        "noprogress": True,
        "retries": 10,
        "fragment_retries": 10,
    }
    for tries in range(4):
        if video_path.exists():
            break
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                ydl.download([url])
        except yt_dlp.utils.DownloadError:
            if tries == 3:
                raise
            print(f"  download blocked (403?), retrying in {20 * (tries + 1)}s ...")
            time.sleep(20 * (tries + 1))

    # Creator-uploaded captions only (not YouTube's auto ones). Free and accurate.
    checked = lecture_dir / ".subs_checked"
    if not checked.exists():
        sub_opts = {
            "skip_download": True,
            "writesubtitles": True,
            "writeautomaticsub": False,
            "subtitleslangs": ["en", "en-.*"],
            "subtitlesformat": "vtt",
            "outtmpl": str(lecture_dir / "subs.%(ext)s"),
            "quiet": True,
        }
        try:
            with yt_dlp.YoutubeDL(sub_opts) as ydl:
                ydl.download([url])
        except Exception as e:  # captions are a bonus, never a blocker
            print(f"  (no creator captions: {e})")
        checked.touch()
    has_subs = any(lecture_dir.glob("subs*.vtt"))
    print(f"  creator captions: {'yes, using them' if has_subs else 'none, will use Whisper'}")

    meta = {
        "id": info["id"],
        "title": info.get("title", info["id"]),
        "channel": info.get("channel") or info.get("uploader", ""),
        "duration": info.get("duration") or 0,
        "url": info.get("webpage_url", url),
    }
    write_json(lecture_dir / "meta.json", meta)
    return lecture_dir, meta
