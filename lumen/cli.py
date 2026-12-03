"""lumen key                     save your Gemini API key (once)
lumen run <youtube-url>       fetch + moments + words + curate + teach + exam pack + page
lumen run <url> --week "Week 5"   same, filed under that week on the homepage
lumen run <url> --no-teach    everything except Gemini (no API calls)
lumen batch <links.txt>       many videos, 3 at a time, with retries ('# Week 5' lines set the week)
lumen exam                    build missing exam packs for every taught lecture, refresh formula sheet
lumen teach <video-id>        (re)run just the teacher on an already-processed video
lumen local <video.mp4>       same as run, for a video file you already have
lumen sheet <video-id>        overview image of the whole video, to spot missed moments
lumen serve                   open the library at http://localhost:8000
"""

from __future__ import annotations

from .manifest import read_json, write_json

import argparse
import functools
import json
import http.server
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .align import attach_words
from .curate import curate
from .frames import extract_moments
from .h5p import is_h5p, lesson as h5p_lesson
from .library import add_lecture, build_home
from .manifest import Manifest
from .render import render
from .transcript import get_words, to_sentences

LIBRARY = Path.home() / "lumen-library"


def _teach_and_render(manifest: Manifest, lecture_dir: Path, do_teach: bool) -> Path:
    from .exam import build as build_exam
    from .teach import Teacher, load_key, load_lessons, teach

    lessons = None
    pack = None
    key = load_key() if do_teach else None
    if do_teach and not key:
        print("No Gemini key saved yet, skipping the teacher. Run `lumen key` once to add it.")
    if key:
        print("Teaching ...")
        teacher = Teacher(key)
        lessons = teach(manifest, lecture_dir, teacher)
        print(f"  lessons for {len(lessons['moments'])}/{len(manifest.moments)} moments"
              + (f" (model: {lessons['model']})" if lessons.get("model") else ""))
        if len(lessons["moments"]) == len(manifest.moments):
            pack = build_exam(manifest, lecture_dir, teacher, lessons)
    if lessons is None:
        lessons = load_lessons(manifest, lecture_dir)  # show whatever was taught before
    if pack is None and (lecture_dir / "exam.json").exists():
        pack = read_json(lecture_dir / "exam.json")
    qfile = lecture_dir / "canvas_questions.json"
    questions = read_json(qfile)
    page = render(manifest, lecture_dir, lessons, pack, questions)
    build_home(lecture_dir.parent)
    return page


def _process(video: Path, lecture_dir: Path, meta: dict, do_teach: bool) -> None:
    t0 = time.time()
    print(f"Finding moments in {video.name} ...")
    raw, duration, mask = extract_moments(video, lecture_dir)

    print("Getting the exact words ...")
    words, source = get_words(lecture_dir, video, meta.get("title", ""))
    sentences = to_sentences(words)
    attach_words(raw, words, sentences)
    print(f"  {len(words)} words, {len(sentences)} sentences, from {source}")

    print("Curating ...")
    moments = curate(raw, lecture_dir, mask)
    print(f"  {len(raw)} candidates -> {len(moments)} moments")

    manifest = Manifest(
        video_id=meta["id"], title=meta["title"], channel=meta.get("channel", ""),
        duration=meta.get("duration") or duration, source_url=meta.get("url", ""),
        moments=moments, transcript_source=source, sentences=sentences,
        people_mask=["".join("1" if v else "0" for v in row) for row in mask],
        raw_moment_count=len(raw),
    )
    manifest.save(lecture_dir / "manifest.json")
    if not (lecture_dir / "index.html").exists():  # a page right away; lessons get added after teaching
        render(manifest, lecture_dir)
    page = _teach_and_render(manifest, lecture_dir, do_teach)
    kinds = {k: sum(m.kind == k for m in moments) for k in ("visual", "sequence", "motion", "talk")}
    print(f"Done in {time.time() - t0:.0f}s: {len(moments)} moments {kinds}")
    print(f"Page: {page}")


def _video_id(url: str) -> str | None:
    m = re.search(r"(?:youtu\.be/|v=|shorts/|live/)([\w-]{11})", url)
    return m.group(1) if m else None


def _batch(path: Path, jobs: int, no_teach: bool) -> None:
    """Read the links file, then run the videos in parallel.

    # Week 1 - The Expanding Universe     <- week
    ## Expanding Space                    <- lesson
    https://youtu.be/xxxx Introduction    <- link, name after it (optional)
    Hubble Law                            <- or a name on its own line, used by the next link
    https://youtu.be/yyyy

    Each video runs as its own `lumen run` process with its own log, so one crash can't
    take the others down. Failures get one more try at the end."""
    todo, week, lesson, name = [], "", "", ""
    for line in path.read_text().splitlines():
        s = line.strip().strip("\ufeff")
        if not s:
            continue
        if s.startswith("##"):
            lesson, name = s.lstrip("#").strip(), ""
            continue
        if s.startswith("#"):
            week, lesson, name = s.lstrip("#").strip(), "", ""
            continue
        if is_h5p(s):  # a whole Canvas lesson: every video, named and in order
            try:
                title, items = h5p_lesson(s)
            except Exception as e:  # noqa: BLE001
                print(f"Couldn't read H5P lesson {s[:80]}: {e}")
                continue
            print(f"  {lesson or title}: {len(items)} videos")
            todo += [x | {"week": week, "lesson": lesson or title} for x in items]
            name = ""
            continue
        urls = [u for u in re.findall(r"https?://[^\s\"'<>]+", s)
                if _video_id(u) or "list=" in u]  # skips other links, like H5P's resizer script
        if not urls and Path(s).exists():
            urls = [s]
        if not urls:
            name = s  # a name line: belongs to the next link
            continue
        rest = re.sub(r"https?://\S+", "", s) if urls[0].startswith("http") else ""
        label = rest.strip(" -|:\t") or name
        name = ""
        for u in urls:
            if "list=" in u and "v=" not in u:  # a playlist: expand it
                import yt_dlp
                with yt_dlp.YoutubeDL({"quiet": True, "extract_flat": True}) as ydl:
                    info = ydl.extract_info(u, download=False)
                todo += [{"url": e["url"], "week": week, "lesson": lesson, "label": ""}
                         for e in info.get("entries", []) if e.get("url")]
            else:
                todo.append({"url": u, "week": week, "lesson": lesson, "label": label, "questions": []})
    if not todo:
        print("No links found in that file.")
        return
    for i, x in enumerate(todo):
        vid = _video_id(x["url"]) or (Path(x["url"]).stem if Path(x["url"]).exists() else None)
        if vid:
            add_lecture(LIBRARY, vid, x["week"], lesson=x["lesson"], label=x["label"], order=i)
            if x.get("questions"):  # Canvas's own check questions for this video
                (LIBRARY / vid).mkdir(exist_ok=True)
                write_json(LIBRARY / vid / "canvas_questions.json", x["questions"])
    build_home(LIBRARY)  # the homepage shows the full plan straight away

    logs = LIBRARY / "_logs"
    logs.mkdir(exist_ok=True)
    total = len(todo)
    print(f"{total} videos, {jobs} at a time. Logs: {logs}/")

    def one(x: dict) -> tuple[str, int, float, str]:
        url, wk = x["url"], x["week"]
        t0 = time.time()
        cmd = "local" if Path(url).exists() else "run"
        args = [sys.executable, "-c", "from lumen.cli import main; main()", cmd, url]
        if wk:
            args += ["--week", wk]
        if no_teach:
            args.append("--no-teach")
        log = logs / f"{_video_id(url) or Path(url).stem}.log"
        with open(log, "w") as f:
            code = subprocess.run(args, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT).returncode
        lines = [x for x in log.read_text(errors="ignore").splitlines() if x.strip()]
        title = url
        for x in lines:
            if x.startswith("Page: "):
                meta = Path(x[6:]).parent / "meta.json"
                title = (read_json(meta) or {}).get("title", title)
        return url, code, time.time() - t0, (lines[-1] if code and lines else title)

    failed, n = [], 0
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futs = [pool.submit(one, x) for x in todo]
        for fut in as_completed(futs):
            url, code, secs, info = fut.result()
            n += 1
            if code == 0:
                print(f"[{n}/{total}] done in {secs:.0f}s  {info}")
            else:
                print(f"[{n}/{total}] FAILED {url}  ({info[:120]})")
                failed.append(url)

    if failed:
        print(f"\nRetrying {len(failed)} failed video(s) one at a time ...")
        by_url = {x["url"]: x for x in todo}
        still = []
        for url in failed:
            url, code, secs, info = one(by_url[url])
            print(("  ok " if code == 0 else "  still failing ") + url)
            if code:
                still.append(url)
        failed = still
    build_home(LIBRARY)
    print(f"\nFinished: {total - len(failed)}/{total} done. Open http://localhost:8000/ (run `lumen serve`).")
    if failed:
        print("Still failing (check their logs, or just run `lumen batch` again later):")
        for url in failed:
            print("  " + url)


def main() -> None:
    p = argparse.ArgumentParser(prog="lumen")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("url")
    r.add_argument("--no-teach", action="store_true")
    r.add_argument("--week", default=None)
    l = sub.add_parser("local")
    l.add_argument("video", type=Path)
    l.add_argument("--no-teach", action="store_true")
    l.add_argument("--week", default=None)
    b = sub.add_parser("batch")
    b.add_argument("file", type=Path)
    b.add_argument("--jobs", type=int, default=3)
    b.add_argument("--no-teach", action="store_true")
    sub.add_parser("exam")
    t = sub.add_parser("teach")
    t.add_argument("video_id")
    sub.add_parser("key")
    s = sub.add_parser("serve")
    s.add_argument("--port", type=int, default=8000)
    sh = sub.add_parser("sheet", help="overview image of the whole video, to spot missed moments")
    sh.add_argument("video_id")
    args = p.parse_args()

    # yt-dlp needs deno on PATH; find it even if this shell hasn't picked it up yet
    deno_bin = Path.home() / ".deno" / "bin"
    if (deno_bin / "deno").exists() and str(deno_bin) not in os.environ.get("PATH", ""):
        os.environ["PATH"] = f"{deno_bin}:{os.environ.get('PATH', '')}"

    LIBRARY.mkdir(exist_ok=True)

    if args.cmd == "run":
        from .fetch import fetch
        lecture_dir, meta = fetch(args.url, LIBRARY)
        add_lecture(LIBRARY, meta["id"], args.week)
        _process(lecture_dir / "video.mp4", lecture_dir, meta, not args.no_teach)
    elif args.cmd == "local":
        vid = args.video.resolve()
        lecture_dir = LIBRARY / vid.stem
        lecture_dir.mkdir(exist_ok=True)
        link = lecture_dir / "video.mp4"
        if not link.exists():
            link.symlink_to(vid)  # so tools like `lumen sheet` find it like a downloaded one
        add_lecture(LIBRARY, vid.stem, args.week)
        _process(vid, lecture_dir, {"id": vid.stem, "title": vid.stem}, not args.no_teach)
    elif args.cmd == "batch":
        _batch(args.file, max(1, args.jobs), args.no_teach)
    elif args.cmd == "exam":
        from .library import load_course
        for x in load_course(LIBRARY):
            d = LIBRARY / x["id"]
            if (d / "manifest.json").exists():
                print(f"{x['id']}:")
                _teach_and_render(Manifest.load(d / "manifest.json"), d, True)
        print(f"Formula sheet: {LIBRARY / 'formulas.html'}")
    elif args.cmd == "teach":
        lecture_dir = LIBRARY / args.video_id
        manifest = Manifest.load(lecture_dir / "manifest.json")
        page = _teach_and_render(manifest, lecture_dir, True)
        print(f"Page: {page}")
    elif args.cmd == "key":
        from .teach import save_key
        save_key()
    elif args.cmd == "sheet":
        from .sheet import build_sheet
        out = build_sheet(LIBRARY / args.video_id)
        print(f"Sheet: {out}")
        print(f"Or open http://localhost:8000/{args.video_id}/sheet.jpg while 'lumen serve' runs")
    elif args.cmd == "serve":
        build_home(LIBRARY)
        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(LIBRARY))
        print(f"Library at http://localhost:{args.port}/  (Ctrl+C to stop)")
        http.server.ThreadingHTTPServer(("127.0.0.1", args.port), handler).serve_forever()
