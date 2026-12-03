"""The teacher pass: turns each moment into an expert explanation.

Two stages per lecture:
  1. Outline  - one text-only call over the whole transcript: the video's level,
                a short summary, and a title + role for every moment.
  2. Moments  - one call per moment, with its actual frames, for the explanation.

Rules baked into the prompts:
  - Stay faithful to the lecture. Anything the model adds (examples, extra
    background) goes in separate, clearly labelled fields.
  - Explain at the level of the student profile, not above or below it.
  - Report which transcript sentences each explanation covers (for the coverage
    ledger later).

Everything is cached in teach/, keyed by a hash of the inputs, so a moment is
only ever taught once unless its content changes.
"""

from __future__ import annotations

from .manifest import Manifest, read_json, write_json

import hashlib
import json
import os
import re
import time
from pathlib import Path

import cv2

from .manifest import Manifest

KEY_FILE = Path.home() / ".config" / "lumen" / "gemini_key"
PROFILE_FILE = Path.home() / ".config" / "lumen" / "profile.txt"

# Tried in order; the first one that exists for this key is used. Override with
# LUMEN_MODEL=<model-id> if Google renames things.
MODELS = [m for m in [os.environ.get("LUMEN_MODEL")] if m] + [
    "gemini-3.8-flash",               # newest, named by Google's own 404s in Oct 2026
    "gemini-3-flash-preview",         # confirmed working on Devansh's key
    "gemini-3.5-flash-lite",          # lighter; each model has its own daily allowance
    "gemini-3.1-flash-lite-preview",
]
MIN_GAP_SECONDS = 4.0       # spacing between calls, to stay inside free-tier per-minute limits
MAX_RETRIES = 6
CALL_TIMEOUT_SECONDS = 240  # a big moment can take a thinking model 1-2 min; past 4 min, retry
WHOLE_VIDEO_TIMEOUT = 420   # the one-call-per-video mode writes everything at once
WHOLE_VIDEO_MAX_IMAGES = 16
MAX_OUTPUT_TOKENS = 65536   # long lectures need a lot of room for one-request lessons
MAX_IMAGES_PER_MOMENT = 4
IMAGE_WIDTH = 960

DEFAULT_PROFILE = (
    "First-year university student taking ASTR1001 (introductory astrophysics). "
    "Comfortable with high-school physics and basic calculus. Studying a CS degree. "
    "Has watched these lectures once before and is using the lessons to study for the exam, "
    "so clarity and complete coverage matter more than entertainment."
)


class QuotaExhausted(Exception):
    pass


class Truncated(Exception):
    """The model ran out of output room mid-reply. Retrying the same request is pointless."""


def save_key() -> None:
    import getpass
    key = getpass.getpass("Paste your Gemini API key (input hidden): ").strip()
    if not key:
        print("No key entered, nothing saved.")
        return
    KEY_FILE.parent.mkdir(parents=True, exist_ok=True)
    KEY_FILE.write_text(key)
    KEY_FILE.chmod(0o600)
    print(f"Saved to {KEY_FILE} (only your user can read it).")


def load_key() -> str | None:
    if os.environ.get("GEMINI_API_KEY"):
        return os.environ["GEMINI_API_KEY"].strip()
    if KEY_FILE.exists():
        return KEY_FILE.read_text().strip() or None
    return None


def load_profile() -> str:
    if PROFILE_FILE.exists() and PROFILE_FILE.read_text().strip():
        return PROFILE_FILE.read_text().strip()
    return DEFAULT_PROFILE


# ---------------------------------------------------------------- model client

class Teacher:
    def __init__(self, key: str, client=None):
        if client is None:
            from google import genai
            client = genai.Client(api_key=key)
        self.client = client
        self.model: str | None = None
        self.dead: set[str] = set()  # models that don't exist or are out of quota today
        self._last_call = 0.0

    def _call(self, model: str, contents: list, schema_hint: str, timeout: int | None = None):
        """One request, with a live elapsed-time counter so a slow reply never looks like a hang."""
        limit = timeout or CALL_TIMEOUT_SECONDS
        import threading
        from google.genai import types
        wait = MIN_GAP_SECONDS - (time.time() - self._last_call)
        if wait > 0:
            time.sleep(wait)
        self._last_call = time.time()

        box: dict = {}

        def work():
            try:
                box["resp"] = self.client.models.generate_content(
                    model=model,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0.4,
                        system_instruction=schema_hint,
                        max_output_tokens=MAX_OUTPUT_TOKENS,
                        http_options=types.HttpOptions(timeout=limit * 1000),
                    ),
                )
            except Exception as e:  # noqa: BLE001 - re-raised below in the main thread
                box["err"] = e

        t0 = time.time()
        th = threading.Thread(target=work, daemon=True)
        th.start()
        while th.is_alive():
            th.join(1.0)
            el = time.time() - t0
            if el >= 3:
                print(f"\r    waiting for {model} ... {el:.0f}s ", end="", flush=True)
            if el > limit + 15:
                print()
                raise TimeoutError(f"{model} took longer than {limit}s")
        if time.time() - t0 >= 3:
            print(f"\r    {model} answered in {time.time() - t0:.0f}s      ")
        if "err" in box:
            raise box["err"]
        resp = box["resp"]
        try:
            reason = str(resp.candidates[0].finish_reason or "")
        except (AttributeError, IndexError, TypeError):
            reason = ""
        if "MAX_TOKENS" in reason:
            raise Truncated(f"{model} ran out of room mid-reply")
        return resp

    def _drop(self, model: str, why: str, err: Exception) -> None:
        self.dead.add(model)
        detail = re.sub(r"\s+", " ", str(err))[:160]
        print(f"\n    skipping {model}: {why}  [{detail}]")

    def ask(self, contents: list, system: str, timeout: int | None = None,
            max_bad_replies: int = 3) -> dict:
        # Current model first, then the others: each model has its own free daily
        # quota, so when one runs out we hop to the next before giving up.
        candidates = [m for m in MODELS if m not in self.dead]
        if self.model in candidates:
            candidates.remove(self.model)
            candidates.insert(0, self.model)
        last_err = None
        bad_replies = 0
        for model in candidates:
            delay = 10.0
            bad_here = 0
            for _attempt in range(MAX_RETRIES):
                try:
                    resp = self._call(model, contents, system, timeout)
                    parsed = _parse_json(resp.text)
                    if model != self.model:
                        if self.model:
                            print(f"    switched to {model}")
                        self.model = model
                    return parsed
                except Truncated:
                    raise  # caller splits the job into smaller pieces
                except ValueError as e:  # broken JSON: one retry here, then another model
                    last_err = e
                    bad_here += 1
                    bad_replies += 1
                    if bad_replies >= max_bad_replies:
                        raise RuntimeError(f"model kept returning unusable replies: {e}") from e
                    if bad_here >= 2:
                        break
                    continue
                except Exception as e:  # noqa: BLE001 - SDK raises several types
                    code = getattr(e, "code", None)
                    last_err = e
                    if isinstance(e, TimeoutError) or "timeout" in type(e).__name__.lower():
                        print(f"    timed out, retrying ...")
                        continue
                    if code == 404 or code == 400 and "model" in str(e).lower():
                        self._drop(model, "not available for this key", e)
                        break
                    if code == 403:
                        self._drop(model, "no permission (key or project problem)", e)
                        break
                    if code == 429:
                        msg = str(e)
                        if re.search(r"per\s?day|PerDay", msg, re.I) or "limit: 0" in msg:
                            self._drop(model, "out of today's free quota", e)
                            break
                        print(f"    rate limited, waiting {delay:.0f}s ...")
                        time.sleep(delay)
                        delay = min(delay * 2, 120)
                        continue
                    if code and 500 <= code < 600:
                        time.sleep(delay)
                        delay = min(delay * 2, 120)
                        continue
                    raise
        if all(m in self.dead for m in MODELS):
            raise QuotaExhausted(str(last_err))
        raise RuntimeError(f"No Gemini model worked. Last error: {last_err}")


def _parse_json(text: str) -> dict:
    t = text.strip()
    if t.startswith("```"):
        t = t.strip("`")
        t = t[t.find("{"):]
    try:
        return json.loads(t)
    except json.JSONDecodeError as e:
        raise ValueError(f"bad JSON from model: {e}") from e


def _image_part(path: Path):
    from google.genai import types
    img = cv2.imread(str(path))
    h, w = img.shape[:2]
    if w > IMAGE_WIDTH:
        img = cv2.resize(img, (IMAGE_WIDTH, int(h * IMAGE_WIDTH / w)))
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return types.Part.from_bytes(data=buf.tobytes(), mime_type="image/jpeg")


# ---------------------------------------------------------------- prompts

OUTLINE_SYSTEM = """You are an expert university lecturer preparing study material from a recorded lecture.
You will get the full transcript of one lecture video, split into numbered "moments" (what was on screen while those words were said).
Reply with JSON only, exactly this shape:
{
  "level": "who this video is pitched at, in one sentence",
  "hook": "one punchy line on why this video is worth your time",
  "summary": "3-5 sentences: what this video teaches and why it matters",
  "key_ideas": ["the 3-7 ideas a student must walk away with, one short sentence each"],
  "prerequisites": ["concepts the video assumes you already know"],
  "moments": [{"id": "m001", "title": "short catchy heading (max 8 words)", "role": "one sentence: what this part does in the lecture"}],
  "memory_map": {
    "nodes": [{"id": "n1", "label": "concept, max 5 words", "kind": "core | detail | number | example"}],
    "edges": [{"from": "n1", "to": "n2", "label": "relationship, max 4 words"}]
  }
}
Every moment id you are given must appear exactly once in "moments", in order.
memory_map: 6-14 nodes, a revision map tying the whole lecture together. One "core" node (the lecture's main idea) at the centre; "number" nodes for key figures and values the lecturers gave. Every node must connect to at least one other.
Be faithful to the lecture. Do not invent claims the lecturers did not make."""

MOMENT_SYSTEM = """You are the student's favourite tutor: an astrophysics expert who explains like a smart friend, not a textbook.
You turn one part of a recorded lecture into a lesson that is faster and more fun to read than watching, while missing NOTHING the lecturers said or showed.

You get: the student's profile, the lecture outline, this part's exact transcript (sentences tagged with ids like [s0012]), and the frames shown on screen.

Reply with JSON only, exactly this shape:
{
  "gist": "ONE punchy line, the thing you'd text a friend about this part",
  "bullets": ["3-6 short, sharp facts from this part; the skim layer"],
  "story": "2-5 short sentences in a warm, vivid, conversational voice: the 'aha' of this part, with an analogy if one fits",
  "on_screen": "what the frames show and what to notice in them (1-2 sentences)",
  "full": "the COMPLETE lesson for this part: every point, number, caveat and aside the lecturers made, explained clearly",
  "derivation": null,
  "diagram": null,
  "equations": [{"latex": "LaTeX without dollar signs", "meaning": "what it says in words"}],
  "example": "a worked example or analogy that helps, or empty string",
  "added_context": "background you add that the lecturers did NOT say, or empty string",
  "covers": ["s0012", "s0013"]
}

"derivation": when the lecturers derive, estimate or calculate something (even roughly, even with words like "so roughly" or "do the maths"), replace null with:
{
  "goal": "what we're trying to find, in plain words",
  "symbols": [{"symbol": "LaTeX", "meaning": "what it is", "units": "SI units or empty"}],
  "viewBox": "0 0 480 300",
  "steps": [{"say": "plain-words explanation of this step", "latex": "the maths for this step, LaTeX, or empty", "new": ["LaTeX of symbols introduced in THIS step"], "svg": "SVG elements this step ADDS to the diagram, or empty"}],
  "result": "final result in LaTeX",
  "sanity": "one line: does the answer make sense (size, units, limits)?"
}
Derivation rules: each step adds exactly ONE new idea. Never skip algebra a first-year would need. Define every symbol the first time it appears (in "new" and in "symbols"). If the lecture shows or implies a diagram, build it step by step: each step's "svg" adds only what that step introduces (a mass, then a radius line, then a force arrow...), so the picture grows with the maths, like a teacher drawing on a board.

"diagram": when a clean labelled diagram would make this part clearer than the video frame (a geometry, a process, a timeline, a comparison of scales), replace null with:
{"viewBox": "0 0 480 300", "layers": [{"caption": "what this layer adds", "svg": "SVG elements"}]}
Build it in 2-5 layers, simplest first. Use null if the frame already says it all.

SVG rules (for every "svg" field): only plain elements (line, circle, ellipse, rect, path, polygon, polyline, text, g). No <svg> wrapper, no scripts, no images, no external links. Use stroke="currentColor" and fill="currentColor" for neutral lines and labels; for highlights use only these colours: #378ADD (blue), #D85A30 (coral), #1D9E75 (teal), #BA7517 (amber), #7F77DD (purple). Text: font-size="14", short labels, kept inside the viewBox with no overlaps. SVG text cannot render LaTeX, so write labels in plain Unicode (vₑ, θ, ω, M☉, r², ×10⁸), never with _ ^ or backslashes. Arrows: draw the head as a small polygon.

Style rules:
- "gist", "bullets" and "story" are the fun skim layer: short sentences, plain words, vivid, a bit of personality. No emoji, no exclamation spam, no "In this section".
- "full" is where completeness lives. NOTHING may be cut for brevity: every idea, number, comparison, caveat and passing remark from the transcript must be in "full" (or in the derivation). Use short paragraphs (blank line between), "- " bullets where it helps, **bold** for key terms.
- Stay faithful: gist, bullets, story, full and derivation contain only what the lecturers said or showed, explained better. Your own additions go ONLY in "example" and "added_context".
- Keep every number, date and comparison exact.
- Maths: inline \\( ... \\), display \\[ ... \\].
- "covers": every sentence id whose content your lesson includes. Normally all of them.
- "equations": only ones from the lecture or directly implied; empty list if none (a derivation's final result goes here too)."""


def _outline_prompt(manifest: Manifest, profile: str) -> str:
    parts = [f"Student profile: {profile}", f"Video title: {manifest.title}", ""]
    for m in manifest.moments:
        parts.append(f"=== {m.id} ({m.kind}, {m.start:.0f}s-{m.end:.0f}s) ===")
        parts.append(m.text or "(no speech)")
    return "\n".join(parts)


def _moment_prompt(manifest: Manifest, idx: int, outline: dict, profile: str) -> str:
    m = manifest.moments[idx]
    sents = {s["id"]: s for s in manifest.sentences}
    tagged = " ".join(f"[{sid}] {sents[sid]['text']}" for sid in m.sentence_ids if sid in sents)
    titles = {x["id"]: x for x in outline.get("moments", [])}
    flow = []
    for j, mm in enumerate(manifest.moments):
        t = titles.get(mm.id, {})
        marker = "  <-- THIS PART" if j == idx else ""
        flow.append(f"- {mm.id}: {t.get('title', '')} | {t.get('role', '')}{marker}")
    kind_hint = {
        "sequence": "The frames are a sequence from one continuous animation/simulation, in time order.",
        "motion": "The frames are from an animation, in time order.",
        "talk": "Nothing important is on screen; this part is conversation.",
        "visual": "The first frame is what's on screen; any others are the same picture with the presenters in different poses.",
    }.get(m.kind, "")
    return "\n".join([
        f"Student profile: {profile}",
        f"Video: {manifest.title}",
        f"Video level: {outline.get('level', '')}",
        f"Video summary: {outline.get('summary', '')}",
        "Lecture flow:", *flow, "",
        f"This part: {m.id}, {m.start:.0f}s-{m.end:.0f}s. {kind_hint}",
        "Transcript of this part:",
        tagged or (m.text or "(no speech)"),
    ])


# ---------------------------------------------------------------- orchestration

def _hash(*parts: str) -> str:
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:16]


WHOLE_SYSTEM_HEAD = """You are turning one whole recorded lecture into study material in a single pass.
You get the student's profile, then every part ("moment") of the lecture: its frames (images) and its exact transcript.
Reply with JSON only, in this shape:
{"outline": OUTLINE, "lessons": {"m001": LESSON, "m002": LESSON, ...}}
Include "outline" only if asked for it below. "lessons" must have one LESSON for every moment you are asked to teach.
Each LESSON is about its own moment only, but you know the whole lecture, so connect ideas and don't repeat yourself across moments.

OUTLINE spec:
"""


def _whole_system(need_outline: bool) -> str:
    def body(spec: str) -> str:
        return re.sub(r"Reply with JSON only, exactly this shape:\n", "", spec)
    s = WHOLE_SYSTEM_HEAD + (body(OUTLINE_SYSTEM) if need_outline else "(not needed this time)")
    return s + "\n\nLESSON spec:\n" + body(MOMENT_SYSTEM)


def _moment_images(m) -> list[str]:
    if m.kind == "visual":
        return [m.image]  # alternates are the same picture; one frame is enough
    return [m.image, *m.extra_images][:MAX_IMAGES_PER_MOMENT]


def _whole_video(manifest: Manifest, lecture_dir: Path, teacher: Teacher, profile: str,
                 todo: list[int], outline: dict | None) -> dict:
    """One request for the outline (if missing) plus every lesson in `todo`."""
    from google.genai import types  # noqa: F401  (ensures SDK present before building parts)
    sents = {s["id"]: s for s in manifest.sentences}
    imgs = {i: _moment_images(manifest.moments[i]) for i in todo}
    while sum(len(v) for v in imgs.values()) > WHOLE_VIDEO_MAX_IMAGES:
        i = max(imgs, key=lambda k: len(imgs[k]))
        if len(imgs[i]) <= 1:
            break
        imgs[i].pop(len(imgs[i]) // 2)

    head = [f"Student profile: {profile}", f"Video title: {manifest.title}"]
    if outline:
        head += ["Lecture outline (already written):", json.dumps(
            {k: outline.get(k) for k in ("level", "summary", "key_ideas")}, ensure_ascii=False),
            "Teach only the moments marked TEACH."]
    else:
        head += ["Write the OUTLINE (covering every moment listed) and a LESSON for every moment marked TEACH."]
    contents: list = ["\n".join(head)]
    kind_hint = {
        "sequence": "frames are from one continuous animation, in time order",
        "motion": "frames are from an animation, in time order",
        "talk": "nothing important on screen; conversation",
        "visual": "one still picture behind the presenters",
    }
    for i, m in enumerate(manifest.moments):
        teach_it = i in imgs
        tagged = " ".join(f"[{sid}] {sents[sid]['text']}" for sid in m.sentence_ids if sid in sents)
        contents.append(f"\n=== {m.id} | {m.kind} | {m.start:.0f}s-{m.end:.0f}s | "
                        f"{'TEACH' if teach_it else 'context only'} | {kind_hint.get(m.kind, '')} ===")
        if teach_it:
            contents.extend(_image_part(lecture_dir / p) for p in imgs[i])
        contents.append(tagged or (m.text or "(no speech)"))
    # A failed whole-video reply is expensive, so give up quickly and go moment by moment.
    return teacher.ask(contents, _whole_system(outline is None), timeout=WHOLE_VIDEO_TIMEOUT,
                       max_bad_replies=2)


def teach(manifest: Manifest, lecture_dir: Path, teacher: Teacher, profile: str | None = None) -> dict:
    """Fills lecture_dir/teach/ and returns {'outline': ..., 'moments': {id: lesson}}.
    Saves quota by teaching the whole video in ONE request when possible, falling back
    to one request per moment for anything that's still missing.
    Safe to rerun: cached results are reused, and if the daily quota runs out the
    rest is simply left for the next run."""
    profile = profile or load_profile()
    tdir = lecture_dir / "teach"
    tdir.mkdir(exist_ok=True)
    result = {"outline": None, "moments": {}, "model": None, "incomplete": False}

    o_prompt = _outline_prompt(manifest, profile)
    o_key = _hash("outline-v2", o_prompt)
    o_path = tdir / "outline.json"
    cached = read_json(o_path)
    outline = cached if cached and cached.get("_key") == o_key else None

    def moment_key(idx: int, ol: dict) -> tuple[str, Path]:
        m = manifest.moments[idx]
        key = _hash("moment-v2", _moment_prompt(manifest, idx, ol, profile), *_moment_images(m))
        return key, tdir / f"{'_'.join(m.merged_from) or m.id}.json"

    def missing(ol: dict | None) -> list[int]:
        if ol is None:
            return list(range(len(manifest.moments)))
        out = []
        for i in range(len(manifest.moments)):
            key, path = moment_key(i, ol)
            c = read_json(path)
            if not (c and c.get("_key") == key):
                out.append(i)
        return out

    def save_outline(ol: dict) -> dict:
        ol["_key"] = o_key
        write_json(o_path, ol)
        return ol

    def save_lessons(got: dict, ids: list[int], ol: dict) -> None:
        lessons = got.get("lessons") or {}
        for i in ids:
            les = lessons.get(manifest.moments[i].id)
            if isinstance(les, dict) and (les.get("full") or les.get("gist")):
                key, path = moment_key(i, ol)
                les["_key"] = key
                write_json(path, les)

    todo = missing(outline)
    if outline is None or len(todo) >= 2:
        print(f"  whole video in one request ({len(todo)} moment{'s' if len(todo) != 1 else ''}"
              f"{' + outline' if outline is None else ''}) ...")
        try:
            try:
                got = _whole_video(manifest, lecture_dir, teacher, profile, todo, outline)
                if outline is None:
                    new_ol = got.get("outline")
                    if isinstance(new_ol, dict) and new_ol.get("moments"):
                        outline = save_outline(new_ol)
                if outline is not None:
                    save_lessons(got, todo, outline)
            except Truncated:
                # Too much for one reply: outline on its own, then the lessons in halves.
                print("\n  reply too long for one request, splitting the video in two ...")
                if outline is None:
                    print("  outline ...")
                    outline = save_outline(teacher.ask([o_prompt], OUTLINE_SYSTEM))
                todo = missing(outline)
                half = (len(todo) + 1) // 2
                for part in (todo[:half], todo[half:]):
                    if len(part) < 2:
                        continue  # a single moment goes through the normal path below
                    print(f"  {len(part)} moments in one request ...")
                    try:
                        save_lessons(_whole_video(manifest, lecture_dir, teacher, profile, part, outline),
                                     part, outline)
                    except Truncated:
                        print("\n  still too long; those moments go one by one ...")
        except QuotaExhausted:
            print("  daily free quota used up on every model; rerun later (nothing lost)")
            result["incomplete"] = True
            result["outline"] = outline
            return result
        except Exception as e:  # noqa: BLE001 - fall back to the per-moment path
            print(f"\n  one-request mode failed ({type(e).__name__}: {str(e)[:120]}), going moment by moment ...")

    if outline is None:
        print("  outline ...")
        try:
            outline = teacher.ask([o_prompt], OUTLINE_SYSTEM)
        except QuotaExhausted:
            print("  daily free quota used up, try again tomorrow (nothing lost)")
            result["incomplete"] = True
            return result
        outline["_key"] = o_key
        write_json(o_path, outline)
    result["outline"] = outline

    for idx, m in enumerate(manifest.moments):
        prompt = _moment_prompt(manifest, idx, outline, profile)
        imgs = _moment_images(m)
        key, path = moment_key(idx, outline)
        cached = read_json(path)
        if cached and cached.get("_key") == key:
            result["moments"][m.id] = cached
            continue
        print(f"  teaching {m.id} ({m.kind}, {m.end - m.start:.0f}s) ...")
        try:
            lesson = teacher.ask([*(_image_part(lecture_dir / p) for p in imgs), prompt], MOMENT_SYSTEM)
        except QuotaExhausted:
            print("  daily free quota used up; rerun tomorrow to finish (done parts are kept)")
            result["incomplete"] = True
            break
        except Truncated:
            print(f"  {m.id}: reply too long even on its own, skipped for now (words still shown)")
            result["incomplete"] = True
            continue
        lesson["_key"] = key
        write_json(path, lesson)
        result["moments"][m.id] = lesson

    result["model"] = teacher.model
    return result


def load_lessons(manifest: Manifest, lecture_dir: Path) -> dict:
    """Read whatever teaching exists on disk (for re-rendering without API calls)."""
    tdir = lecture_dir / "teach"
    out = {"outline": None, "moments": {}}
    if (tdir / "outline.json").exists():
        out["outline"] = read_json(tdir / "outline.json")
    for m in manifest.moments:
        p = tdir / f"{'_'.join(m.merged_from) or m.id}.json"
        if p.exists():
            les = read_json(p)
            if les:
                out["moments"][m.id] = les
    return out
