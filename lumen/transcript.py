"""Gets the exact words of a lecture, cheapest source first:

  1. Human-written captions uploaded by the creator (free, accurate on jargon).
  2. Local Whisper, primed with the title and astrophysics vocabulary.

YouTube's *auto*-captions are deliberately skipped: they drop and mangle words,
and local Whisper does better.

Output is a flat list of timed words. Everything downstream (moments, numbered
sentences for the coverage ledger) is built from that one list.
"""

from __future__ import annotations

from .manifest import read_json, write_json

import html
import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path

WHISPER_MODEL = os.environ.get("LUMEN_WHISPER", "small.en")

# Free accuracy: Whisper leans towards words it has seen in the prompt.
DOMAIN_PROMPT = (
    "An astrophysics lecture. Terms: galaxy, nebula, supernova, black hole, "
    "Schwarzschild radius, event horizon, redshift, Hubble constant, dark matter, "
    "dark energy, exoplanet, light-year, parsec, spectroscopy, Doppler, quasar, "
    "neutron star, white dwarf, main sequence, Kepler, Chandra, Hubble telescope."
)


@dataclass
class Word:
    t0: float
    t1: float
    w: str


# ---------- source 1: creator captions ----------

def _parse_vtt(text: str) -> list[tuple[float, float, str]]:
    def ts(s: str) -> float:
        parts = s.replace(",", ".").split(":")
        parts = [float(p) for p in parts]
        while len(parts) < 3:
            parts.insert(0, 0.0)
        h, m, sec = parts
        return h * 3600 + m * 60 + sec

    cues = []
    blocks = re.split(r"\n\s*\n", text.replace("\r", ""))
    for b in blocks:
        lines = [l for l in b.strip().split("\n") if l.strip()]
        for i, line in enumerate(lines):
            if "-->" in line:
                a, _, rest = line.partition("-->")
                b_ts = rest.strip().split()[0]
                body = " ".join(lines[i + 1:])
                body = re.sub(r"<[^>]+>", "", body)  # strip styling tags
                body = html.unescape(body).strip()
                if body:
                    cues.append((ts(a.strip()), ts(b_ts), body))
                break
    # creators sometimes repeat a line across consecutive cues; drop exact repeats
    out = []
    for c in cues:
        if out and c[2] == out[-1][2]:
            out[-1] = (out[-1][0], c[1], c[2])
        else:
            out.append(c)
    return out


def _cues_to_words(cues: list[tuple[float, float, str]]) -> list[Word]:
    """Captions only time whole lines, so spread each line's words across it,
    weighted by word length (long words take longer to say)."""
    words: list[Word] = []
    for t0, t1, body in cues:
        toks = body.split()
        if not toks:
            continue
        weights = [len(t) + 2 for t in toks]
        total = sum(weights)
        cur = t0
        for tok, wgt in zip(toks, weights):
            dur = (t1 - t0) * wgt / total
            words.append(Word(round(cur, 2), round(cur + dur, 2), tok))
            cur += dur
    return words


def captions_from_file(vtt: Path) -> list[Word]:
    return _cues_to_words(_parse_vtt(vtt.read_text(errors="ignore")))


# ---------- source 2: local whisper ----------

def whisper_words(video: Path, title: str = "") -> list[Word]:
    from faster_whisper import WhisperModel  # imported lazily: big dependency

    threads = max(1, (os.cpu_count() or 4) - 2)
    print(f"  Whisper ({WHISPER_MODEL}) on {threads} threads, first run downloads the model ...")
    model = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8", cpu_threads=threads)
    segments, _info = model.transcribe(
        str(video),
        language="en",
        word_timestamps=True,
        vad_filter=True,
        beam_size=5,
        initial_prompt=f"{title}. {DOMAIN_PROMPT}" if title else DOMAIN_PROMPT,
        condition_on_previous_text=True,
    )
    words: list[Word] = []
    for seg in segments:
        for w in seg.words or []:
            tok = w.word.strip()
            if tok:
                words.append(Word(round(w.start, 2), round(w.end, 2), tok))
        print(f"\r  transcribed up to {seg.end/60:.1f} min", end="", flush=True)
    print()
    return words


# ---------- sentences (the units the coverage ledger will track) ----------

def to_sentences(words: list[Word]) -> list[dict]:
    """Group words into numbered sentences. A sentence ends at . ? ! or at a long
    pause (speech in conversation often has no punctuation in captions)."""
    sents, cur = [], []
    for i, w in enumerate(words):
        cur.append(w)
        nxt = words[i + 1] if i + 1 < len(words) else None
        end_punct = w.w.endswith((".", "?", "!"))
        long_pause = nxt is not None and nxt.t0 - w.t1 > 1.2
        too_long = len(cur) >= 60
        if nxt is None or end_punct or long_pause or too_long:
            sents.append({
                "id": f"s{len(sents) + 1:04d}",
                "start": cur[0].t0,
                "end": cur[-1].t1,
                "text": " ".join(x.w for x in cur),
            })
            cur = []
    return sents


def get_words(lecture_dir: Path, video: Path, title: str = "") -> tuple[list[Word], str]:
    """Cached in transcript.json so we never transcribe the same video twice."""
    cache = lecture_dir / "transcript.json"
    data = read_json(cache)
    if data and "words" in data:
        return [Word(**w) for w in data["words"]], data["source"]

    subs = sorted(lecture_dir.glob("subs*.vtt"))
    if subs:
        words, source = captions_from_file(subs[0]), "creator captions"
    else:
        words, source = whisper_words(video, title), f"whisper {WHISPER_MODEL}"

    write_json(cache, {"source": source, "words": [asdict(w) for w in words]}, indent=None)
    return words, source
