# lumen

Turns lecture videos into scrollable lessons where nothing gets missed.

## Setup (once)

```bash
cd ~/lumen
bash setup.sh
source .venv/bin/activate
```

## Use

```bash
lumen key                                 # once: save your Gemini API key (hidden input)
lumen run https://youtu.be/TLDx-pDU0ns   # download, moments, words, curate, teach, page
lumen teach <video-id>                    # rerun just the teacher (cached parts are free)
lumen sheet <video-id>                    # audit image of the whole video
lumen batch ~/links.txt                   # many videos, 3 at a time ('# Week 5' lines set the week)
lumen exam                                # exam packs for every taught lecture + formula sheet
lumen local ~/some-video.mp4              # same, for a file you already have
lumen serve                               # then open http://localhost:8000 in Windows
```

Everything lands in `~/lumen-library/<video-id>/`:

- `video.mp4`, `meta.json` - the download
- `frames/` - one image per moment (motion moments get 3)
- `manifest.json` - the source of truth; every later step reads and extends this
  (each moment lists `merged_from`, the raw candidates it was built from)
- `index.html` - the current view of the manifest

## Where we are

- [x] Milestone 1a: frame engine (slides, animations, repeated slides, incremental builds,
      people/gesture/ticker masking, self-calibrating thresholds)
- [x] Milestone 1b: exact transcript attached to each moment, numbered sentences
      (creator captions if they exist, else local Whisper primed with astro vocabulary)
- [x] Milestone 1c: the curator (sequences, pose merges, blank-background talk, blips)
- [ ] Milestone 1d: speaker labels, transcript-aware frame picking with a local vision model
- [x] Milestone 2a: the teacher pass (outline + per-moment lessons with frames, equations in
      LaTeX, added examples kept separate, cached, quota-aware, hops models when one runs out)
- [x] Milestone 2b: lesson v2 (gist, bullets, story, then the complete explanation folded
      underneath), step-by-step derivations with symbol table and a diagram that builds up
      per step, layered explanatory diagrams, memory map per lecture, KaTeX/Mermaid bundled
- [ ] Milestone 2c: clean pictures (people removed), check pass for physics errors
- [x] v0.6: lumen batch (parallel, retries, weeks), library homepage, exam pack (formulas,
      worked numericals with arithmetic re-checked against real constants), course formula sheet
- [x] v0.7: Canvas H5P lessons: paste one embed link per lesson, lumen finds every video,
      its Canvas name and order, plus Canvas's own check questions (shown on pages, used by the exam pack)
- [ ] Notes gap check (handwritten + Nebo notes vs lectures)
- [ ] Milestone 3: coverage ledger
- [ ] Later: whiteboard replay, course-wide concept map, Rust frame engine

## Transcript

Cached in `transcript.json`, so each video is only transcribed once. Delete that file
to force a redo. Use a bigger Whisper model for tricky audio:

```bash
LUMEN_WHISPER=medium.en lumen run <url>
```

## Tuning

All thresholds live at the top of `lumen/frames.py`. If a real video gives too many
moments, raise `NEW_FRAC`; if it misses slide changes, lower it.

People standing in front of the content get masked automatically (regions that
fidget all video long). Check `frames/_mask.jpg` in a lecture folder: red is ignored.
If the red misses part of a person, lower `PRESENCE_FRAC`; if it eats real content,
raise it.

## Teacher

- Key lives in `~/.config/lumen/gemini_key` (readable only by you). `GEMINI_API_KEY` env var also works.
- Who the lessons are written for: `~/.config/lumen/profile.txt` (edit freely; a sensible
  ASTR1001 default is used if it's missing). Changing it re-teaches on the next run.
- Pick a model: `LUMEN_MODEL=<model-id> lumen teach <video-id>`. Otherwise it tries a list
  and falls back automatically if a model doesn't exist or is out of free quota today.
- A whole video is taught in ONE request (outline + every lesson), which saves ~6x quota.
  If that reply is broken or skips a moment, it falls back to one request per moment.
  When a model gets skipped, the reason is printed (out of quota, not available...).
- Lessons are cached in `teach/` inside each lecture folder. If the daily quota runs out
  mid-video, just rerun later; finished parts are kept.

## Bundled libraries

`lumen/static/` contains KaTeX 0.16.11 and Mermaid 11.4.1 (both MIT, licences included),
copied to `~/lumen-library/_static` so lesson pages work offline.
