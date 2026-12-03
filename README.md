# Lumen

Turns lecture videos into full, scrollable lessons where nothing gets missed.

I built Lumen to revise my ASTR1001 (astrophysics) course at ANU. Instead of rewatching hours of YouTube and Canvas lectures, I paste the links and get one page per lecture: every slide, every equation and every idea, explained at the level of the course.

## What it does

- **Finds every moment that matters.** An OpenCV frame engine spots slide changes, animations and slides that build up step by step, and masks out the lecturer standing in front of the content.
- **Attaches the exact words.** Uses the creator's captions when they exist, otherwise transcribes locally with Whisper (primed with astronomy vocabulary).
- **Teaches it.** Gemini writes a lesson for each moment: a quick gist, bullet points, then the full explanation, with LaTeX equations, step-by-step derivations and Mermaid diagrams.
- **Builds exam packs.** Formula sheet for the whole course plus worked numericals, with the arithmetic re-checked against real constants.
- **Batch mode.** A whole course from a list of links, 3 videos at a time, with retries. Also reads Canvas H5P lessons, including Canvas's own check questions.
- **Free to run.** Everything runs on a laptop. It caches every step, hops between models when one runs out of free quota, and resumes where it stopped.

## Stack

Python · OpenCV · faster-whisper · Google Gemini API · yt-dlp · KaTeX · Mermaid

## Quick start

```bash
bash setup.sh
source .venv/bin/activate
lumen key                      # save your Gemini API key once
lumen run <youtube-url>        # download, find moments, transcribe, teach, build the page
lumen serve                    # open http://localhost:8000
```

Full commands, tuning and the roadmap are in [USAGE.md](USAGE.md).

## Status

Working end to end (v0.7). Next up: speaker labels, a local vision model for picking frames, and a coverage check against my own handwritten notes.
