"""Read an H5P lesson (the Canvas "Interactive Book") and pull out its videos in order,
with each chapter's title and the check questions that follow it.

The embed page (https://anu.h5p.com/content/<id>/embed) is public and has the whole
lesson as JSON inside `H5PIntegration = {...}`.
"""

from __future__ import annotations

import html
import json
import re
import urllib.request

YT = re.compile(r"(?:youtube\.com/watch\?v=|youtu\.be/|youtube\.com/embed/)([A-Za-z0-9_-]{11})")


def is_h5p(text: str) -> bool:
    return bool(re.search(r"h5p\.com/content/\d+", text))


def plain(s) -> str:
    return html.unescape(re.sub(r"<[^>]+>", " ", str(s or ""))).replace("\xa0", " ").strip()


def find_questions(node, out: list) -> None:
    if isinstance(node, dict):
        lib = str(node.get("library", ""))
        p = node.get("params") or {}
        if lib.startswith("H5P.MultiChoice") and p.get("question"):
            img = ((p.get("media") or {}).get("type") or {}).get("params", {}).get("alt", "")
            out.append({"q": plain(p["question"]), "image": plain(img),
                        "answers": [{"text": plain(a.get("text")), "correct": bool(a.get("correct")),
                                     "why": plain((a.get("tipsAndFeedback") or {}).get("chosenFeedback"))}
                                    for a in p.get("answers", [])]})
            return
        for v in node.values():
            find_questions(v, out)
    elif isinstance(node, list):
        for v in node:
            find_questions(v, out)


def lesson(text: str) -> tuple[str, list[dict]]:
    """Returns (lesson title, [{"url", "label", "questions"}]) for an H5P link or embed code."""
    m = re.search(r"https?://([\w.-]*h5p\.com)/content/(\d+)", text)
    url = f"https://{m.group(1)}/content/{m.group(2)}/embed"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    page = urllib.request.urlopen(req, timeout=30).read().decode("utf-8", "ignore")
    start = page.index("H5PIntegration =") + len("H5PIntegration =")
    info, _ = json.JSONDecoder().raw_decode(page[start:].lstrip())
    content = list(info["contents"].values())[0]
    data = json.loads(content["jsonContent"])
    title = content.get("title") or ""
    chapters = data.get("chapters") or [{"metadata": {"title": title}, "params": data}]

    items = []
    for ch in chapters:
        name = plain((ch.get("metadata") or {}).get("title"))
        ids = []
        for vid in YT.findall(json.dumps(ch)):
            if vid not in ids:
                ids.append(vid)
        qs = []
        find_questions(ch, qs)
        for k, vid in enumerate(ids):
            label = name if len(ids) == 1 else f"{name} (part {k + 1})"
            items.append({"url": f"https://youtu.be/{vid}", "label": label, "questions": []})
        if qs and items:  # questions belong to the video just before them
            items[-1]["questions"] += qs
    return title, items
