"""The library homepage (Week -> Lesson -> videos, in your order) and the course-wide formula sheet.

course.json keeps every video's place in the course:
  {"lectures": [{"id": "abc123", "week": "Week 1", "lesson": "Expanding Space",
                 "label": "Hubble Law", "order": 6}, ...]}
"""

from __future__ import annotations

import html
import json
import os
import re
from pathlib import Path

from .exam import CONSTANTS
from .manifest import Manifest, read_json, write_json
from .teach import load_lessons
from .render import CSS, HEAD_JS, STEPPER_JS, _ensure_static, _inline, _tex, _ts, exam_html


def load_course(library: Path) -> list[dict]:
    path = library / "course.json"
    items = (read_json(path) or {}).get("lectures", [])
    known = {x["id"] for x in items}
    for d in sorted(library.iterdir(), key=lambda p: p.stat().st_mtime):
        if (d / "manifest.json").exists() and d.name not in known:
            items.append({"id": d.name, "week": ""})
    return items


def save_course(library: Path, items: list[dict]) -> None:
    write_json(library / "course.json", {"lectures": items})  # atomic, safe with parallel runs


def add_lecture(library: Path, vid: str, week: str | None = None, **more) -> None:
    """Add or update a video's place in the course. Empty values never overwrite."""
    items = load_course(library)
    new = {"week": week} | more
    for x in items:
        if x["id"] == vid:
            x.update({k: v for k, v in new.items() if v not in (None, "")})
            break
    else:
        items.append({"id": vid, "week": week or "", **{k: v for k, v in more.items() if v not in (None, "")}})
    save_course(library, items)


def _num(s: str) -> tuple:
    m = re.search(r"\d+", s or "")
    return (0, int(m.group())) if m else (1, 0)


def course_order(library: Path) -> list[dict]:
    """Every video in study order, with the name to show and its title from YouTube."""
    items = load_course(library)
    out = []
    for i, x in enumerate(items):
        meta = library / x["id"] / "meta.json"
        yt = (read_json(meta) or {}).get("title", x["id"])
        out.append(x | {"yt": yt, "name": x.get("label") or yt, "_i": x.get("order", 10000 + i)})
    out.sort(key=lambda x: (_num(x.get("week")), x["_i"]))
    return out


def build_home(library: Path) -> Path:
    _ensure_static(library)
    head = HEAD_JS.replace("../_static/", "_static/")
    order = course_order(library)
    rows, packs, week, lesson = [], [], None, None
    total = done = n_num = count = 0
    for x in order:
        if (x.get("week") or "Unsorted") != week:
            week, lesson, count = x.get("week") or "Unsorted", None, 0
            rows.append(f"<h2>{html.escape(week)}</h2>")
        if x.get("lesson", "") != lesson:
            lesson, count = x.get("lesson", ""), 0
            if lesson:
                rows.append(f'<h3 class="lesson">{html.escape(lesson)}</h3>')
        count += 1
        d = library / x["id"]
        name = f'{count:02d}. {html.escape(x["name"])}'
        code = f' <span class="code">{html.escape(x["yt"])}</span>' if x["yt"] != x["name"] else ""
        if not (d / "manifest.json").exists():
            rows.append(f'<div class="lec"><span class="t">{name}{code}</span><span class="st">not processed yet</span></div>')
            continue
        try:
            man = Manifest.load(d / "manifest.json")
            taught = len(load_lessons(man, d)["moments"])
        except Exception:  # noqa: BLE001 - files mid-write by a running video: show it as busy
            rows.append(f'<div class="lec"><span class="t">{name}{code}</span><span class="st">being processed...</span></div>')
            continue
        n = len(man.moments)
        pack = read_json(d / "exam.json")
        total += 1
        done += taught >= n > 0
        k = len((pack or {}).get("numericals", []))
        n_num += k
        if pack:
            packs.append((week, x["name"], x["id"], pack))
        state = "taught" if taught >= n > 0 else ("being taught..." if taught == 0 else f"{taught}/{n} taught")
        info = (f'<span class="t">{name}{code}</span><span class="st">{_ts(man.duration)} · {n} moments · {state}'
                f'{f" · {k} numericals" if k else ""}</span>')
        if (d / "index.html").exists():
            rows.append(f'<a class="lec" href="{x["id"]}/index.html">{info}</a>')
        else:
            rows.append(f'<div class="lec">{info}</div>')
    (library / "order.json").write_text(json.dumps(
        [{"id": x["id"], "name": x["name"], "week": x.get("week", ""), "lesson": x.get("lesson", ""), "yt": x["yt"]}
         for x in order]))

    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Lumen library</title>
<style>{CSS}{HOME_CSS}</style></head><body><main>
<h1>Your lectures</h1>
<p class="sub">{total} lectures · {done} fully taught · {n_num} worked numericals</p>
<a class="big" href="formulas.html">Formula sheet and numericals for the whole course</a>
{''.join(rows)}
</main></body></html>"""
    (library / "index.html").write_text(page)

    # formula sheet: constants, a quick index of every formula, then each lecture's pack
    consts = "".join(f"<tr><td>{_tex(v[1], False)}</td><td>{html.escape(v[2])}</td>"
                     f"<td>{_tex(_sci(v[0]), False)}</td><td>{html.escape(v[3])}</td></tr>"
                     for v in CONSTANTS.values())
    seen, index = set(), []
    for week, title, vid, pack in packs:
        for f in pack.get("formulas", []):
            key = re.sub(r"\s+", "", str(f.get("latex", "")))
            if key and key not in seen:
                seen.add(key)
                index.append(f'<tr><td>{_inline(f.get("name"))}</td><td>{_tex(f.get("latex"), False)}</td>'
                             f'<td><a href="#{vid}">{html.escape(week)}</a></td></tr>')
    sections = "".join(
        f'<h2 class="exh" id="{vid}">{html.escape(week)}: {html.escape(title)} '
        f'<a class="open" href="{vid}/index.html">open lesson</a></h2>{exam_html(pack)}'
        for week, title, vid, pack in packs)
    sheet = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Formula sheet</title>
<style>{CSS}{HOME_CSS}</style>{head}</head><body><main>
<p><a href="index.html">Back to all lectures</a></p>
<h1>Formula sheet and numericals</h1>
<p class="sub">{len(index)} formulas · {n_num} worked numericals · every answer's arithmetic re-checked by lumen</p>
<details class="box" open><summary><b>Every formula at a glance</b></summary><table class="tbl">{''.join(index)}</table></details>
<details class="box"><summary><b>Constants (SI)</b></summary><table class="tbl">{consts}</table></details>
{sections or '<p class="sub">No exam packs yet. Run lumen on a lecture with your Gemini key saved.</p>'}
</main>{STEPPER_JS}</body></html>"""
    (library / "formulas.html").write_text(sheet)
    return library / "index.html"


def _sci(v: float) -> str:
    if 0.01 <= abs(v) < 1e5:
        return f"{v:g}"
    m, e = f"{v:.3e}".split("e")
    return f"{m}\\times10^{{{int(e)}}}"


HOME_CSS = """
.big{display:block;background:var(--sum);color:var(--sumink);border-radius:14px;padding:16px 20px;margin:8px 0 26px;
font-weight:600;text-decoration:none;font-size:17px}
main>h2{font-size:20px;margin:30px 0 6px}
h3.lesson{font-size:15px;color:var(--muted);margin:16px 0 8px;font-weight:600}
.code{font-size:12px;font-weight:400;color:var(--muted);margin-left:6px}
.lec{display:flex;flex-direction:column;gap:2px;background:var(--card);border:1px solid var(--line);border-radius:12px;
padding:12px 16px;margin:0 0 10px;color:var(--ink);text-decoration:none}
a.lec:hover{border-color:var(--accent)}
.lec .t{font-weight:600}.lec .st{font-size:13px;color:var(--muted)}
.tbl{width:100%;border-collapse:collapse;margin-top:10px;font-size:15px}
.tbl td{padding:6px 8px;border-top:1px solid var(--line);vertical-align:middle}
.open{font-size:13px;font-weight:400;margin-left:8px}
"""
