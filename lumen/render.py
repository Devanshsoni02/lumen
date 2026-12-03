"""Renders a manifest (plus any lessons from the teacher pass) into a local HTML page.

Per moment, top to bottom:
  title, gist (one line), picture, bullets, story   <- the fast, fun skim layer
  derivation / diagram (step slider, builds up)      <- shown, never hidden
  equations, added example/context (amber boxes)
  full explanation (folded, complete)                <- nothing cut, one click away
  exact words (folded)
"""

from __future__ import annotations

import html
import json
import math
import re
from pathlib import Path

from .manifest import Manifest


def _ts(sec: float) -> str:
    m, s = divmod(int(sec), 60)
    return f"{m}:{s:02d}"


KIND_LABEL = {"visual": "On screen", "sequence": "Sequence", "motion": "Animation", "talk": "Conversation"}

CSS = """
:root{--bg:#f6f5f1;--card:#fff;--ink:#1d1d1b;--muted:#6b6a65;--line:#e4e2da;--accent:#4b44b0;--tag:#eeedfe;
--add:#faeeda;--addink:#633806;--sum:#e1f5ee;--sumink:#085041;--gist:#26215c;--soft:#f1efe8}
@media (prefers-color-scheme:dark){:root{--bg:#141413;--card:#1e1e1c;--ink:#ecebe6;--muted:#9c9a92;--line:#2e2e2b;
--accent:#afa9ec;--tag:#2a2750;--add:#3a2a10;--addink:#fac775;--sum:#0f2d26;--sumink:#9fe1cb;--gist:#cecbf6;--soft:#262624}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.65 system-ui,sans-serif}
main{max-width:860px;margin:0 auto;padding:32px 16px 80px}
h1{font-size:26px;font-weight:600;margin:0 0 4px}.sub{color:var(--muted);margin:0 0 20px;font-size:13px}
h2{font-size:19px;font-weight:600;margin:0 0 4px}
.hook{font-size:18px;margin:0 0 16px}
.overview{background:var(--sum);color:var(--sumink);border-radius:14px;padding:18px 20px;margin:0 0 28px}
.overview h3{font-size:14px;margin:14px 0 4px;font-weight:600}
.overview ul{margin:4px 0 0;padding-left:20px}
.m{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:18px;margin:0 0 22px}
.head{display:flex;gap:10px;align-items:center;font-size:13px;color:var(--muted);margin-bottom:8px;flex-wrap:wrap}
.tag{background:var(--tag);color:var(--accent);padding:2px 10px;border-radius:999px;font-size:12px}
.gist{font-size:18px;color:var(--gist);margin:2px 0 12px;font-weight:500}
img{width:100%;border-radius:8px;display:block}
.talk>img{width:200px}
.strip{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}
.strip.seq{grid-template-columns:repeat(4,1fr)}
@media (max-width:600px){.strip.seq{grid-template-columns:repeat(2,1fr)}}
.onscreen{font-size:14px;color:var(--muted);margin:8px 2px 0;font-style:italic}
ul.bul{margin:12px 0 0;padding-left:22px}ul.bul li{margin:2px 0}
.story{margin:12px 0 0;padding:12px 14px;background:var(--soft);border-radius:10px;font-size:16px}
.story p{margin:0 0 8px}.story p:last-child{margin:0}
.box{border:1px solid var(--line);border-radius:12px;padding:14px;margin-top:14px}
.box>h4{margin:0 0 8px;font-size:14px;font-weight:600}
.goal{color:var(--muted);font-size:14px;margin:-4px 0 10px}
.syms{display:grid;grid-template-columns:auto 1fr;gap:2px 14px;font-size:14px;margin:0 0 12px;padding:10px 12px;background:var(--soft);border-radius:8px}
.syms .u{color:var(--muted)}
.stage{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:14px;align-items:start}
@media (max-width:700px){.stage{grid-template-columns:1fr}}
.stage.nodiag{grid-template-columns:1fr}
.stepper svg.dg{width:100%;height:auto;color:var(--ink);background:var(--soft);border-radius:8px}
.stepper .res{display:none}.stepper.done .res{display:block}
.steps{margin:0;padding-left:22px;font-size:15px}
.steps li{margin:0 0 10px;opacity:.35;transition:opacity .2s}.steps li.on{opacity:1}.steps li.now{opacity:1}
.steps li.now::marker{color:var(--accent);font-weight:700}
.steps .new{font-size:13px;color:var(--muted)}
.ctrl{display:flex;gap:8px;align-items:center;margin-top:10px;font-size:13px;color:var(--muted)}
.ctrl button{font:inherit;padding:4px 12px;border:1px solid var(--line);border-radius:8px;background:var(--card);color:var(--ink);cursor:pointer}
.ctrl input{flex:1}
.cap{font-size:14px;color:var(--muted);margin-top:8px}
.result{margin-top:6px}.sanity{font-size:14px;color:var(--muted)}
.eq{margin-top:12px}.eq h4{font-size:13px;color:var(--muted);margin:0 0 4px;font-weight:600}.eq .mean{font-size:14px;color:var(--muted);margin:-4px 0 10px}
.added{background:var(--add);color:var(--addink);border-radius:10px;padding:10px 14px;margin-top:12px;font-size:15px}
.added b.lbl{display:block;font-size:12px;margin-bottom:2px}
.added p{margin:0 0 8px}.added p:last-child{margin:0}
details{margin-top:12px;font-size:14px;color:var(--muted)}summary{cursor:pointer}
details.full>div{color:var(--ink);font-size:16px;margin-top:8px}
details.full p{margin:0 0 12px}details.full ul{margin:0 0 12px;padding-left:22px}
details .said{color:var(--ink);font-size:15px;margin:8px 0 0}
details .strip{margin-top:8px}
.note{font-size:14px;color:var(--muted);margin-top:10px}
.said{margin:14px 2px 2px;font-size:15.5px;line-height:1.7}
.mapbox{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:18px;margin:8px 0 22px}
.mapbox h2{margin-bottom:10px}
.crumb{font-size:13px;color:var(--muted);margin:0 0 8px}.crumb a{color:var(--accent)}
.navbar{display:flex;justify-content:space-between;gap:12px;font-size:14px;margin:0 0 14px}
.navbar a{color:var(--accent);text-decoration:none;max-width:48%}.navbar.bottom{margin-top:30px}
.code{font-size:12px;color:var(--muted)}
h2.exh{font-size:22px;margin:34px 0 14px}
.fcard,.ncard{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:16px 18px;margin:0 0 16px}
.fcard h4{margin:0 0 4px;font-size:16px}.fcard p{margin:6px 0 0;font-size:15px}.fcard .syms{margin-top:8px}
.fcard .where{font-weight:400;color:var(--muted);font-size:13px;margin-left:8px}
.warn{color:var(--addink)}
.nhead{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
.badge{font-size:12px;padding:2px 10px;border-radius:999px;margin-left:auto}
.badge.ok{background:var(--sum);color:var(--sumink)}.badge.fix{background:var(--add);color:var(--addink)}
.badge.un{background:var(--soft);color:var(--muted)}
.q{margin:10px 0 0;font-size:16px}.val{color:var(--accent);white-space:nowrap}
"""

# KaTeX and Mermaid ship inside lumen (MIT licensed, see static/*/LICENSE) and get
# copied to <library>/_static, so pages work offline and never depend on a CDN.
STATIC_SRC = Path(__file__).parent / "static"

HEAD_JS = """<link rel="stylesheet" href="../_static/katex/katex.min.css">
<script defer src="../_static/katex/katex.min.js"></script>
<script defer src="../_static/katex/contrib/auto-render.min.js"
 onload="renderMathInElement(document.body,{delimiters:[{left:'\\\\[',right:'\\\\]',display:true},{left:'\\\\(',right:'\\\\)',display:false}],throwOnError:false})"></script>"""


def _ensure_static(library: Path) -> None:
    import shutil
    dest = library / "_static"
    stamp = dest / ".version"
    want = "katex-0.16.11+mermaid-11.4.1"
    if stamp.exists() and stamp.read_text() == want:
        return
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(STATIC_SRC, dest)
    stamp.write_text(want)

STEPPER_JS = """<script>
document.querySelectorAll('.stepper').forEach(function(w){
  var n=+w.dataset.n, r=w.querySelector('input'), lab=w.querySelector('.lab');
  var layers=w.querySelectorAll('[data-layer]'), items=w.querySelectorAll('[data-step]'), cap=w.querySelector('.cap');
  function show(k){
    r.value=k; lab.textContent='Step '+k+' of '+n;
    layers.forEach(function(g){g.style.display=(+g.dataset.layer<=k)?'':'none'});
    items.forEach(function(li){var s=+li.dataset.step;li.className=s<k?'on':(s==k?'now':'')});
    if(cap){var c=w.querySelector('[data-caption="'+k+'"]');cap.innerHTML=c?c.innerHTML:''}
    w.classList.toggle('done', k==n);
  }
  r.addEventListener('input',function(){show(+r.value)});
  w.querySelector('.prev').onclick=function(){show(Math.max(1,+r.value-1))};
  w.querySelector('.next').onclick=function(){show(Math.min(n,+r.value+1))};
  w.querySelector('.all').onclick=function(){show(n)};
  show(1);
});
</script>"""

NAV_JS = """<script>
fetch('../order.json').then(function(r){return r.json()}).then(function(list){
  var id=location.pathname.split('/').slice(-2)[0], i=list.findIndex(function(x){return x.id==id});
  if(i<0) return;
  var x=list[i], p=list[i-1], n=list[i+1];
  function esc(s){var d=document.createElement('div');d.textContent=s||'';return d.innerHTML}
  if(x.name && x.name!=x.yt) document.querySelector('h1').textContent=x.name;
  document.getElementById('crumb').innerHTML='<a href="../index.html">All lectures</a>'+
    (x.week?' · '+esc(x.week):'')+(x.lesson?' · '+esc(x.lesson):'')+' · <span class="code">'+esc(x.yt)+'</span>';
  function nm(y){return esc((y.lesson&&y.lesson!=x.lesson?y.lesson+': ':'')+y.name)}
  var bar=(p?'<a href="../'+p.id+'/index.html">&larr; '+nm(p)+'</a>':'<span></span>')+
          (n?'<a href="../'+n.id+'/index.html">'+nm(n)+' &rarr;</a>':'<span></span>');
  document.querySelectorAll('.navbar').forEach(function(b){b.innerHTML=bar});
}).catch(function(){});
</script>"""

MERMAID_JS = """<script src="../_static/mermaid/mermaid.min.js"></script>
<script>
mermaid.initialize({startOnLoad:true, theme: matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'neutral',
  flowchart:{curve:'basis'}, securityLevel:'strict'});
</script>"""


# ---------------------------------------------------------------- text helpers

def _fmt(text: str) -> str:
    """Tiny formatter: paragraphs, '- ' bullets, **bold**. LaTeX is left alone for KaTeX."""
    if not text:
        return ""
    out = []
    for block in re.split(r"\n\s*\n", str(text).strip()):
        lines = [l.rstrip() for l in block.split("\n") if l.strip()]
        if lines and all(l.lstrip().startswith(("- ", "* ")) for l in lines):
            items = "".join(f"<li>{_inline(l.lstrip()[2:])}</li>" for l in lines)
            out.append(f"<ul>{items}</ul>")
        else:
            out.append(f"<p>{_inline(' '.join(lines))}</p>")
    return "".join(out)


def _inline(s) -> str:
    s = html.escape(str(s or ""), quote=False)
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)


def _tex(latex: str, display: bool) -> str:
    latex = html.escape(str(latex or "").strip(), quote=False)
    if not latex:
        return ""
    return f"\\[{latex}\\]" if display else f"\\({latex}\\)"


# ---------------------------------------------------------------- svg safety

_ALLOWED_TAGS = {"g", "line", "circle", "ellipse", "rect", "path", "polygon", "polyline", "text", "tspan"}
_BAD_ATTR = re.compile(r"\s(on\w+|href|xlink:href|style)\s*=\s*(\"[^\"]*\"|'[^']*'|[^\s>]+)", re.I)


def _clean_svg(fragment: str) -> str:
    """Model-written SVG goes into the page, so keep only plain drawing elements."""
    s = str(fragment or "")
    s = re.sub(r"<\s*(script|style|foreignObject|image|use|a|iframe)\b.*?(</\s*\1\s*>|/>)", "", s, flags=re.I | re.S)
    s = re.sub(r"</?\s*svg\b[^>]*>", "", s, flags=re.I)
    s = _BAD_ATTR.sub("", s)

    def keep(m: re.Match) -> str:
        tag = m.group(2).lower()
        return m.group(0) if tag in _ALLOWED_TAGS else ""
    s = re.sub(r"<\s*(/?)\s*([a-zA-Z][\w:-]*)[^>]*>", keep, s)
    return s


def _viewbox(v) -> str:
    v = str(v or "0 0 480 300")
    return v if re.fullmatch(r"\s*-?[\d.]+\s+-?[\d.]+\s+[\d.]+\s+[\d.]+\s*", v) else "0 0 480 300"


# ---------------------------------------------------------------- widgets

def _stepper(title: str, goal: str, symbols: list, steps: list, viewbox: str,
             result: str = "", sanity: str = "", is_derivation: bool = True) -> str:
    n = len(steps)
    if n == 0:
        return ""
    layers = "".join(f'<g data-layer="{i}">{_clean_svg(s.get("svg", ""))}</g>'
                     for i, s in enumerate(steps, 1) if s.get("svg"))
    has_diag = bool(layers.strip())
    svg = f'<svg class="dg" viewBox="{_viewbox(viewbox)}" xmlns="http://www.w3.org/2000/svg">{layers}</svg>' if has_diag else ""

    sym_html = ""
    if symbols:
        rows = "".join(
            f'<div>{_tex(x.get("symbol", ""), False)}</div>'
            f'<div>{_inline(x.get("meaning", ""))}'
            f'{" <span class=u>(" + _inline(x["units"]) + ")</span>" if x.get("units") else ""}</div>'
            for x in symbols if x.get("symbol"))
        sym_html = f'<div class="syms">{rows}</div>'

    if is_derivation:
        items = []
        for i, s in enumerate(steps, 1):
            new = [x for x in s.get("new", []) if x]
            new_html = (f'<div class="new">new: {", ".join(_tex(x, False) for x in new)}</div>' if new else "")
            items.append(f'<li data-step="{i}">{s.get("_html") or _inline(s.get("say", ""))}'
                         f'{_tex(s.get("latex", ""), True)}{new_html}</li>')
        left = f'<ol class="steps">{"".join(items)}</ol>'
        captions = ""
        cap_div = ""
    else:
        left = ""
        captions = "".join(f'<template data-caption="{i}">{_inline(s.get("say", ""))}</template>'
                           for i, s in enumerate(steps, 1))
        cap_div = '<div class="cap"></div>'

    stage_cls = "stage" + ("" if has_diag and is_derivation else " nodiag")
    body = (f'<div class="{stage_cls}">{left}{("<div>" + svg + cap_div + "</div>") if has_diag else ""}</div>'
            if is_derivation else f'<div>{svg}{cap_div}</div>')
    tail = ""
    if result:
        tail += f'<div class="result">{_tex(result, True)}</div>'
    if sanity:
        tail += f'<div class="sanity">{_inline(sanity)}</div>'
    if tail:
        tail = f'<div class="res">{tail}</div>'  # revealed on the last step, like the board
    goal_html = f'<p class="goal">{_inline(goal)}</p>' if goal else ""
    return (f'<div class="box stepper" data-n="{n}"><h4>{html.escape(title)}</h4>{goal_html}{sym_html}{body}'
            f'{captions}<div class="ctrl"><button class="prev">Back</button>'
            f'<input type="range" min="1" max="{n}" value="1"><button class="next">Next</button>'
            f'<button class="all">Show all</button><span class="lab"></span></div>{tail}</div>')


def _derivation(d: dict | None) -> str:
    if not isinstance(d, dict) or not d.get("steps"):
        return ""
    return _stepper("Step by step", d.get("goal", ""), d.get("symbols", []), d["steps"],
                    d.get("viewBox", ""), d.get("result", ""), d.get("sanity", ""), True)


def _diagram(d: dict | None) -> str:
    if not isinstance(d, dict) or not d.get("layers"):
        return ""
    steps = [{"say": x.get("caption", ""), "svg": x.get("svg", "")} for x in d["layers"]]
    return _stepper("Diagram", "", [], steps, d.get("viewBox", ""), is_derivation=False)


def _visual(m) -> str:
    if m.kind in ("motion", "sequence"):
        imgs = [m.image, *m.extra_images]
        cls = "strip seq" if m.kind == "sequence" else "strip"
        return f'<div class="{cls}">' + "".join(f'<img src="{i}" loading="lazy">' for i in imgs) + "</div>"
    return f'<img src="{m.image}" loading="lazy">'


def _moment_html(m, lesson: dict | None, title: str) -> str:
    label = KIND_LABEL.get(m.kind, m.kind)
    head = (f'<div class="head"><span class="tag">{label}</span>'
            f'<span>{_ts(m.start)} - {_ts(m.end)}</span></div>')
    parts = [head]
    if title:
        parts.append(f"<h2>{html.escape(title)}</h2>")
    lesson = lesson or {}
    if lesson.get("gist"):
        parts.append(f'<p class="gist">{_inline(lesson["gist"])}</p>')
    parts.append(_visual(m))

    if lesson:
        if lesson.get("on_screen"):
            parts.append(f'<p class="onscreen">{_inline(lesson["on_screen"])}</p>')
        bullets = [b for b in (lesson.get("bullets") or lesson.get("key_points") or []) if b]
        if bullets:
            parts.append('<ul class="bul">' + "".join(f"<li>{_inline(b)}</li>" for b in bullets) + "</ul>")
        if lesson.get("story"):
            parts.append(f'<div class="story">{_fmt(lesson["story"])}</div>')
        parts.append(_derivation(lesson.get("derivation")))
        parts.append(_diagram(lesson.get("diagram")))
        d = lesson.get("derivation") if isinstance(lesson.get("derivation"), dict) else {}
        squash = lambda s: re.sub(r"\s+|\\[,;!]|\\left|\\right", "", str(s or ""))  # noqa: E731
        shown = {squash(d.get("result"))} | {squash(s.get("latex")) for s in d.get("steps", [])}
        eqs = [e for e in lesson.get("equations", [])
               if isinstance(e, dict) and e.get("latex") and squash(e["latex"]) not in shown]
        if eqs:
            parts.append('<div class="eq"><h4>Equations</h4>' + "".join(
                f'<div>{_tex(e["latex"], True)}</div><p class="mean">{_inline(e.get("meaning", ""))}</p>'
                for e in eqs) + "</div>")
        if lesson.get("example"):
            parts.append(f'<div class="added"><b class="lbl">Example (added, not from the lecture)</b>'
                         f'{_fmt(lesson["example"])}</div>')
        if lesson.get("added_context"):
            parts.append(f'<div class="added"><b class="lbl">Extra context (added, not from the lecture)</b>'
                         f'{_fmt(lesson["added_context"])}</div>')
        full = lesson.get("full") or lesson.get("explanation")
        if full:
            parts.append(f'<details class="full"><summary>Full explanation (everything that was said)</summary>'
                         f'<div>{_fmt(full)}</div></details>')
        if m.text:
            parts.append(f'<details><summary>Exact words ({_ts(m.start)}-{_ts(m.end)})</summary>'
                         f'<p class="said">{html.escape(m.text)}</p></details>')
    elif m.text:
        parts.append(f'<p class="said">{html.escape(m.text)}</p>')

    if m.revisit_of:
        parts.append('<div class="note">Same picture as earlier, shown again.</div>')
    if m.alt_images:
        n = len(m.alt_images)
        parts.append(f'<details><summary>{n} other frame{"s" if n != 1 else ""} of this</summary>'
                     '<div class="strip">' + "".join(f'<img src="{i}" loading="lazy">' for i in m.alt_images)
                     + "</div></details>")
    return f'<section class="m {m.kind}" id="{m.id}">{"".join(parts)}</section>'


def _overview(outline: dict | None) -> str:
    if not outline:
        return ""

    def lst(key: str, title: str) -> str:
        items = [i for i in outline.get(key, []) if i]
        if not items:
            return ""
        return f"<h3>{title}</h3><ul>" + "".join(f"<li>{_inline(i)}</li>" for i in items) + "</ul>"
    return ('<div class="overview">'
            f'<div>{_inline(outline.get("summary", ""))}</div>'
            + lst("key_ideas", "Key ideas") + lst("prerequisites", "Assumes you know")
            + (f'<h3>Pitched at</h3><div>{_inline(outline["level"])}</div>' if outline.get("level") else "")
            + "</div>")


def _mermaid_label(s) -> str:
    s = re.sub(r'["\[\]{}()<>|#;`]', " ", str(s or "")).strip()
    return re.sub(r"\s+", " ", s)[:60] or "?"


def _memory_map(outline: dict | None) -> str:
    mm = (outline or {}).get("memory_map") or {}
    nodes = [n for n in mm.get("nodes", []) if isinstance(n, dict) and n.get("id")]
    if len(nodes) < 2:
        return ""
    ids = {}
    for i, n in enumerate(nodes):
        ids[str(n["id"])] = f"N{i}"
    shape = {"core": ('(["', '"])'), "number": ('[/"', '"/]'), "example": ('("', '")')}
    lines = ["flowchart LR"]
    for n in nodes:
        a, b = shape.get(n.get("kind"), ('["', '"]'))
        lines.append(f'  {ids[str(n["id"])]}{a}{_mermaid_label(n.get("label"))}{b}')
    for e in mm.get("edges", []):
        f, t = ids.get(str(e.get("from"))), ids.get(str(e.get("to")))
        if f and t:
            lab = _mermaid_label(e.get("label")) if e.get("label") else ""
            lines.append(f'  {f} -->|"{lab}"| {t}' if lab else f"  {f} --> {t}")
    core = [ids[str(n["id"])] for n in nodes if n.get("kind") == "core"]
    if core:
        lines.append("  classDef core stroke-width:3px")
        lines.append(f"  class {','.join(core)} core")
    src = html.escape("\n".join(lines), quote=False)
    return f'<div class="mapbox"><h2>Memory map</h2><pre class="mermaid">{src}</pre></div>'


def num_tex(v) -> str:
    """3 significant figures; scientific notation for very big or small numbers."""
    if not isinstance(v, (int, float)) or v != v:
        return "?"
    r = float(f"{v:.3g}")
    if r == 0 or 0.01 <= abs(r) < 1000:
        return f"{r:g}"
    if 1000 <= abs(r) < 1e5:
        return f"{r:,.0f}".replace(",", "{,}")
    m, e = f"{r:.2e}".split("e")
    return f"{m}\\times10^{{{int(e)}}}"


BADGE = {"checked": ("ok", "arithmetic checked"), "corrected": ("fix", "arithmetic corrected by lumen"),
         "unchecked": ("un", "not auto-checked")}


def exam_html(pack: dict | None, where: str = "") -> str:
    """Formulas, key numbers and worked numericals for one lecture."""
    if not pack:
        return ""
    out = []
    for f in pack.get("formulas", []):
        syms = "".join(f'<div>{_tex(s.get("symbol"), False)}</div><div>{_inline(s.get("meaning"))}'
                       f'{" <span class=u>(" + _inline(s["units"]) + ")</span>" if s.get("units") else ""}</div>'
                       for s in f.get("symbols", []) if s.get("symbol"))
        out.append(f'<div class="fcard"><h4>{_inline(f.get("name"))}{where}</h4>{_tex(f.get("latex"), True)}'
                   + (f'<div class="syms">{syms}</div>' if syms else "")
                   + (f'<p><b>Use it when:</b> {_inline(f["use"])}</p>' if f.get("use") else "")
                   + (f'<p class="warn"><b>Watch out:</b> {_inline(f["watch_out"])}</p>' if f.get("watch_out") else "")
                   + "</div>")
    nums = [k for k in pack.get("key_numbers", []) if k.get("what")]
    if nums:
        out.append('<div class="fcard"><h4>Numbers worth memorising' + where + '</h4><ul>'
                   + "".join(f'<li>{_inline(k["what"])}: <b>{_inline(k.get("value"))}</b></li>' for k in nums)
                   + "</ul></div>")
    for n in pack.get("numericals", []):
        steps = []
        for s in n.get("steps", []):
            say = _inline(s.get("say"))
            if isinstance(s.get("value"), (int, float)):
                say += f' <span class="val">= \\({num_tex(s["value"])}\\) {_inline(s.get("units"))}</span>'
            steps.append({"say": "", "latex": s.get("latex", ""), "_html": say})
        a = n.get("answer") or {}
        result = f'{num_tex(a.get("value"))}\\ \\text{{{a.get("units", "")}}}' if a else ""
        cls, label = BADGE.get(n.get("status"), BADGE["unchecked"])
        box = _stepper("Worked solution", "", [], steps, "", result, n.get("check", ""))
        out.append(f'<div class="ncard"><div class="nhead"><span class="tag">{_inline(n.get("level", "exam"))}</span>'
                   f'<b>{_inline(n.get("title"))}</b><span class="badge {cls}">{label}</span></div>'
                   f'<p class="q">{_inline(n.get("question"))}</p>{box}</div>')
    return "".join(out)


def questions_html(qs: list | None) -> str:
    """Canvas's own check questions, answer hidden until tapped."""
    if not qs:
        return ""
    out = ['<h2 class="exh">Canvas check questions</h2>']
    for i, q in enumerate(qs, 1):
        opts = "".join(f"<li>{_inline(a['text'])}</li>" for a in q.get("answers", []))
        right = [a for a in q.get("answers", []) if a.get("correct")]
        ans = "".join(f"<p><b>{_inline(a['text'])}</b>{(' ' + _inline(a['why'])) if a.get('why') else ''}</p>"
                      for a in right)
        img = f'<p class="note">(The question shows an image: {_inline(q["image"])})</p>' if q.get("image") else ""
        out.append(f'<div class="fcard"><h4>Question {i}</h4><p>{_inline(q.get("q"))}</p>{img}'
                   f'<ul>{opts}</ul><details><summary>Show answer</summary>{ans}</details></div>')
    return "".join(out)


def render(manifest: Manifest, lecture_dir: Path, lessons: dict | None = None, exam: dict | None = None,
           questions: list | None = None) -> Path:
    _ensure_static(lecture_dir.parent)
    lessons = lessons or {}
    outline = lessons.get("outline")
    titles = {x.get("id"): x.get("title", "") for x in (outline or {}).get("moments", [])}
    taught = lessons.get("moments", {})

    body = [_moment_html(m, taught.get(m.id), titles.get(m.id, "")) for m in manifest.moments]

    counts = {k: sum(1 for m in manifest.moments if m.kind == k) for k in KIND_LABEL}
    summary = " · ".join(f"{v} {KIND_LABEL[k].lower()}{'s' if v != 1 else ''}" for k, v in counts.items() if v)
    taught_n = sum(1 for m in manifest.moments if m.id in taught)
    status = (f" · lessons for {taught_n}/{len(manifest.moments)} moments" if lessons else "")
    hook = f'<p class="hook">{_inline(outline["hook"])}</p>' if (outline or {}).get("hook") else ""
    mmap = _memory_map(outline)

    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(manifest.title)}</title><style>{CSS}</style>{HEAD_JS}</head><body><main>
<p class="crumb" id="crumb"><a href="../index.html">All lectures</a></p>
<div class="navbar"></div>
<h1>{html.escape(manifest.title)}</h1>
<p class="sub">{html.escape(manifest.channel)} · {_ts(manifest.duration)} · {len(manifest.moments)} moments ({summary}) · words from {html.escape(manifest.transcript_source or 'nowhere yet')}{status}</p>
{hook}
{_overview(outline)}
{''.join(body)}
{mmap}
{questions_html(questions)}
{('<h2 class="exh">Exam practice</h2>' + exam_html(exam)) if exam else ''}
<div class="navbar bottom"></div>
</main>{STEPPER_JS}{NAV_JS}{MERMAID_JS if mmap else ''}</body></html>"""
    out = lecture_dir / "index.html"
    out.write_text(page)
    return out
