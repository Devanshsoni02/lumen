"""Exam pack: for each lecture, every formula (symbols, units, when to use it) and
worked numericals. One Gemini request per lecture, cached in exam.json.

Gemini is bad at arithmetic with powers of ten, so every step and every answer
comes with a `calc` expression. We evaluate those ourselves with real constants
and fix any number the model got wrong.
"""

from __future__ import annotations

from .manifest import read_json, write_json

import ast
import hashlib
import json
import math
from pathlib import Path

# SI values (CODATA 2018 / IAU 2015). Names the model may use inside `calc`.
CONSTANTS = {
    "G": (6.674e-11, "G", "gravitational constant", "N m² kg⁻²"),
    "c": (2.998e8, "c", "speed of light", "m s⁻¹"),
    "h": (6.626e-34, "h", "Planck constant", "J s"),
    "k_B": (1.381e-23, "k_B", "Boltzmann constant", "J K⁻¹"),
    "sigma": (5.670e-8, "\\sigma", "Stefan-Boltzmann constant", "W m⁻² K⁻⁴"),
    "b_wien": (2.898e-3, "b", "Wien's constant", "m K"),
    "m_p": (1.673e-27, "m_p", "proton mass", "kg"),
    "m_e": (9.109e-31, "m_e", "electron mass", "kg"),
    "M_sun": (1.989e30, "M_\\odot", "mass of the Sun", "kg"),
    "R_sun": (6.957e8, "R_\\odot", "radius of the Sun", "m"),
    "L_sun": (3.828e26, "L_\\odot", "luminosity of the Sun", "W"),
    "T_sun": (5772.0, "T_\\odot", "surface temperature of the Sun", "K"),
    "M_earth": (5.972e24, "M_\\oplus", "mass of the Earth", "kg"),
    "R_earth": (6.371e6, "R_\\oplus", "radius of the Earth", "m"),
    "AU": (1.496e11, "\\text{AU}", "astronomical unit", "m"),
    "ly": (9.461e15, "\\text{ly}", "light-year", "m"),
    "pc": (3.086e16, "\\text{pc}", "parsec", "m"),
    "yr": (3.156e7, "\\text{yr}", "year", "s"),
    "day": (86400.0, "\\text{day}", "day", "s"),
}
FUNCS = {"sqrt": math.sqrt, "log10": math.log10, "ln": math.log, "exp": math.exp,
         "sin": math.sin, "cos": math.cos, "tan": math.tan, "asin": math.asin,
         "acos": math.acos, "atan": math.atan, "radians": math.radians,
         "degrees": math.degrees, "abs": abs}
NAMES = {k: v[0] for k, v in CONSTANTS.items()} | {"pi": math.pi, "e": math.e}

SYSTEM = """You are an expert ASTR1001 tutor building an exam pack for ONE recorded lecture.
You get the lecture's lessons and transcript. Reply with JSON only:
{
  "formulas": [{"name": "short name", "latex": "LaTeX", "symbols": [{"symbol": "LaTeX", "meaning": "...", "units": "..."}],
                "use": "when you'd use it in an exam", "watch_out": "the classic mistake with it", "moment": "m003"}],
  "key_numbers": [{"what": "a number from the lecture worth memorising", "value": "with units"}],
  "numericals": [{
    "title": "short title", "level": "warm-up" or "exam",
    "question": "a self-contained exam-style question with all needed values",
    "formula": "name of the formula it uses",
    "steps": [{"say": "plain words for this step", "latex": "the maths, or empty",
               "calc": "expression giving this step's number, or empty", "value": number or null, "units": "..."}],
    "answer": {"calc": "expression for the final number", "value": number, "units": "...", "sig_figs": 3},
    "check": "one line: does the answer make sense?"
  }]
}

Rules:
- formulas: every formula used, derived or stated in the lecture (and only those). Define every symbol with units.
- numericals: 2-6, mixing warm-ups and exam-level, built on THIS lecture's formulas and numbers. For a purely
  conceptual lecture, give 0-2 order-of-magnitude estimates using numbers the lecturers mentioned.
- Each step adds one thing, like a tutor at a board. Convert units in their own step.
- "calc" is a plain arithmetic expression in Python syntax that evaluates to the number in the stated units.
  Use SI numbers (scientific notation like 3.0e8) and ONLY these names: CONSTNAMES, pi, and functions
  sqrt, log10, ln, exp, sin, cos, tan, asin, acos, atan, radians, degrees, abs. No variables, no other names.
  Example: Earth's orbital speed in km/s -> "sqrt(G*M_sun/AU)/1000".
- Plain words, no filler. Keep LaTeX without dollar signs."""


def evaluate(expr: str) -> float:
    """Safe calculator: numbers, + - * / **, allowed names and functions. Nothing else runs."""
    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name) and node.id in NAMES:
            return NAMES[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            v = ev(node.operand)
            return -v if isinstance(node.op, ast.USub) else v
        if isinstance(node, ast.BinOp):
            a, b = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Add):
                return a + b
            if isinstance(node.op, ast.Sub):
                return a - b
            if isinstance(node.op, ast.Mult):
                return a * b
            if isinstance(node.op, ast.Div):
                return a / b
            if isinstance(node.op, ast.Pow):
                return a ** b
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in FUNCS and not node.keywords):
            return float(FUNCS[node.func.id](*[ev(a) for a in node.args]))
        raise ValueError(f"not allowed: {ast.dump(node)[:60]}")
    return ev(ast.parse(expr.replace("^", "**"), mode="eval"))


def check(item: dict) -> dict:
    """Recompute every step and the answer. Marks each as checked, corrected or unchecked."""
    for s in item.get("steps", []) + [item.get("answer") or {}]:
        expr = str(s.get("calc") or "").strip()
        if not expr:
            continue
        try:
            got = evaluate(expr)
        except Exception:  # noqa: BLE001 - bad expression, overflow, domain error...
            s["status"] = "unchecked"
            continue
        said = s.get("value")
        wrong = not isinstance(said, (int, float)) or abs(got - said) > 0.05 * max(abs(got), 1e-300)
        s["status"] = "corrected" if wrong and isinstance(said, (int, float)) else "checked"
        s["model_value"] = said
        s["value"] = got
    ans = item.get("answer") or {}
    item["status"] = ans.get("status", "unchecked")
    if any(s.get("status") == "corrected" for s in item.get("steps", [])):
        item["status"] = "corrected"
    return item


def build(manifest, lecture_dir: Path, teacher, lessons: dict) -> dict | None:
    """Make (or load from cache) this lecture's exam pack."""
    out = lecture_dir / "exam.json"
    parts = [f"Lecture: {manifest.title}"]
    outline = lessons.get("outline") or {}
    titles = {x.get("id"): x.get("title", "") for x in outline.get("moments", [])}
    for m in manifest.moments:
        les = lessons.get("moments", {}).get(m.id) or {}
        d = les.get("derivation") or {}
        eqs = [e.get("latex") for e in les.get("equations", []) if isinstance(e, dict)]
        parts.append(f"\n=== {m.id}: {titles.get(m.id, '')} ===\nLesson: {les.get('full') or les.get('explanation', '')}")
        if eqs:
            parts.append("Equations: " + " ; ".join(x for x in eqs if x))
        if isinstance(d, dict) and d.get("result"):
            parts.append(f"Derivation result: {d['result']}")
        parts.append(f"Transcript: {m.text}")
    qfile = lecture_dir / "canvas_questions.json"
    if qfile.exists():  # what the course itself asks about this video: weight the pack towards it
        parts.append("\nThe course's own check questions for this video (make sure the pack covers these ideas):")
        for q in read_json(qfile, []):
            right = "; ".join(a["text"] for a in q.get("answers", []) if a.get("correct"))
            parts.append(f"- {q.get('q')} (answer: {right})")
    prompt = "\n".join(parts)
    key = hashlib.sha256(("exam-v1" + prompt).encode()).hexdigest()[:16]
    old = read_json(out) or {}
    if old.get("_key") == key:
        return old

    from .teach import QuotaExhausted, Truncated
    print("  exam pack (formulas + numericals) ...")
    system = SYSTEM.replace("CONSTNAMES", ", ".join(CONSTANTS))
    try:
        pack = teacher.ask([prompt], system)
    except (QuotaExhausted, Truncated, RuntimeError) as e:
        print(f"  exam pack skipped for now ({type(e).__name__}); rerun later")
        return None
    pack["numericals"] = [check(n) for n in pack.get("numericals", []) if isinstance(n, dict)]
    fixed = sum(n.get("status") == "corrected" for n in pack["numericals"])
    print(f"  {len(pack.get('formulas', []))} formulas, {len(pack['numericals'])} numericals"
          + (f" ({fixed} with arithmetic fixed)" if fixed else ""))
    pack["_key"] = key
    write_json(out, pack)
    return pack
