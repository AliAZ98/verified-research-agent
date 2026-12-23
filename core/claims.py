"""Does the cited source support the claim? Used by core/verification.py; compares with stored tool output only.

Without a model: numbers that no tool returned (`missing`), numbers or units that the cited source does not give
(`elsewhere`), and "best / highest / longest" values that the evidence exceeds. With one short model call (`judge`): is
the cited source about the subject of the claim at all?

This compares numbers and subjects. It does not prove a claim: a wrong statement without a number or a name, or a right
number in the wrong place, passes.
"""

from __future__ import annotations

import ast
import builtins
import re
from dataclasses import dataclass, field
from datetime import date
from math import log
from typing import Callable, Iterable

from core.observation import Observation, Source

CITATION_GROUP = re.compile(r"\[(S\d+[^\[\]]{0,80})\]")
CITATION_ITEM = re.compile(r"\bS(\d+)(?:\s*(?:-|–|to)\s*S?(\d+))?\b")
_START = re.compile(r"^[ \t]*\[(S\d+)\]", re.M)
_SUPER = "⁰¹²³⁴⁵⁶⁷⁸⁹⁻"
_NOISE = re.compile(rf"https?://\S+|\b10\.\d{{4,9}}/\S+|\b\d{{4}}\.\d{{4,5}}v\d+\b|\barxiv[:\s]*\d{{4}}\.\d{{4,5}}"
                    rf"|\b10[{_SUPER}]+"
                    r"|\b\d+\s*[,:]\s*\d+\s*[–-]\s*\d+\s*\(\d{4}\)"  # volume, pages (year)
                    r"|\b(?:code|id|identifier)\s*(?:(?:is|was|no\.|number)\s+|[:#]\s*)?\d+\b(?!\.\d|\s?%)", re.I)  # "the code was 589"
# 1.43×10⁻³, 1.43 x 10-3 (from a PDF), 1.43 \\times 10^{-3}, 1.43e-3. The exponent is kept as "em3", which no pattern reads.
_POWER = re.compile(rf"(?<=\d)(\(\d+\)|\s*±\s*[\d.]+)?\)?(?:\s*(?:[×x*·⋅]|\\times|\\cdot)\s*10\s*(?:\^\s*([+−–-]?\s?\d+)|"
                    rf"([−–-]\s?\d+)|([{_SUPER}]+))|e([+-]\d+))")
_EXPONENT = re.compile(r"e([pm])(\d+)")
_FROM_SUPER = str.maketrans(_SUPER + "−–", "0123456789---")
# Numbers of a claim that are part of a name or a label: COVID-19, GPT-3.5, Table 14, Section 5.4, 95% CI.
_LABEL = re.compile(r"\b9[059]\s?%\s*(?=CI\b|CrI\b|confidence\b|credible\b)|\b(?:tables?|fig(?:ures?|s?\.)|sections?|sec\.|chapters?|equations?|eqs?\.|appendix|pages?|pp?\.|volume|vol\.|"
                    r"version)\s*\d+(?:\.\d+)*\b(?![\d.]*\s?%)|\b[A-Za-z]+[-‑]\d+(?:\.\d+)?\b(?![\d.]*\s?%)", re.I)
_UNCERTAINTY = re.compile(r"(?<![\w.])\d+(?:\.(\d+))?\((\d{1,3})\)")   # 38(63) is 38 ± 63, 2.14(13) is 2.14 ± 0.13
_GROUPED = re.compile(r"(?<![\d.,])\d{1,3}(?:[,\u00a0\u2009\u202f ]\d{3})+(?![\d,])")
_NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?!\d)")
_WORDS = dict(zip("one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
                  "seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred".split(),
                  [*range(1, 21), 30, 40, 50, 60, 70, 80, 90, 100]))
_WORD = re.compile(r"\b(" + "|".join(_WORDS) + r")\b", re.I)
_WORD_NUMBER = re.compile(r"\b(?:a hundred|" + "|".join(_WORDS) + r")(?:(?:[\s-]+|\s+and\s+)(?:" + "|".join(_WORDS)
                          + r"|thousand)\b)+", re.I)   # twenty-five, two hundred and fifty
_FRACTION = re.compile(r"\b(?:(a|one|two|three|four)[\s-]+)?(half|halves|halved|thirds?|quarters?|fifths?|tenths?|doubled|doubling|"
                       r"tripled)\b", re.I)
_PARTS = {"hal": 2, "thi": 3, "qua": 4, "fif": 5, "ten": 10}
# "9 out of 10", "9 of the 10" and 9/10 are 90%
_SHARE = re.compile(r"(?<![\w.,/])(\d+)(?:\s?/\s?|\s+(?:(?:out\s+)?of(?:\s+the)?|in)\s+)(\d+)(?![\w,/]|\.\d)")
# "from 72.5 points to 60" is a fall of 12.5, or 17.2%
_CHANGE = re.compile(r"\b(?:from|between)\s+(\d+(?:\.\d+)?)(?![\d.]*\d)(?:[^.;\n]|\.(?=\d)){0,45}?\s(?:to|and)\s+(\d+(?:\.\d+)?)", re.I)
_PERIOD = re.compile(r"\b((?:19|20)\d\d)(?:\s?[–-]\s?|\s+to\s+)((?:19|20)\d\d)\b")
_RATIO = re.compile(r"(?:\b(?:a?HR|RR|IRR)\b|\bratio\b)[^.\d\n]{0,20}(0\.\d+)")   # a hazard ratio of 0.75 is 25% less
_SCALES = {"thousand": 1e3, "k": 1e3, "million": 1e6, "mn": 1e6, "m": 1e6, "billion": 1e9, "bn": 1e9, "b": 1e9,
           "trillion": 1e12}
_SCALE = re.compile(r"[\s-]?(thousand|million|billion|trillion|bn|mn)\b|([KMB])\b", re.I)
# A claim that names one of these units may give a value of the source converted: °C and °F, or by a factor.
_DEGREES = re.compile(r"°\s?[CF]\b|\b(fahrenheit|celsius)\b", re.I)
_FACTORS = ((re.compile(r"\b(mph|mi|miles?|km|km/h)\b", re.I), 1.609344),
            (re.compile(r"\b(ft|feet|foot|metres?|meters?)\b", re.I), 0.3048),
            (re.compile(r"\b(lbs?|pounds?|kg)\b", re.I), 0.45359237), (re.compile(r"\b(inch|inches|cm)\b", re.I), 2.54))
_PERCENT = re.compile(r"\s?(?:%|per\s?cent\b)", re.I)
_ABOUT = re.compile(r"(~|≈|∼|>|<|≥|≤|\b(about|around|approximately|roughly|nearly|almost|over|than|exceeding|to))\s*$",
                    re.I)


@dataclass
class Number:
    value: float
    decimals: int
    percent: bool
    about: bool
    text: str
    scale: float = 1  # 84.6 million


@dataclass
class Claim:
    text: str
    ids: list[str]
    head: str = ""
    missing: list[str] = field(default_factory=list)
    elsewhere: dict[str, list[str] | None] = field(default_factory=dict)  # []: with another unit; None: in no source


def cited_ids(text: str) -> list[str]:
    """The source ids an answer cites, in order: [S1], [S1, S2], [S1; S3], [S1-S3] and [S2, p. 4]."""
    ids = []
    for group in CITATION_GROUP.findall(text):
        for first, last in CITATION_ITEM.findall(group):
            a, b = int(first), int(last or first)
            ids += [f"S{n}" for n in (range(a, b + 1) if a <= b <= a + 50 else (a, b))]
    return list(dict.fromkeys(ids))


def evidence(o: Observation) -> str:
    """A tool result without the agent's own query, which search tools repeat in quotes in the first line."""
    first, newline, rest = o.data.partition("\n")
    for name in ("query", "looking_for"):
        raw = str(o.arguments.get(name) or "")
        if not raw.strip():
            continue
        if len(raw) >= 300:  # recorded arguments are cut at 300 characters: drop the rest of the line
            first = first.partition(f"'{raw}")[0]
        else:
            first = first.replace(f"'{raw}'", " ")
    return first + newline + rest


# ---- numbers -------------------------------------------------------------------------------------------------------
def _exponent(m: re.Match) -> str:
    power = re.sub(r"\s|\+", "", next(g for g in m.groups()[1:] if g).translate(_FROM_SUPER))
    mark = f"e{'m' if power.startswith('-') else 'p'}{power.strip('-')[:2] or 0} "
    return mark + (f"{m.group(1)}{mark}" if "±" in (m.group(1) or "") else "")   # (1.43 ± 0.03) × 10⁻³


def _plain(text: str) -> str:
    text = re.sub(r"</?su[bp]>", "", CITATION_GROUP.sub(" ", text))
    text = re.sub(r"(?<=\d)_\{", " {", text)          # 75.3_{-1.2}^{+1.3}
    text = re.sub(r"([_^])\{([^{}]*)\}", lambda m: m.group(1).strip("_") + m.group(2), text)   # $T_{80}$ is T80
    text = _NOISE.sub(" ", _POWER.sub(_exponent, text))
    text = re.sub(r"(?<![\w.])\.(?=\d)", "0.", text)   # P < .001
    text = re.sub(r"(?<=\d)·(?=\d)", ".", text)      # 0·96 in The Lancet
    text = re.sub(r"(?<=\d)\(\d+\)", "", text)       # 2.14(13)
    return re.sub(r"[*_`$\\]", "", text)


def join_thousands(text: str) -> str:
    """25,871 and 25 871 as 25871."""
    return _GROUPED.sub(lambda m: re.sub(r"\D", "", m.group()), text)


def _word_value(words: str) -> int:
    total = current = 0
    for w in re.findall(r"[a-z]+", words.lower()):
        if w == "hundred":
            current = max(1, current) * 100
        elif w == "thousand":
            total, current = total + max(1, current) * 1000, 0
        else:
            current += _WORDS.get(w, 0)
    return total + current


def _from_words(text: str) -> list[Number]:
    """What the words of a source say in numbers: eight, twenty-five, one-third (33%), halved (50%), 9 out of 10 (90%), a hazard
    ratio of 0.75 (25%), and the difference in "from 72.5 to 60"."""
    out = [Number(float(_WORDS[w.lower()]), 0, False, False, w) for w in _WORD.findall(text)]
    out += [Number(float(_word_value(w)), 0, False, False, w) for w in _WORD_NUMBER.findall(text)]
    for count, part in _FRACTION.findall(text):
        size = _PARTS.get(part[:3].lower())
        if size == 2 or size and count:
            share = {"two": 2, "three": 3, "four": 4}.get(count.lower(), 1) / size
        elif size:
            continue                                 # the third trial
        else:
            share = 1 if part.lower().startswith("doubl") else 2
        out.append(Number(share * 100, 6, True, False, part))
    digits = _WORD.sub(lambda m: str(_WORDS[m.group().lower()]), text)
    out += [Number(100 * int(a) / int(b), 6, True, False, f"{a}/{b}") for a, b in _SHARE.findall(digits)
            if 0 < int(a) < int(b) and not 1900 <= int(b) <= 2100]
    for a, b in ((float(a), float(b)) for a, b in _CHANGE.findall(text) + _PERIOD.findall(text)):
        out.append(Number(round(abs(a - b), 6), 6, False, False, ""))
        if a and not 1900 <= a <= 2100:
            out.append(Number(abs(a - b) / a * 100, 6, True, False, ""))
    return out + [Number(100 - 100 * float(r), len(r) - 2, True, False, r) for r in _RATIO.findall(text)]


def numbers(text: str, evidence: bool = False) -> list[Number]:
    out = []
    for decimals, digits in _UNCERTAINTY.findall(text) if evidence else ():
        out += [Number(int(digits), 0, False, False, digits),
                Number(int(digits) / 10 ** len(decimals), len(decimals), False, False, digits)]
    text = _plain(text)
    joined = join_thousands(text)
    for t in (joined, text) if evidence and joined != text else (joined,):   # "30 200" can be one number or two
        for m in _NUMBER.finditer(t):
            s, end, scale = m.group(), m.end(), 1.0
            if power := _EXPONENT.match(t, end):
                end, scale = power.end(), 10.0 ** (int(power.group(2)) * (-1 if power.group(1) == "m" else 1))
            elif word := _SCALE.match(t, end):
                scale = _SCALES[(word.group(1) or word.group(2)).lower()]
            out.append(Number(float(s), len(s.partition(".")[2]), _PERCENT.match(t, end) is not None,
                              bool(_ABOUT.search(t[max(0, m.start() - 16):m.start()])), s, scale))
    return out + _from_words(text) if evidence else out


def claim_numbers(text: str) -> list[Number]:
    """The numbers that a claim states, without those in names and labels."""
    return numbers(_LABEL.sub(" ", _plain(text)))


def worth_checking(n: Number) -> bool:
    """Not small counts and years: they are often not facts from a source (list numbers, "two trials", dates)."""
    return n.decimals > 0 or n.percent or not (n.value <= 12 or 1900 <= n.value <= 2100)


def forecast(n: Number, claim: str) -> bool:
    """A year in the future is a result ("collapse in 2057"), other years are often dates of publication. 2050 and 2100 also stand for
    "the middle" and "the end of the century". "2,057 patients" and "2057 patients" are no years."""
    return (not n.decimals and not n.percent and n.scale == 1 and date.today().year < n.value < 2100 and n.value % 50 != 0
            and re.search(rf"\b{n.text}\b", claim) is not None and not _units_of(claim, n.value) - {None})


def _given(n: Number, evidence: Iterable[Number]) -> bool:
    zeros = len(n.text) - len(n.text.rstrip("0")) if not n.decimals else 0
    share = 0.04 if len(n.text) - zeros > 1 else 0.02
    slack = min(share * n.value, 0.5 * 10 ** zeros) if zeros and n.value >= 100 else 0   # 1,301 written as 1,300
    slack = max(slack, 0.05 * n.value if n.about else 0, 1e-9)
    rounded = 0.5 * 10 ** -n.decimals + 1e-9
    for e in evidence:
        gap = abs(e.value - n.value)
        if n.scale != 1 != e.scale != n.scale:
            pass                                     # 3.4e-3 is not 3.4e-5
        elif gap <= slack or (gap <= rounded and e.decimals > n.decimals):
            return True
        if n.percent != e.percent or n.scale != e.scale:   # 0.62% and 0.0062; 84,552,242 and 84.6 million; 0.143% and 1.43e-3
            unit = n.scale * (0.01 if n.percent else 1)
            if abs(e.value * e.scale * (0.01 if e.percent else 1) - n.value * unit) <= 0.5001 * 10 ** -n.decimals * unit:
                return True
    return False


def _computed(n: Number, others: list[Number], before: list[Number] = ()) -> bool:
    """The sum, difference, product, ratio or percentage change of two other numbers of the same claim. For `before`, the
    numbers of the claim before it, more can match by chance: only a percentage change, or a number of three digits."""
    values, slack = [o.value for o in others if o is not n][:40], 0.5 * 10 ** -n.decimals + 1e-9
    if n.percent and any(0 < v < 2 and abs(abs(1 - v) * 100 - n.value) <= slack for v in values):
        return True                                  # 25% (HR 0.75)
    for i, a in enumerate(values):
        for b in values[i + 1:]:
            options = [abs(a - b), a + b, a * b]
            for x, y in ((a, b), (b, a)):
                options += [x / y, x / y * 100, abs(x - y) / y * 100] if y else []
            if any(abs(o - n.value) <= slack for o in options):
                return True
    if not before:
        return False
    if n.percent and any(y and x != y and abs(abs(x - y) / y * 100 - n.value) <= slack
                         for x in (o.value for o in before[:6]) for y in (o.value for o in before[:6])):
        return True
    digits = n.text.replace(".", "").strip("0") if n.decimals else n.text.rstrip("0")
    return len(digits) >= 3 and _computed(n, [*others, *before[:12]])


def year_spans(answer: str, task: str) -> set[int]:
    """Periods between two years: "32 years" for 1990 to 2022. Between years of the answer only if it calls them years."""
    years = lambda t: {int(n.value) for n in numbers(t) if 1900 <= n.value <= 2100 and not n.decimals}
    spans = lambda ys: {abs(a - b) for a in ys for b in ys}
    said = {int(n) for n in re.findall(r"\b(\d{2,3})[\s-]*(?:years?|yrs?)\b", _plain(answer))}
    return spans(years(task)) | spans(years(f"{answer} {task}")) & said


_YEARLY = re.compile(r"\b(?:per|a|each|every) year\b|\bannual|\byearly\b|\bCAGR\b", re.I)


def _yearly(n: Number, claim: str, others: list[Number], spans: set[int]) -> bool:
    """The average change per year between two numbers of the answer over a period that it gives."""
    if not n.percent or not _YEARLY.search(claim):
        return False
    values, slack = list({o.value for o in others if o.value > 0 and not 1900 <= o.value <= 2100})[:12], 0.5 * 10 ** -n.decimals
    return any(abs(abs(rate) * 100 - n.value) <= slack + 1e-9 for x in values for y in values if x != y for s in spans if s
               for rate in ((y / x) ** (1 / s) - 1, log(y / x) / s, (y - x) / x / s))


def _converted(n: Number, claim: str, evidence: list[Number]) -> bool:
    """Is this a number of the evidence in another unit that the claim names?"""
    if n.percent:
        return False
    ways = [lambda v: v * 9 / 5 + 32, lambda v: (v - 32) * 5 / 9,
            lambda v: v * 9 / 5, lambda v: v * 5 / 9] if _DEGREES.search(claim) else []   # the last two for a difference
    for unit, factor in _FACTORS:
        if unit.search(claim):
            ways += [lambda v, f=factor: v * f, lambda v, f=factor: v / f]
    # 269 m can be 882 or 883 feet, because 269 is rounded itself
    slack = lambda way, e: min(abs(way(e.value + 0.5 * 10 ** -e.decimals) - way(e.value)), 0.002 * n.value)
    return any(abs(way(e.value) - n.value) <= 0.5 * 10 ** -n.decimals + slack(way, e) + 1e-9 for way in ways for e in evidence)


# Units of one kind: "24 months" for two years, "715 minutes" for 11 hours 55 minutes, "570 kg" for 0.57 tonnes.
_SIZES = {"time": {"ms": 1e-3, "second seconds sec": 1, "min minute minutes": 60, "h hr hrs hour hours": 3600, "day days": 86400,
                   "week weeks": 604800, "month months": 2629800, "year years yr yrs": 31557600},
          "mass": {"mg": 1e-3, "g": 1, "kg": 1e3, "tonne tonnes": 1e6},
          "length": {"nm": 1e-9, "µm μm": 1e-6, "mm": 1e-3, "cm": 1e-2, "m": 1, "km": 1e3}}
_SIZE = {name: (kind, factor) for kind, units in _SIZES.items() for names, factor in units.items() for name in names.split()}
_MEASURE = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)[\s-]?(" + "|".join(sorted(_SIZE, key=len, reverse=True)) + r")\b")


def measures(text: str) -> list[tuple[str, float, float, str]]:
    """(kind, size, size of the unit, number as written) of quantities such as "1.5 years"; "11 hours and 55 minutes" also as one."""
    text = _WORD_NUMBER.sub(lambda m: str(_word_value(m.group())), join_thousands(_plain(text)))
    text = _WORD.sub(lambda m: str(_WORDS[m.group().lower()]), text)
    out, last, end = [], None, 0
    for m in _MEASURE.finditer(text):
        kind, unit = _SIZE[m.group(2)]
        new = (kind, float(m.group(1)) * unit, unit, m.group(1))
        out.append(new)
        if last and last[0] == kind and last[2] > unit and re.fullmatch(r",?\s*(?:and\s*)?", text[end:m.start()]):
            out.append((kind, last[1] + new[1], 0, ""))
        last, end = new, m.end()
    return out


def _resized(n: Number, claim: list[tuple[str, float, float, str]], evidence: list[tuple[str, float, float, str]]) -> bool:
    """Is this measure of the claim one of the evidence in another unit? Six months can be 180 to 184 days."""
    def close(size: float, unit: float, other: float, its_unit: float) -> bool:
        calendar = 0.015 * other if max(unit, its_unit) in (_SIZE["month"][1], _SIZE["year"][1]) else 0
        return unit != its_unit and abs(size - other) <= max(0.5 * 10 ** -n.decimals * unit * 1.0001, calendar)

    return any(number == n.text and any(kind == k and close(size, unit, s, u) for k, s, u, _ in evidence)
               for kind, size, unit, number in claim)


# Constants that calculations use: hours, days, seconds, bytes.
_CONSTANTS = {24, 30, 52, 60, 365, 365.25, 366, 1024, 3600}
_RUNNERS = {"calculate", "run_python_sandboxed"}  # tools that compute whatever the agent writes


def _literal(value) -> Number:
    text = repr(value)
    return Number(float(value), len(text.partition(".")[2]), False, False, text)


def _in_code(text: str) -> list[Number]:
    return numbers(re.sub(r"[*,]", " ; ", text))


def calculated(steps: Iterable, observations: Iterable[Observation], known: list[Number],
               spans: Iterable[int] = ()) -> list[Number]:
    """Numbers that the agent's code worked out from numbers it was given (`known`). `steps` have the code (`code_action`)
    and what it printed (`observations`).

    The output of a step counts only if every number the agent typed into its calculation is known. A number that it typed
    itself never counts, so printing an invented number, or calculating with one, does not make it evidence. What a
    variable got from an invented number stays unusable in later steps. `spans`: periods in years that may be typed."""
    found: list[Number] = []
    exact = {n.value for n in known}

    def fine(n: Number) -> bool:
        return (not worth_checking(n) or n.value in _CONSTANTS or n.value in spans or re.fullmatch(r"10+(\.0)?", n.text) is not None
                or any(_given(Number(n.value / s, n.decimals, n.percent, False, n.text), known + found)
                       for s in (1, 1e3, 1e6, 1e9) if n.value >= s))

    def add(n: Number) -> None:
        found.append(n)
        if n.decimals and n.value <= 10:             # 0.3748 written as 37.5%
            found.append(Number(n.value * 100, max(0, n.decimals - 2), True, False, n.text))

    for o in observations:
        if o.success and o.tool_name == "calculate":
            expression, _, result = o.data.rpartition(" = ")
            try:
                if all(map(fine, _in_code(expression))):
                    add(_literal(float(result)))
            except ValueError:                       # a list or a complex number
                pass

    unusable, seen, own_functions = set(), set(), set()
    says: dict[str, set[float]] = {}                 # variable -> unknown numbers in its text
    for step in steps:
        try:
            nodes = list(ast.walk(ast.parse(step.code_action or "")))
        except (SyntaxError, ValueError, RecursionError):
            continue
        functions = {n.name for n in nodes if isinstance(n, ast.FunctionDef)}
        own_functions |= functions
        skip, typed, run_names = set(), [], set()
        for n in nodes:
            if isinstance(n, ast.Subscript):         # text[:3000]
                skip |= {id(c) for c in ast.walk(n.slice)}
            elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
                args = [*n.args, *(k.value for k in n.keywords)]
                if n.func.id in _RUNNERS:
                    for c in (c for a in args for c in ast.walk(a)):
                        if isinstance(c, ast.Constant) and isinstance(c.value, str):
                            typed += _in_code(c.value)
                        elif isinstance(c, ast.Name):
                            run_names.add(c.id)
                elif n.func.id not in own_functions and not hasattr(builtins, n.func.id):
                    skip |= {id(a) for a in args}    # a tool's options, such as max_results=20
        texts = [n.value for n in nodes if isinstance(n, ast.Constant) and isinstance(n.value, str)]
        typed += [_literal(n.value) for n in nodes if isinstance(n, ast.Constant) and type(n.value) in (int, float)
                  and id(n) not in skip and abs(n.value) < 1e300]
        typed += [n for t in texts if re.fullmatch(r"\s*[\d.,]+\s*%?\s*", t) for n in numbers(t)]
        names = {n.id for n in nodes if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
        changed = {n.id for n in nodes if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)} | functions
        changed |= names & seen                      # rows.append(...) changes rows
        said = {n.value for t in texts for n in numbers(t) if not fine(n)}.union(*(says.get(v, ()) for v in names))
        bad = bool(names & unusable) or not all(map(fine, typed)) or bool(run_names and said)
        seen |= changed
        unusable = unusable | changed if bad else unusable - changed
        says.update({v: said for v in changed})
        if not bad:
            said |= {n.value for n in typed}
            for n in numbers(step.observations or "", True):
                if n.value not in exact and n.value not in said:
                    add(n)
    return found


# ---- claims and sources --------------------------------------------------------------------------------------------
def split_claims(answer: str) -> list[Claim]:
    """Sentences, list items and table rows with the ids they cite. A line with only a citation belongs to the one before."""
    claims, head, in_code = [], "", False
    for line in answer.split("\n"):
        line = line.strip()
        if line.startswith("```"):
            in_code = not in_code
        if in_code:
            continue
        if line.startswith("#") or re.fullmatch(r"(\d+\.\s*)?\*\*[^*]+\*\*:?", line):
            head = line.strip("#*: ")
            if not CITATION_GROUP.search(line):
                continue
        if not re.search(r"\w", line) or len(cited_ids(line)) > 1 and re.match(r"\W*(sources?|references)\b", line, re.I):
            continue
        for part in [line] if line.startswith("|") else re.split(r"(?<=[.!?])\s+(?=[A-Z*(\"“])", line):
            ids = cited_ids(part)
            rest = re.sub(r"\W|\b(sources?|references?|refs?|see|from)\b", "", CITATION_GROUP.sub("", part), flags=re.I)
            if ids and claims and len(rest) < 4:
                claims[-1].ids += ids
            elif len(rest) > 2:
                claims.append(Claim(part, ids, head))
    return claims


def source_texts(observations: Iterable[Observation], sources: dict[str, Source]) -> dict[str, str]:
    """id -> everything that tools returned about that source (its entry in result lists, the page that was read)."""
    texts = {sid: [s.title or "", s.published or ""] for sid, s in sources.items()}
    for o in observations:
        if not o.success or o.tool_name in _RUNNERS:
            continue
        data = evidence(o)
        marks = [m for m in _START.finditer(data) if m.group(1) in texts]
        if marks and not data[:marks[0].start()].strip() and sources[marks[0].group(1)].kind in ("read", "local"):
            marks = marks[:1]                       # a page: a line such as "[S2] ..." inside it is its own text
        for m, end in zip(marks, [n.start() for n in marks[1:]] + [len(data)]):
            if data[m.end():end] not in texts[m.group(1)]:
                texts[m.group(1)].append(data[m.end():end])
    return {sid: "\n".join(parts) for sid, parts in texts.items()}


def address(url: str) -> str:
    """A link without its form; all links to one arXiv paper (abs, pdf, html, DOI, any version) are the same."""
    url = re.sub(r"^https?://(www\.)?", "", url.lower()).rstrip("/")
    paper = re.match(r"(?:(?:export\.)?arxiv\.org/(?:abs|pdf|html)/|(?:dx\.)?doi\.org/10\.48550/arxiv\.)(\d{4}\.\d{4,5})(?!\d)", url)
    return f"arxiv:{paper.group(1)}" if paper else url


def same_work(sources: dict[str, Source], texts: dict[str, str]) -> dict[str, set[str]]:
    """id -> ids of the same work: equal (or cut) titles, or the PDF link of a paper's record."""
    names = {sid: " ".join(re.findall(r"\w+", (s.title or "").lower())) for sid, s in sources.items()}
    urls: dict[str, str] = {}                        # address -> the first source that has it
    groups = {sid: {sid} for sid in sources}
    pairs = [(a, b) for a in names for b in names if a < b and min(len(names[a].split()), len(names[b].split())) > 4
             and (names[a].startswith(names[b]) or names[b].startswith(names[a]))]
    pairs += [(first, sid) for sid, s in sources.items() if (first := urls.setdefault(address(s.url), sid)) != sid]
    for a, text in texts.items():
        pairs += [(a, urls[address(u)]) for u in re.findall(r"^\s*PDF: (\S+)", text, re.M) if address(u) in urls]
    for a, b in pairs:
        joined = groups[a] | groups[b]
        for sid in joined:
            groups[sid] = joined
    return groups


# ---- units and superlatives --------------------------------------------------------------------------------------
_UNITS = {"hour": "h hr hrs hour hours", "day": "day days", "week": "week weeks", "month": "month months",
          "year": "year years yr yrs", "%": "% percent", "deg": "°C °F K", "mass": "mg g kg µg μg", "length": "mm cm m km nm",
          "speed": "cm/s m/s km/h", "time": "ms s μs µs min minutes seconds", "volt": "V mV", "iu": "IU",
          "people": "patients participants persons people employees subjects individuals workers volunteers adults"}
_KIND = {u.lower(): kind for kind, units in _UNITS.items() for u in units.split()}
_UNIT = re.compile(r"\s?-?(" + "|".join(sorted(map(re.escape, _KIND), key=len, reverse=True)) + r")(?![\w/])", re.I)
_BEST = re.compile(r"\b(best|highest|record|longest|largest|greatest|maximum|lowest|shortest|smallest|minimum)\b"
                   r"((?:[\s-]+[A-Za-z-]+){1,3})", re.I)
_DURATIONS = {"longest", "shortest"}
_LOW = {"lowest", "shortest", "smallest", "minimum"}
_QUANTITY = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s?(%|hours?|days?|weeks?|months?|years?|°C)(?!\w)")
# What may stand between a quantity and its value: "efficiency of 29.15%", "efficacy was about 75%". Anything else, such as "with a
# fill factor of" or "(95% CI", makes it the value of something else.
_LINK = re.compile(r"(?:\s*\([A-Za-z-]{2,8}\))?[\s:=~≈]*(?:(?:values?|of|is|was|were|are|has|have|had|been|be|"
                   r"reached|reaches|reaching|to|at|up|as|high|low|about|"
                   r"around|approximately|nearly|over|above|exceeding|than|more|a|an|the|now)[\s:=~≈]+)*", re.I)
# "after over 3200 hours", "ran for 500 hours", "a test of 1200 hours"; not "heated for 700 hours" or "smoked for 20 years".
_LASTED = re.compile(r"\b(?:after|last(?:ed|ing|s)|exceed(?:ed|ing|s)|(?:ran|run|running|operated|operating|operation|tested|followed|"
                     r"follow-up|stable|continued|continuously)\s+(?:up\s+)?(?:for|of|was|is)|(?:tests?|trials?|runs?|duration|lifetimes?|"
                     r"period|time|follow-up)\s+(?:of|was|is))\s+(?:about|approximately|around|nearly|over|more than|up to|a|an|the)?\s*$", re.I)
_PLAIN_WORDS = set("report publis known tests test values value ever with that this from which what were have been best "
                   "highes record longes larges greate maximu lowest found achiev papers paper study studie result".split())


def _units_of(text: str, value: float) -> set[str | None]:
    text = join_thousands(_plain(text))
    units = (_UNIT.match(text, m.end()) for m in _NUMBER.finditer(text) if abs(float(m.group()) - value) < 1e-9)
    return {_KIND[u.group(1).lower()] if u else None for u in units}


def _stems(text: str) -> set[str]:
    return {w[:6] for w in re.findall(r"[a-z]{4,}", text.lower())}


def _sentences(text: str) -> list[str]:
    return [" ".join(s.split()) for s in re.split(r"(?<=[.!?])\s+|\n", text) if s.strip()]


def _values_of(sentence: str, need: set[str], duration: bool) -> list[tuple[str, str]]:
    """The values that a source sentence gives for the quantity named by `need`: those that directly follow one of its words.
    For the longest or shortest, times that something lasted (not an age or "10 years ago")."""
    text, out = _plain(sentence), []
    for m in _QUANTITY.finditer(text):
        before = text[:m.start()]
        if duration:
            if m.group(2) != "%" and _LASTED.search(before) and not re.match(r"[\s-]*(?:old|of age|ago)\b", text[m.end():]):
                out.append(m.groups())
        elif (words := list(re.finditer(r"[A-Za-z]{4,}", before))) and any(
                w.group().lower()[:6] in need and _LINK.fullmatch(before, w.end()) for w in words[-6:]):
            out.append(m.groups())
    return out


def better_values(answer: str, texts: dict[str, str], task: str) -> list[tuple[str, str, str, str]]:
    """"Best certified efficiency: 28.9%" while a source sentence with the same words, on the task's topic, has 29.15%."""
    parts, open_part = [], None
    for raw in answer.split("\n"):
        line = _plain(raw).strip()
        if raw.strip().startswith("#") or re.fullmatch(r"(\d+\.\s*)?\*\*[^*]+\*\*:?", raw.strip()):
            m = _BEST.search(line)
            open_part = [m.group(1).lower(), m.group(2), ""] if m else None
            parts += [open_part] if m else []
            continue
        if open_part:
            open_part[2] += " " + line
        parts += [[m.group(1).lower(), m.group(2), s] for s in _sentences(line) if (m := _BEST.search(s))]
    unit = lambda u: u.rstrip("s")
    stated = {(float(n), unit(u)) for n, u in _QUANTITY.findall(_plain(answer))}
    topic, found = _stems(task) - _PLAIN_WORDS, {}
    given = [(sid, s, _stems(s)) for sid, source in texts.items()
             for s in _sentences(source) if _QUANTITY.search(s)] if parts else []
    for word, phrase, text in parts:
        need, values = _stems(phrase) - _PLAIN_WORDS, _QUANTITY.findall(text)
        if not need or not values:
            continue
        kind, pick = unit(values[0][1]), min if word in _LOW else max
        if word in _DURATIONS and kind == "%":       # "80%" is no answer to "the longest test"
            times = [u for _, u in values if u != "%"]
            if not times:
                continue
            kind = unit(times[0])
        best = pick(float(n) for n, u in values if unit(u) == kind)
        for sid, s, words in given:
            if not need <= words or len(words & (topic - need)) < min(2, len(topic - need)):
                continue
            for n, u in _values_of(s, need, word in _DURATIONS):
                v = float(n)
                if unit(u) == kind and v != best and pick(v, best) == v and (v, kind) not in stated \
                        and (kind != "%" or v < 100):
                    found.setdefault((best, kind), (f"{word}{phrase}", f"{best:g} {kind}", sid, s[:230]))
    return list(found.values())


# ---- all checks without a model ------------------------------------------------------------------------------------
@dataclass
class ClaimReport:
    claims: list[Claim]
    texts: dict[str, str]
    same: dict[str, set[str]]
    better: list[tuple[str, str, str, str]]  # what, its value in the answer, source id, sentence with a better one


def _after_citations(c: Claim) -> set[str]:
    """Numbers behind the last citation of a sentence whose citations belong to earlier numbers: "28.9% [S1] and 23.6% [S2],
    but the record of 29.15% ..." does not say that S1 or S2 gives 29.15."""
    end = max((m.end() for m in CITATION_GROUP.finditer(c.text)), default=0)
    first = claim_numbers(c.text[:end])
    if c.text.startswith("|") or set(cited_ids(c.text)) != set(c.ids) or not any(worth_checking(n) or forecast(n, c.text) for n in first):
        return set()
    return {n.text for n in claim_numbers(c.text[end:])} - {n.text for n in first}


def check_claims(answer: str, observations: list[Observation], sources: dict[str, Source], task: str = "",
                 steps: Iterable = ()) -> ClaimReport:
    """`task` is everything the user said; `steps` are the agent's code steps (see `calculated`)."""
    texts = source_texts(observations, sources)
    given = {sid: numbers(t, True) for sid, t in texts.items()}
    everything = [n for ns in given.values() for n in ns] + numbers(task, True) + [
        n for o in observations if o.success and o.tool_name not in _RUNNERS for n in numbers(evidence(o), True)]
    anywhere = list({(n.value, n.decimals, n.percent, n.scale): n for n in everything}.values())
    same, claims, own = same_work(sources, texts), split_claims(answer), None
    spans, sizes, before, proven, unfounded = year_spans(answer, task), {}, [], [], set()
    asked = {n.value for n in numbers(task)}

    def sizes_of(ids: Iterable[str]) -> list:
        for i in ids:
            if i not in sizes:
                sizes[i] = measures(texts[i])
        return [s for i in ids for s in sizes[i]]

    for c in claims:
        ids = {b for a in c.ids if a in same for b in same[a]}
        known = any(len(texts[i]) > len(sources[i].title or "") + 40 for i in ids)   # else nothing to compare with
        mine, previous, before, own_sizes = claim_numbers(c.text), before, [], measures(c.text)
        for n in mine:
            if forecast(n, c.text):
                where = [i for i in given if any(e.value == n.value for e in given[i])]
                if known and n.value not in asked and not _computed(n, mine) and not ids & set(where) and n.text not in _after_citations(c):
                    c.elsewhere[n.text] = where or None
                continue
            if not worth_checking(n) or n.value in spans and not n.percent and _units_of(c.text, n.value) <= {None, "year"}:
                continue
            sound = [o for o in mine if o.text not in unfounded]
            if n.text not in unfounded and (_computed(n, sound, previous)
                                            or _yearly(n, c.text, sound + previous + proven, spans)):
                proven.append(n)
                continue
            if _given(n, proven):
                continue
            if n.decimals and any(o.percent and abs(1 - o.value / 100 - n.value) < 0.5 * 10 ** -n.decimals and _given(o, anywhere)
                                  for o in mine):
                continue                             # a ratio of 0.13 for the 87% less of a source
            if _converted(n, c.text, mine + [e for i in ids for e in given[i]] if ids else mine + anywhere):
                continue
            if own_sizes and _resized(n, own_sizes, own_sizes + sizes_of(ids or given)):
                continue
            if any(_given(n, given[i]) for i in ids):
                units = _units_of(c.text, n.value) - {None}
                theirs = set().union(*(_units_of(texts[i], n.value) for i in ids))
                if units and theirs and None not in theirs and not units & theirs:
                    c.elsewhere[n.text] = []         # the source has this number, for something else
            elif not _given(n, anywhere):
                own = calculated(steps, observations, anywhere, spans) if own is None else own
                if not _given(n, own) and n.text not in c.missing:
                    c.missing.append(n.text)
                    unfounded.add(n.text)            # nothing is calculated from it
            elif known and n.text not in _after_citations(c):
                c.elsewhere[n.text] = [i for i in given if _given(n, given[i])]
        before = [n for n in mine if n.text not in unfounded]
    return ClaimReport(claims, texts, same, better_values(answer, texts, task))


# ---- the model's part ----------------------------------------------------------------------------------------------
_NAME = re.compile(r"\b[A-Z][^\W\d_]{4,}[\w-]*|\b[A-Z]{2,}[\w-]*|\b[A-Za-z]+-?\d+\b")
_SAYS_NOTHING = re.compile(r"\b(not|no|none|neither|without|cannot|lacks?)\b.{0,40}\b(found|find|state[sd]?|provid\w*|contain\w*|"
                           r"specif\w*|list\w*|mention\w*|give[sn]?|available|explicit\w*|confirm\w*)", re.I)
_TASK_WORDS = set("about which what their there these those between summarise summarize compare explain results result including "
                  "include found find paper papers studies study report reported effect effects long-term does were with from "
                  "into main give number numbers source every each best many change changes least".split())
_REASON_WORDS = set("source text claim discusses describes about specific does with from that this there only lacks subject study "
                    "paper different provided mentioned trial trials tested results experiment experiments data analysis general "
                    "generally".split())
# A reason that only says that a detail is missing, and words that name no subject.
_VAGUE = re.compile(r"\b(specific\w*|mention\w*|exact\w*|explicit\w*|detail\w*|state[sd]?|particular)\b", re.I)
_GENERAL = re.compile(r"(calculat|comput|estimat|extrapolat|total|cumulat|differen|report|figure|number|value|percent|average|"
                      r"annual|yearly|rate|declin|increas|reduc|"
                      r"summar|review|meta|evidence|statement|conclu|finding|compar|global|overall|period|method|research)", re.I)
_LINE = re.compile(r"^\W*(\d+)\W+(SAME|OTHER)\b(.*)$", re.M | re.I)


def bare(text: str) -> str:
    """The claim without citations and Markdown marks."""
    return re.sub(r"[*_`$\\]", "", CITATION_GROUP.sub(" ", text)).strip(" |")


def _lacks(text: str, word: str) -> bool:
    word = word.lower()
    return (word if len(word) < 6 else word[:max(5, len(word) - 3)]) not in text


def absent_words(claim: str, text: str, task: str) -> list[str]:
    """Names in the claim, and words of the task that it uses, which do not occur in the cited text (lower case)."""
    said = bare(claim)
    words = _NAME.findall(said) + [w for w in re.findall(r"[a-z]{5,}", task.lower())
                                   if w not in _TASK_WORDS and not _lacks(said.lower(), w)]
    return list(dict.fromkeys(w for w in words if _lacks(text, w)))


def passages(claim: str, text: str, limit: int, size: int = 350) -> str:
    """The parts of a source that share the most words and numbers with the claim, in their order."""
    stems = lambda t: {w.lower()[:7] for w in re.findall(r"[a-z][a-z-]{3,}|\d+(?:\.\d+)?", _plain(t), re.I)}
    chunks = list(dict.fromkeys(p[i:i + size] for p in (" ".join(p.split()) for p in re.split(
        r"(?<=[.!?])\s+(?=[A-Z(])|\n\s*\n", text)) for i in range(0, len(p), size)))
    wanted = stems(claim)
    score = [sum(3 if w[0].isdigit() else 1 for w in stems(c) & wanted) for c in chunks]
    keep = set()
    for i in sorted(range(len(chunks)), key=lambda i: -score[i]):
        if score[i] and len(chunks[i]) <= limit:
            keep.add(i)
            limit -= len(chunks[i])
    return " ... ".join(chunks[i] for i in sorted(keep))


def _confirmed(reason: str, claim: str, text: str) -> bool:
    """"The source is about X, not Y" counts only if the claim names Y and the text really lacks every Y. A claim that names
    X itself ("S4 is about X and does not help here") describes the source correctly."""
    parts = re.split(r"\bnot\b|\binstead of\b|\brather than\b", reason)
    if len(parts) < 2:
        return False
    subject, words = ([w for w in re.findall(r"[A-Za-z][\w-]{2,}", part) if w.lower() not in _REASON_WORDS
                       and (len(w) > 3 or w.isupper())] for part in (parts[0], parts[-1]))
    if subject and not any(_lacks(claim, w) for w in subject):
        return False
    if _VAGUE.search(parts[-1]):
        return False
    # an abbreviation such as MACE proves nothing: the source may write it out
    return bool(words) and all(_lacks(text, w) for w in words) and any(
        not _lacks(claim, w) and not _GENERAL.match(w) and not (w.isalpha() and w.isupper()) for w in words)


def judge(report: ClaimReport, sources: dict[str, Source], task: str, ask: Callable[[str], str] | None, known: dict,
          limit: int = 16, batch: int = 8) -> dict[str, str]:
    """{claim text: reason} for cited claims whose source is about something else. `ask(text) -> str` calls the model;
    `known` keeps the verdicts of this run, so an unchanged claim is never judged twice. Without `ask` only those count."""
    todo = []
    for c in report.claims if ask else ():
        ids = []
        for i in [i for i in c.ids if i in sources]:
            twin = max(report.same[i] - {i}, key=lambda b: len(report.texts[b]), default=None)
            ids += [x for x in (i, twin) if x and x not in ids]
        ids = ids[:4]
        text = " ".join(report.texts[i] for i in ids).lower()
        key = (c.text, *ids)
        if ids and key not in known and not _SAYS_NOTHING.search(c.text) and (words := absent_words(c.text, text, task)):
            todo.append((key, c, ids, text, words))
    todo = todo[:limit]
    for start in range(0, len(todo), batch):
        part = todo[start:start + batch]
        blocks = [f"Claim {n}: {bare(c.text)[:500]}\nNot in the source text: {', '.join(words[:6])}\n" + "\n".join(
            f"Source: {(sources[i].title or sources[i].url)[:160]}. {passages(c.text, report.texts[i], 900 // len(ids))}"
            for i in ids) for n, (_, c, ids, _, words) in enumerate(part, 1)]
        reply = ask("\n\n".join(blocks))
        if not reply:                                # stopped, out of time or failed: do not wait for it again
            known.update({key: "" for key, *_ in todo[start:]})
            break
        verdicts = {int(n): (v.upper(), why.strip(" -")) for n, v, why in _LINE.findall(reply)}
        for n, (key, c, _, text, _) in enumerate(part, 1):
            verdict, why = verdicts.get(n, ("SAME", ""))
            known[key] = why if verdict == "OTHER" and _confirmed(why, bare(c.text).lower(), text) else ""
    return {key[0]: why for key, why in known.items() if why and any(c.text == key[0] for c in report.claims)}


def mark(answer: str, notes: dict[str, str]) -> str:
    """Put a short note behind each claim that stays unsupported. `notes`: {claim text: note}. Nothing is deleted."""
    lines, code, in_code = answer.split("\n"), set(), False
    for i, line in enumerate(lines):
        if line.strip().startswith("```"):
            in_code = not in_code
        if in_code:
            code.add(i)
    for text, note in notes.items():
        for i, line in enumerate(lines):
            at = line.find(text)
            if i in code or at < 0 or (text.startswith("|") and line.strip() != text):
                continue
            end = at + len(text)
            in_row = text.startswith("|") and text.endswith("|")
            if in_row:
                end -= 1                             # inside the last cell of a table row
            lines[i] = f"{line[:end].rstrip()} *({note})*{' ' if in_row else ''}{line[end:]}"
            break
    return "\n".join(lines)
