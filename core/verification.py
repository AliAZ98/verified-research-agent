"""Observation and verification: checks the agent's final answer against what the tools really returned.

Where it sits in the architecture:

    tools --(Observation + Source records)--> RunContext --> Verifier --> accept / send back / annotate

What it checks (without a model, except where noted):

- citations: every source id in the answer, also in groups such as [S1, S2] or [S1-S3], must be a source a tool
  returned in this run
- claims (core/claims.py): the numbers of a claim are compared with the cited source and with all tool results, and
  "best / highest / longest" values with the evidence. With a local model, one short call asks whether the cited source
  is about the subject of the claim. This does not prove a claim: wrong statements without a number or name can pass.
  It also doubts correct claims, so its findings are only notes below the answer (`claim_check: notes`)
- links and identifiers: URLs, DOIs and arXiv ids in the answer must appear in the output of a tool
  call that worked, or in the user's own request (else: possibly invented). The agent's own query, which search
  tools repeat in their first line, does not count
- evidence strength: claims cited only to search snippets are flagged as unverified
- freshness: a time-sensitive request ("latest", "today", "current", ...) must have used an online tool, or a local
  tool when it is about local things; it is not sent back when the internet is switched off
- failures: tools that failed (errors, rate limits, missing keys) are listed so the answer can mention gaps
- duplicates: the same source cited under different ids is merged in the source list
- group sizes: "n = 30", "30 patients" or "30 early-stage patients" in the answer is flagged (a warning) if no tool result
  has the number; for a cited claim the comparison with its source covers this
- conflicts: different numbers for the same unit reported by different sources are listed for the user to check

When a check fails, `final_answer_check` (registered with CodeAgent(final_answer_checks=[...])) sends the answer
back to the agent with the problems, at most `max_answer_rejections` times. Doubts, which can be wrong, are sent back
once. After that the answer is accepted and an uncertainty note is attached. `annotate()` adds a "Sources" and
"Verification" block to the final answer. Only with `claim_check: send_back` do findings about claims go back to the
agent; then `annotate()` also marks invented numbers that stay in the text.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Callable

from config.settings import get_settings
from core.claims import (CITATION_GROUP, bare, check_claims, cited_ids, claim_numbers, evidence, join_thousands, judge,
                         mark, worth_checking)
from core.observation import RunContext, Source, current_run

log = logging.getLogger("agent.verification")

TIME_SENSITIVE = re.compile(
    r"\b(latest|newest|recent(ly)?|current(ly)?|today|tonight|tomorrow|yesterday|now|this (week|month|year)|"
    r"right now|live|price|exchange rate|weather|forecast|news|score|20\d\d)\b", re.I)
# Requests that only an online source can answer; for other time words ("current", "2018") local evidence is enough.
ONLINE_ONLY = re.compile(r"\b(weather|forecast|news|price|exchange rate|score)s?\b", re.I)
NOT_FOUND = re.compile(r"\b(could not|couldn't|cannot|can't|did not|didn't|do(es)? not|don't|doesn't|no)\b.{0,30}"
                       r"\b(find|found|answer|mention|contain|say|state|describe|information|passage|verify|verified|"
                       r"locate|exist|match)", re.I)
URL = re.compile(r"https?://[^\s)\]>\"'`]+")
DOI = re.compile(r"\b10\.\d{4,9}/[^\s\"'<>\])]+", re.I)
ARXIV = re.compile(r"\b(\d{4}\.\d{4,5})(v\d+)?\b")
NUMBER_UNIT = re.compile(r"(-?\d+(?:\.\d+)?)\s?(%|°C|°F|mIoU|Dice|dice|ms|GB|MB|params|M|B)\b")
_PEOPLE = (r"(?:patients|participants|persons|people|employees|subjects|individuals|workers|volunteers|adults|"
           r"men|women|children)")
# "589 early-stage patients" is a group of 589, "after 48 weeks in patients" is not a group of 48.
_NOT_GROUP = (r"(?:weeks?|months?|days?|years?|hours?|minutes?|points?|percent|times?|mg|in|for|of|to|by|than|at|and|or|"
              r"with|among|from|per|after|on|were|was|fewer|more)")
GROUP_SIZE = re.compile(rf"\bn\s*=\s*(\d+)\b|(?<![\d.–-])(\d{{2,}})\s+"
                        rf"(?:(?!{_NOT_GROUP}\b)[^\W\d][\w'’-]*\s+){{0,3}}?{_PEOPLE}\b", re.I)
_TITLE_WORD = re.compile(r"[^\W\d_]{4,}")
# What the model should do about a finding. The user's notes leave this part out.
_ADVICE = (" Remove it, use the number the evidence gives, or show the calculation.", " Cite the source that does, or remove it.",
           " Correct or remove it.", " Correct it or explain why it does not count.",
           " Cite a source that shows this, or remove the claim.")
MAX_MESSAGES = 8  # findings that are sent back at once
CLAIM_CHECK_MODES = ("off", "notes", "send_back")
_COMMON_WORDS = set("about also been between compare does from have into many most much show some than that their them "
                    "there these they this using were what when where which with would your".split())


@dataclass
class VerificationReport:
    problems: list[str] = field(default_factory=list)  # must be fixed (answer is sent back)
    warnings: list[str] = field(default_factory=list)  # shown to the user
    cited: list[Source] = field(default_factory=list)
    unverified_cited: list[Source] = field(default_factory=list)
    failed_tools: list[str] = field(default_factory=list)
    conflicts: list[str] = field(default_factory=list)
    doubts: list[str] = field(default_factory=list)  # may be wrong: sent back once, then shown to the user
    unsupported: dict[str, str] = field(default_factory=dict)  # text of a claim -> the note that marks it in the answer
    claim_notes: list[str] = field(default_factory=list)  # findings about claims that are only shown, never sent back

    @property
    def ok(self) -> bool:
        return not self.problems

    def to_dict(self) -> dict:
        return {
            "ok": self.ok, "problems": self.problems, "warnings": self.warnings,
            "cited": [s.id for s in self.cited], "unverified_cited": [s.id for s in self.unverified_cited],
            "failed_tools": self.failed_tools, "conflicts": self.conflicts,
            "doubts": self.doubts, "unsupported": self.unsupported, "claim_notes": self.claim_notes,
        }


def claim_check_mode(value) -> str:
    """The setting `claim_check`: off, notes or send_back. YAML reads a bare `off` as false; true means notes."""
    if value is None or isinstance(value, bool):
        return "off" if value is False else "notes"
    mode = str(value).strip().lower()
    if mode not in CLAIM_CHECK_MODES:
        raise ValueError(f"claim_check must be one of {', '.join(CLAIM_CHECK_MODES)}, not {value!r}")
    return mode


_ARXIV_DOI = re.compile(r"^10\.48550/arxiv\.(\d{4}\.\d{4,5})", re.I)


def _words(text: str) -> set[str]:
    return set(_TITLE_WORD.findall(text.lower())) - _COMMON_WORDS


def rank_sources(run: RunContext, text: str) -> list[Source]:
    """The run's sources, most useful first: opened or fetched ones, then papers from searches, then snippets; the
    last two by the number of words their title shares with `text`."""
    words = _words(text)
    order = {"paper": 1, "snippet": 2}
    return sorted(run.sources.values(), key=lambda s: (order.get(s.kind, 0), -len(words & _words(s.title))
                                                       if s.kind in order else 0))


def _group_sizes(text: str) -> list[str]:
    text = join_thousands(CITATION_GROUP.sub(" ", text))
    return list(dict.fromkeys(a or b for a, b in GROUP_SIZE.findall(text)
                              if a or not re.fullmatch(r"(19|20)\d\d", b)))  # "in 2024 patients ..." is a year


def _appears(value: str, tool_text: str) -> bool:
    """Is `value` in the text as a whole link or id, not just as the beginning of a longer, different one?
    A parent of a returned link (the repository of a returned file) counts."""
    return re.search(r"(?<![\w.-])(?:www\.)?" + re.escape(value) + r"(?![\w%=&~+-]|\.\w)", tool_text) is not None


def _supported_doi(doi: str, tool_text: str) -> bool:
    """A DOI is supported if a tool returned it, or if it is the arXiv DOI (10.48550/arXiv.<id>) of an arXiv id a tool
    returned: that DOI is derived mechanically from the id, not guessed."""
    doi = doi.lower()
    match = _ARXIV_DOI.match(doi)
    return _appears(doi, tool_text) or bool(match and match.group(1) in tool_text)


def _supported_link(url: str, tool_text: str) -> bool:
    bare = url.lower().split("://", 1)[-1].removeprefix("www.").rstrip("/")
    if _appears(bare, tool_text) or _appears(bare.split("#", 1)[0].rstrip("/"), tool_text):
        return True
    for prefix in ("doi.org/", "dx.doi.org/"):  # a doi.org link built from a DOI that a tool returned
        if bare.startswith(prefix):
            return _supported_doi(bare[len(prefix):], tool_text)
    if bare.startswith(("arxiv.org/abs/", "arxiv.org/pdf/")):  # built from a returned arXiv id
        arxiv_id = re.match(r"\d{4}\.\d{4,5}", bare.split("/", 2)[-1])
        return bool(arxiv_id and arxiv_id.group(0) in tool_text)
    return False


def _quote(text: str) -> str:
    return re.sub(r"\s+(?=[.,;)]|$)", "", " ".join(bare(text).split()))[:140]


def _honest_miss(text: str) -> bool:
    """"The documents do not say which loss is used": there is nothing to cite. Only when the answer starts with that and
    gives no numbers."""
    start = " ".join(re.split(r"(?<=[.!?])\s+", text.strip())[:2])
    return len(text) < 600 and bool(NOT_FOUND.search(start)) and not any(map(worth_checking, claim_numbers(text)))


class Verifier:
    def __init__(self, run: RunContext | None = None, strict_citations: bool = False,
                 ask: Callable[[str], str] | None = None, claim_check: str = "notes"):
        self.run = run
        self.claim_check = claim_check_mode(claim_check)
        self.ask = ask  # one short question to a local model (agents/agent_factory.py); None = no model call
        self.strict_citations = strict_citations  # profiles with require_citations: tool facts must be cited

    @property
    def context(self) -> RunContext:
        return self.run or current_run()

    def all_tool_text(self) -> str:
        """What tools really returned. Failed calls do not count (their error repeats the link that was tried), nor does
        run_python_sandboxed (the agent can make it print anything)."""
        return "\n".join(evidence(o) for o in self.context.observations
                         if o.success and o.tool_name != "run_python_sandboxed") + "\n" + "\n".join(
            s.url for s in self.context.sources.values())

    def check(self, answer: str, task: str = "") -> VerificationReport:
        run = self.context
        task = task or run.task
        report = VerificationReport()
        text = str(answer)
        if not text.strip():
            report.problems.append("The answer is empty.")
            return report
        tool_text = f"{self.all_tool_text()}\n{task}".lower()  # a link the user gave is not invented

        # 1. citations
        cited = cited_ids(text)
        unknown = [c for c in cited if c not in run.sources]
        if unknown:
            report.problems.append(f"The answer cites {', '.join(unknown)}, but no tool returned these source ids.")
        report.cited = [run.sources[c] for c in cited if c in run.sources]
        report.unverified_cited = [s for s in report.cited if not s.verified]

        # 2. links and identifiers that no tool returned
        invented = [u.rstrip(".,;:") for u in URL.findall(text) if not _supported_link(u.rstrip(".,;:"), tool_text)]
        if invented:
            report.problems.append("These links did not come from any tool result and may be invented: "
                                   + ", ".join(invented[:5]))
        for doi in DOI.findall(text):
            if not _supported_doi(doi.rstrip(".,;"), tool_text):
                report.problems.append(f"The DOI {doi} did not come from any tool result.")
        for arxiv_id, _ in ARXIV.findall(text):
            if arxiv_id not in tool_text:
                report.warnings.append(f"The arXiv id {arxiv_id} did not appear in any tool result.")

        # 3. evidence strength
        network_obs = [o for o in run.observations if o.category in ("internet", "research") and o.success]
        with_sources = [o for o in run.observations if o.success and o.sources]
        if with_sources and not cited and (self.strict_citations or len(text) > 400):
            msg = "Tools returned sources, but the answer cites none of them ([S#])."
            (report.problems if self.strict_citations and not _honest_miss(text) else report.warnings).append(msg)
        if report.unverified_cited:
            report.warnings.append("Some cited sources are search snippets that were not opened: "
                                   + ", ".join(s.id for s in report.unverified_cited))

        # 4. numbers and subjects of the claims, group sizes
        if with_sources and self.claim_check != "off":
            self._check_claims(text, task, report)

        # 5. freshness
        local_evidence = [o for o in run.observations if o.success and o.category == "local"
                          and (o.sources or not ONLINE_ONLY.search(task or "")) and o.tool_name != "calculate"]
        if TIME_SENSITIVE.search(task or "") and not network_obs and not local_evidence:
            failed_net = [o for o in run.observations if o.category in ("internet", "research")]
            if run.allow_internet is False:
                report.warnings.append("The internet is switched off, so current information could not be checked.")
            elif failed_net:
                report.warnings.append("The request needs current information, but every online tool call failed.")
            else:
                report.problems.append("The request asks for current information, but no online tool was used. "
                                       "Retrieve it with a tool instead of answering from memory.")

        # 6. failures and conflicts
        report.failed_tools = sorted({f"{o.tool_name}: {o.error}" for o in run.failed_tools()})
        report.conflicts = self.find_conflicts(report.cited, run)
        return report

    def _check_claims(self, text: str, task: str, report: VerificationReport) -> None:
        """Compare each claim with the sources it cites (core/claims.py). A check that fails is logged and must never cost
        the user the answer."""
        run, sizes = self.context, []
        send_back = self.claim_check == "send_back"
        problems, doubts = (report.problems, report.doubts) if send_back else (report.claim_notes, report.claim_notes)
        try:
            found = check_claims(text, run.observations, run.sources, f"{run.earlier_requests}\n{task}", run.code_steps)
            other = judge(found, run.sources, task, self.ask, run.claim_verdicts)
        except Exception:
            log.exception("the claim check failed")
            return
        for c in found.claims:
            quote, ids, does = _quote(c.text), ", ".join(c.ids), "does" if len(c.ids) == 1 else "do"
            if c.missing:
                listed = ", ".join(c.missing)
                if c.ids:
                    problems.append(f'No tool result contains {listed} (in "{quote}").{_ADVICE[0]}')
                    if send_back:
                        report.unsupported[c.text] = f"{listed}: not in any source"
                elif self.strict_citations:
                    doubts.append(f'No tool result contains {listed} (in "{quote}").{_ADVICE[0]}')
                else:
                    sizes += [n for n in _group_sizes(c.text) if n in c.missing and n not in sizes]
            for number, places in c.elsewhere.items():
                if places != []:                     # with an empty list the number is there, with another unit
                    where = f" It is in {', '.join(places)}." if places and len(places) <= 3 else ""
                    doubts.append(f'{ids} {does} not give {number} (in "{quote}").{where}{_ADVICE[1]}')
                else:
                    doubts.append(f'{ids} gives {number} with another unit than "{quote}".{_ADVICE[2]}')
            if c.text in other:
                doubts.append(f'{ids} {does} not support "{quote}": {other[c.text].rstrip(".")}.{_ADVICE[4]}')
        for what, value, sid, sentence in found.better:
            doubts.append(f'The answer gives {value} as the {what.strip()}, but [{sid}] says: "{sentence}".{_ADVICE[3]}')
        if sizes:
            report.warnings.append("Check these group sizes; no tool result has these numbers: " + ", ".join(sizes))

    @staticmethod
    def find_conflicts(sources: list[Source], run: RunContext | None = None) -> list[str]:
        """Very simple cross-source comparison: the same unit with clearly different values in different tool
        outputs. It only points at places worth checking; it does not decide who is right."""
        run = run or current_run()
        values: dict[str, dict[str, set[str]]] = {}
        for obs in run.observations:
            if not obs.success:
                continue
            for number, unit in NUMBER_UNIT.findall(obs.data):
                values.setdefault(unit, {}).setdefault(number, set()).add(obs.tool_name)
        conflicts = []
        for unit, numbers in values.items():
            tools = {t for ts in numbers.values() for t in ts}
            if len(numbers) > 1 and len(tools) > 1 and unit in ("°C", "°F"):   # percentages measure all kinds of things
                sample = ", ".join(sorted(numbers)[:4])
                conflicts.append(f"different {unit} values across tools ({sample})")
        return conflicts[:3]

    def annotate(self, answer: str, report: VerificationReport, rejected_times: int = 0) -> str:
        """Mark claims that are still unsupported, add the sources that the answer cites and a short verification note."""
        lines = [mark(str(answer).rstrip(), report.unsupported)]
        if report.cited:
            lines.append("\n**Sources**")
            for s in report.cited:
                label = "snippet only, not opened" if not s.verified else s.kind
                date = f", {s.published[:10]}" if s.published else ""
                lines.append(f"- [{s.id}] {s.title or s.url} — {s.url} ({label}{date})")
        else:
            returned = {sid for o in self.context.observations if o.success for sid in o.sources}
            words = _words(self.context.task)
            used = [s for s in rank_sources(self.context, self.context.task) if s.id in returned and s.verified
                    and (s.kind != "paper" or len(words & _words(s.title)) >= min(2, len(words)))][:5]
            if used:
                lines.append("\n**Sources used by the tools** (the answer does not cite them individually)")
                lines += [f"- [{s.id}] {s.title or s.url} — {s.url} ({s.kind})" for s in used]
        notes = []
        def plain(finding: str) -> str:
            for advice in _ADVICE:
                finding = finding.replace(advice, "")
            return finding

        notes += map(plain, report.problems + report.doubts[:MAX_MESSAGES])
        notes += report.warnings
        if report.failed_tools:
            notes.append("Tools that failed: " + "; ".join(report.failed_tools[:5]))
        if report.conflicts:
            notes.append("Check: " + "; ".join(report.conflicts))
        if notes:
            lines.append("\n**Verification notes**")
            lines += [f"- {n}" for n in notes]
        if report.claim_notes:
            lines.append("\n**Worth checking** (from an automatic comparison with the sources, which is often wrong)")
            lines += [f"- {plain(n)}" for n in report.claim_notes[:MAX_MESSAGES]]
        return "\n".join(lines)


def make_final_answer_check(verifier: Verifier, max_rejections: int | None = None):
    """Build the function smolagents calls before accepting a final answer (CodeAgent(final_answer_checks=[...]))."""
    from prompts import load_prompt

    limit = max_rejections if max_rejections is not None else int(
        get_settings().agents.get("max_answer_rejections", 2))
    # sent: what was sent back last; fallback: an answer that was sent back only for doubts, better than none
    state = {"rejections": 0, "last_report": None, "doubts_sent": False, "sent": [], "fallback": ""}

    def verify_final_answer(final_answer, memory, agent=None) -> bool:
        report = verifier.check(str(final_answer))
        state["last_report"] = report
        doubts = [] if state["doubts_sent"] else report.doubts
        accepted = (report.ok and not doubts) or state["rejections"] >= limit
        verifier.context.emit("verification", ok=report.ok, problems=report.problems, warnings=report.warnings,
                              doubts=report.doubts, claim_notes=report.claim_notes, sent_back=not accepted, attempt=state["rejections"] + 1)
        if accepted:
            return True
        if report.ok:
            state["fallback"] = str(final_answer)
        state["doubts_sent"] = state["doubts_sent"] or bool(doubts)
        state["rejections"] += 1
        state["sent"] = (report.problems + doubts)[:MAX_MESSAGES]
        problems = "\n".join(f"- {p}" for p in state["sent"])
        raise ValueError(load_prompt("verification_prompt")["rejection"].format(problems=problems))

    verify_final_answer.state = state  # type: ignore[attr-defined]
    return verify_final_answer
