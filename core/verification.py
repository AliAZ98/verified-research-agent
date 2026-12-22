"""Observation and verification: checks the agent's final answer against what the tools really returned.

Where it sits in the architecture:

    tools --(Observation + Source records)--> RunContext --> Verifier --> accept / send back / annotate

What it checks (all deterministic, no extra model call):

- citations: every source id in the answer, also in groups such as [S1, S2] or [S1-S3], must be a source a tool
  returned in this run
- links and identifiers: URLs, DOIs and arXiv ids in the answer must appear in the output of a tool
  call that worked, or in the user's own request (else: possibly invented)
- evidence strength: claims cited only to search snippets are flagged as unverified
- freshness: a time-sensitive request ("latest", "today", "current", ...) must have used an online tool, or a local
  tool when it is about local things; it is not sent back when the internet is switched off
- failures: tools that failed (errors, rate limits, missing keys) are listed so the answer can mention gaps
- duplicates: the same source cited under different ids is merged in the source list
- conflicts: different numbers for the same unit reported by different sources are listed for the user to check

When a check fails, `final_answer_check` (registered with CodeAgent(final_answer_checks=[...])) sends the answer
back to the agent with the problems, at most `max_answer_rejections` times. After that the answer is accepted and an
uncertainty note is attached. `annotate()` adds a "Sources" and "Verification" block to the final answer.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from config.settings import get_settings
from core.observation import RunContext, Source, current_run

TIME_SENSITIVE = re.compile(
    r"\b(latest|newest|recent(ly)?|current(ly)?|today|tonight|tomorrow|yesterday|now|this (week|month|year)|"
    r"right now|live|price|exchange rate|weather|forecast|news|score|20\d\d)\b", re.I)
# Requests that only an online source can answer; for other time words ("current", "2018") local evidence is enough.
ONLINE_ONLY = re.compile(r"\b(weather|forecast|news|price|exchange rate|score)s?\b", re.I)
CITATION_GROUP = re.compile(r"\[(S\d+[^\[\]]{0,80})\]")
CITATION_ITEM = re.compile(r"\bS(\d+)(?:\s*(?:-|–|to)\s*S?(\d+))?\b")
NOT_FOUND = re.compile(r"\b(could not|couldn't|cannot|can't|did not|didn't|do(es)? not|don't|doesn't|no)\b.{0,30}"
                       r"\b(find|found|answer|mention|contain|say|state|describe|information|passage)", re.I)
URL = re.compile(r"https?://[^\s)\]>\"'`]+")
DOI = re.compile(r"\b10\.\d{4,9}/[^\s\"'<>\])]+", re.I)
ARXIV = re.compile(r"\b(\d{4}\.\d{4,5})(v\d+)?\b")
NUMBER_UNIT = re.compile(r"(-?\d+(?:\.\d+)?)\s?(%|°C|°F|mIoU|Dice|dice|ms|GB|MB|params|M|B)\b")


@dataclass
class VerificationReport:
    problems: list[str] = field(default_factory=list)  # must be fixed (answer is sent back)
    warnings: list[str] = field(default_factory=list)  # shown to the user
    cited: list[Source] = field(default_factory=list)
    unverified_cited: list[Source] = field(default_factory=list)
    failed_tools: list[str] = field(default_factory=list)
    conflicts: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems

    def to_dict(self) -> dict:
        return {
            "ok": self.ok, "problems": self.problems, "warnings": self.warnings,
            "cited": [s.id for s in self.cited], "unverified_cited": [s.id for s in self.unverified_cited],
            "failed_tools": self.failed_tools, "conflicts": self.conflicts,
        }


_ARXIV_DOI = re.compile(r"^10\.48550/arxiv\.(\d{4}\.\d{4,5})", re.I)


def cited_ids(text: str) -> list[str]:
    """The source ids an answer cites, in order: [S1], [S1, S2], [S1; S3], [S1-S3] and [S2, p. 4]."""
    ids = []
    for group in CITATION_GROUP.findall(text):
        for first, last in CITATION_ITEM.findall(group):
            a, b = int(first), int(last or first)
            ids += [f"S{n}" for n in (range(a, b + 1) if a <= b <= a + 50 else (a, b))]
    return list(dict.fromkeys(ids))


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


class Verifier:
    def __init__(self, run: RunContext | None = None, strict_citations: bool = False):
        self.run = run
        self.strict_citations = strict_citations  # profiles with require_citations: tool facts must be cited

    @property
    def context(self) -> RunContext:
        return self.run or current_run()

    def all_tool_text(self) -> str:
        """What tools really returned. Failed calls do not count (their error repeats the link that was tried), nor does
        run_python_sandboxed (the agent can make it print anything)."""
        return "\n".join(o.data for o in self.context.observations
                         if o.success and o.tool_name != "run_python_sandboxed") + "\n" + "\n".join(
            s.url for s in self.context.sources.values())

    def check(self, answer: str, task: str = "") -> VerificationReport:
        run = self.context
        task = task or run.task
        report = VerificationReport()
        text = str(answer)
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
            honest_miss = len(text) < 300 and NOT_FOUND.search(text)  # "the documents do not say": nothing to cite
            (report.problems if self.strict_citations and not honest_miss else report.warnings).append(msg)
        if report.unverified_cited:
            report.warnings.append("Some cited sources are search snippets that were not opened: "
                                   + ", ".join(s.id for s in report.unverified_cited))

        # 4. freshness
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

        # 5. failures and conflicts
        report.failed_tools = sorted({f"{o.tool_name}: {o.error}" for o in run.failed_tools()})
        report.conflicts = self.find_conflicts(report.cited, run)
        return report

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
            if len(numbers) > 1 and len(tools) > 1 and unit in ("°C", "°F", "%"):
                sample = ", ".join(sorted(numbers)[:4])
                conflicts.append(f"different {unit} values across tools ({sample})")
        return conflicts[:3]

    def annotate(self, answer: str, report: VerificationReport, rejected_times: int = 0) -> str:
        """Add the sources that the answer cites and a short verification note."""
        lines = [str(answer).rstrip()]
        if report.cited:
            lines.append("\n**Sources**")
            for s in report.cited:
                label = "snippet only, not opened" if not s.verified else s.kind
                date = f", {s.published[:10]}" if s.published else ""
                lines.append(f"- [{s.id}] {s.title or s.url} — {s.url} ({label}{date})")
        else:
            used = [s for o in self.context.observations if o.success for sid in o.sources
                    if (s := self.context.sources.get(sid)) and s.verified]
            used = list({s.id: s for s in used}.values())[:5]
            if used:
                lines.append("\n**Sources used by the tools** (the answer does not cite them individually)")
                lines += [f"- [{s.id}] {s.title or s.url} — {s.url} ({s.kind})" for s in used]
        notes = []
        if report.problems:
            notes += report.problems
        notes += report.warnings
        if report.failed_tools:
            notes.append("Tools that failed: " + "; ".join(report.failed_tools[:5]))
        if report.conflicts:
            notes.append("Check: " + "; ".join(report.conflicts))
        if notes:
            lines.append("\n**Verification notes**")
            lines += [f"- {n}" for n in notes]
        return "\n".join(lines)


def make_final_answer_check(verifier: Verifier, max_rejections: int | None = None):
    """Build the function smolagents calls before accepting a final answer (CodeAgent(final_answer_checks=[...]))."""
    from prompts import load_prompt

    limit = max_rejections if max_rejections is not None else int(
        get_settings().agents.get("max_answer_rejections", 2))
    state = {"rejections": 0, "last_report": None}

    def verify_final_answer(final_answer, memory, agent=None) -> bool:
        report = verifier.check(str(final_answer))
        state["last_report"] = report
        verifier.context.emit("verification", ok=report.ok, problems=report.problems, warnings=report.warnings,
                              attempt=state["rejections"] + 1)
        if report.ok or state["rejections"] >= limit:
            return True
        state["rejections"] += 1
        problems = "\n".join(f"- {p}" for p in report.problems)
        raise ValueError(load_prompt("verification_prompt")["rejection"].format(problems=problems))

    verify_final_answer.state = state  # type: ignore[attr-defined]
    return verify_final_answer
