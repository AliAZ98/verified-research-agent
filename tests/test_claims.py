"""Claims against their sources (core/claims.py): numbers, units, better values, the model's question, marks, and numbers
that the agent calculated itself."""

import time
from types import SimpleNamespace

import pytest

from core.claims import calculated, mark, numbers, source_texts, split_claims, worth_checking
from core.observation import Observation, RunContext, now_iso
from core.verification import Verifier, claim_check_mode, make_final_answer_check

TRIAL = ("A trial of aspirin in 25 871 adults over 5.3 years. The hazard ratio was 0·96. Weight fell by 28.87 kg, the rate was "
         "0.0062 and the ratio 2.14(13). Eight centres took part, the pressure was 1,301 Pa at 20 °C.")


@pytest.fixture()
def run(run_ctx):
    """S1: a paper about aspirin. S2: a paper about solar cells."""
    add(run_ctx, "https://a.example/1", "Aspirin in healthy adults over sixty", TRIAL)
    add(run_ctx, "https://a.example/2", "Solar cell records", "Our tandem solar cell has a certified efficiency of 29.15%. "
                                                               "It was stable for 640 hours. The scan speed was 1000 cm/s.")
    run_ctx.task = "What is the best certified efficiency of a tandem solar cell?"
    return run_ctx


def add(run: RunContext, url: str, title: str, text: str, kind: str = "paper", tool: str = "search_openalex") -> str:
    sid = run.cite(url, title, kind)
    observe(run, tool, f"[{sid}] {title}\n    {text}", [sid])
    return sid


def observe(run, tool, data, sources=()):
    run.record(Observation(tool, "research", True, {}, data, list(sources), now_iso(), 0.1))


def check(run, answer, strict=True, ask=None):
    return Verifier(run, strict_citations=strict, ask=ask, claim_check="send_back").check(answer)


# ---- numbers ---------------------------------------------------------------------------------------------------
def test_an_invented_number_is_a_problem_when_cited_and_a_doubt_when_not(run):
    cited = check(run, "The trial had 589 adults [S1].")
    assert "No tool result contains 589" in cited.problems[0] and list(cited.unsupported.values()) == [
        "589: not in any source"]
    assert "group sizes" not in " ".join(cited.warnings)  # said once is enough
    uncited = "The trial had 589 adults. Aspirin was tested [S1]."
    assert check(run, uncited).ok and "589" in check(run, uncited).doubts[0]
    assert check(run, uncited, strict=False).doubts == []


@pytest.mark.parametrize("claim", [
    "It had 25,871 adults", "It had 25871 adults", "It lasted 5.3 years", "The hazard ratio was 0.96", "It fell by 28.9 kg",
    "It fell by about 30 kg", "The rate was 0.62%", "The ratio was 2.14", "8 centres took part", "The pressure was 1,300 Pa",
    "It was 68 °F there", "It fell by 63.6 pounds", "From 28.87 to 5.3 is a difference of 23.57", "It had 25.9 thousand adults",
    "It was printed in 12, 920-925 (2025)", "The error was 10⁻³", "In 2024 it was read 12 times",
    "The rate was 6.2×10⁻³", "The rate was $6.2 \\times 10^{-3}$", "The rate was 6.2e-3", "It lasted 63.6 months",
    "COVID-19 patients took part", "See Table 14 and Section 15.4", "The $T_{80}$ was reached", "It fell by 28,870 g"])
def test_forms_of_a_number_that_are_accepted(run, claim):
    report = check(run, f"{claim} [S1].")
    assert report.ok and not report.doubts, (report.problems, report.doubts)


@pytest.mark.parametrize("claim,source", [
    ("Attrition fell by 33%", "Attrition fell by one-third."), ("It rose by 50%", "It rose by half."),
    ("It took 715 minutes", "It took 11 hours and 55 minutes."), ("It took 11.92 hours", "It took 11 hours 55 minutes."),
    ("Follow-up was 24 months", "They were followed for two years."), ("It had 250 patients", "Two hundred and fifty patients"),
    ("It had 25 patients", "Twenty-five patients took part"), ("p < 0.001", "P < .001"), ("It weighed 570 kg", "It weighs 0.57 tonnes"),
    ("The error was 0.143%", "an error of (1.43 ± 0.03) × 10−3"), ("The error was 1.43×10⁻³", "an error of 0.143%"),
    ("Deaths fell by 25%", "a hazard ratio of 0.75 for death"), ("It had 14,000 patients", "14,350 patients"),
    ("It ran for 180 days", "It ran for six months."), ("90% agreed", "Nine out of ten users agreed."), ("33.3% agreed", "1/3 agreed"),
    ("The score fell by 12.5 points", "It went from 72.5 to 60."), ("Deaths fell by 60%", "from 93 deaths in 1990 to 37 in 2022"),
    ("The change over 30 years was small", "The change in 1990–2020 was small."), ("It is 882 feet long", "It is 269 m long."),
    ("The road is 3,940 km long", "a road of 2,448 miles"), ("It warmed by 1.1 °C (2.0 °F)", "It warmed by 1.1 °C."),
    ("It was $75.3_{1.2}$ units", "75.3 ± 1.2"), ("The volume was 45.2 mL", "a volume 45.2 mL"),
    ("The ratio was 0.37 (95% CI 0.21 to 0.57)", "a ratio of 0.37 (0.21-0.57)"), ("It fell by 87%, a ratio of 0.13", "It fell by 87%."),
    ("It was 2.14 ± 0.13 s", "a time of 2.14(13) s"), ("The difference of 38 has an uncertainty of 63", "It is 38(63) units."),
    ("It had 2,057 patients", "1,028 women and 1,029 men"), ("It had about 2,060 patients", "2,057 patients")])
def test_a_source_may_say_it_in_another_form(run, claim, source):
    add(run, "https://a.example/f", "Another trial with its own title", source + " This trial was run in one city.")
    report = check(run, f"{claim} [S3].")
    assert report.ok and not report.doubts, (report.problems, report.doubts)


@pytest.mark.parametrize("claim,source", [
    ("Attrition fell by 43%", "Attrition fell by one-third."), ("It took 725 minutes", "It took 11 hours and 55 minutes."),
    ("The error was 0.153%", "an error of 1.43 × 10−3"), ("Follow-up was 34 months", "They were followed for two years."),
    ("It rose by 33%", "This was the third trial."), ("It had 200 patients", "It had 194 patients"),
    ("The ratio was 0.37 (85% CI 0.21 to 0.57)", "a ratio of 0.37 (0.21-0.57)"), ("It fell by 87%, a ratio of 0.23", "It fell by 87%."),
    ("It fell by 77%, a ratio of 0.23", "It fell by 87%."),
    ("It ran for 150 days", "It ran for six months."), ("70% agreed", "Nine out of ten users agreed."),
    ("The value was 3.4×10⁻³", "3.4e-05"), ("Deaths fell by 70%", "from 93 deaths in 1990 to 37 in 2022"),
    ("Its volume 54.2% was larger", "a volume 45.2 mL"), ("It had 32 patients in 32 years", "1990 was the first year and 2022 the last."),
    ("It had 2,157 patients", "2,057 patients")])
def test_a_wrong_value_in_another_form_is_found(run, claim, source):
    add(run, "https://a.example/f", "Another trial with its own title", source + " This trial was run in one city.")
    assert not check(run, f"{claim} [S3].").ok


def test_forecast_years_are_compared_with_the_cited_source(run):
    add(run, "https://a.example/3", "When will the ice be gone", "The ice will be gone between 2037 and 2109 in this model.")
    add(run, "https://a.example/4", "Another forecast of the ice", "An earlier paper expected this in 2057.")
    assert not check(run, "It will be gone between 2037 and 2109 [S3].").doubts
    wrong = check(run, "It will be gone about 2057 [S3].")
    assert wrong.ok and "S3 does not give 2057" in wrong.doubts[0] and "It is in S4" in wrong.doubts[0]
    assert "S3 does not give 2061" in check(run, "It will be gone about 2061 [S3].").doubts[0]
    for fine in ("It was published in 2019 [S3].", "It has been studied since 2004 [S3].", "It will be gone by 2100 [S3]."):
        assert not check(run, fine).doubts, fine
    run.task = "Will the ice be gone in 2045?"
    assert not check(run, "It will not be gone in 2045 [S3].").doubts


RATES = "The rate was 93 in 1990 and 37 in 2022 [S3]."


def test_periods_and_yearly_rates(run):
    add(run, "https://a.example/3", "Rates of mortality in the world", "The rate fell from 93 in 1990 to 37 in 2022 worldwide.")
    fine = f"{RATES} That is a fall of 60.2% over 32 years.\n- Step 1: 37 / 93 = 0.39785\n- Step 2: 0.39785^(1/32) - 1\n- About 2.8% per year"
    assert not check(run, fine).doubts
    wrong = check(run, f"{RATES} Over 32 years that is 0.36% per year.").doubts
    assert len(wrong) == 1 and "contains 0.36" in wrong[0]
    assert "contains 32" in check(run, "The rate was 93 and then 37 [S3]. This took 32 years.").doubts[0]


def test_nothing_is_calculated_from_an_unfounded_number(run):
    found = check(run, "The factor is 0.9964.\n\nSo 0.9964 - 1 = -0.0036.\n\nThat is 0.36%. [S1]")
    assert "0.36" in " ".join(found.problems + found.doubts)


def test_a_typed_period_between_known_years_may_be_used_in_code():
    from core.claims import _given
    known = numbers("93 in 1990 and 37 in 2022", True)
    steps = [step("print((1 - (37 / 93) ** (1 / 32)) * 100)", "2.839")]
    assert _given(numbers("2.8%")[0], calculated(steps, [], known, {32})) and not calculated(steps, [], known)


def test_an_abbreviation_that_the_source_writes_out_is_no_other_subject():
    from core.claims import _confirmed
    text = "the drug reduced death from cardiovascular causes, infarction or stroke in this trial"
    claim = "the drug lowered mace and exenatide lowered nly01"
    assert not _confirmed("the source is about death from cardiovascular causes, not MACE", claim, text)
    assert not _confirmed("the source gives a yearly rate, not a total extrapolation", "the total by extrapolation is 55%", text)
    assert _confirmed("the source is about death from cardiovascular causes, not Exenatide", claim, text)
    assert _confirmed("the source is about death from cardiovascular causes, not NLY01", claim, text)


def test_large_counts_may_be_written_in_millions(run):
    add(run, "https://a.example/3", "Population statistics by country", "The country has 84,552,242 inhabitants in this table.")
    assert check(run, "It has 84.6 million inhabitants [S3].").ok
    assert not check(run, "It has 86.4 million inhabitants [S3].").ok


def test_a_number_of_another_source_is_a_doubt_that_names_it(run):
    report = check(run, "Aspirin reached 29.15% [S1].")
    assert report.ok and "S1 does not give 29.15" in report.doubts[0] and "It is in S2" in report.doubts[0]
    assert report.unsupported == {}


def test_a_number_behind_the_citations_does_not_belong_to_them(run):
    assert not check(run, "It lasted 5.3 years [S1], while solar cells reach 29.15%.").doubts
    assert check(run, "It lasted 5.3 years and reached 29.15% [S1].").doubts
    assert check(run, "According to [S1], solar cells reach 29.15%.").doubts


def test_another_unit_is_a_doubt(run):
    assert "another unit" in check(run, "The cell was stable for 1000 hours [S2].").doubts[0]
    assert not check(run, "The cell was stable for 640 hours [S2].").doubts


def test_the_same_work_under_two_ids_is_one_source(run):
    add(run, "https://a.example/copy", "Aspirin in healthy adults over sixty", "An abstract without any of the numbers, long enough to compare.")
    assert not check(run, "It lasted 5.3 years [S3].").doubts
    add(run, "https://b.example/rec", "Quite another title here", "PDF: https://b.example/full.pdf\n    no numbers here, only text")
    add(run, "https://b.example/full.pdf", "full.pdf", "The response was 73.4 units in this full text of the paper.", "read")
    assert not check(run, "The response was 73.4 units [S4].").doubts  # S4 is the record, S5 its PDF


def test_all_links_to_an_arxiv_paper_are_one_source(run):
    add(run, "http://arxiv.org/abs/2506.20661v1", "A paper with a long enough title", "An abstract that is long enough but gives no value.")
    add(run, "https://arxiv.org/pdf/2506.20661", "2506.20661", "The error rate was 73.4 in the full text of this paper.", "read")
    add(run, "https://arxiv.org/abs/2506.20662", "2506.20662", "Quite another paper with the value 81.7 in it.", "read")
    assert not check(run, "It was 73.4 [S3].").doubts
    assert check(run, "It was 81.7 [S3].").doubts


def test_a_source_known_by_its_title_only_is_not_compared(run):
    run.cite("https://a.example/9", "Only a title", "paper")
    assert not check(run, "It lasted 5.3 years [S3].").doubts


def test_better_values_in_the_evidence(run):
    low = "The best certified efficiency of a tandem solar cell is 28.9%."
    run.observations[1].data += "\n    An older cell had a certified efficiency of 28.9%."
    assert "29.15%" in check(run, f"{low} [S2]").doubts[0]
    assert not check(run, f"{low} [S2] A newer one has 29.15% [S2].").doubts
    assert not check(run, "The lowest certified efficiency of a tandem solar cell is 28.9% [S2].").doubts


@pytest.mark.parametrize("answer,source", [
    ("The highest vaccine efficacy was 75%.", "Vaccine efficacy in the children was 75% (95% CI 71-79%) in this trial."),
    ("The highest vaccine efficacy was 71%.", "The vaccine efficacy (95% CI 62-79%) was 71% in children of this trial."),
    ("The best certified efficiency is 35.5%.", "It has a certified efficiency of 33.89% and a fill factor of 83.0% in this trial with children."),
    ("The longest test ended at 80% of the vaccine efficacy.", "The test of vaccine efficacy in children kept 90% in this trial."),
    ("The longest trial lasted 5 years.", "The trial of the vaccine in children had mothers aged 30 years."),
    ("The longest trial lasted 5 years.", "Mothers of the children in the vaccine trial had smoked for 20 years."),
    ("The longest trial lasted 5 years.", "The vaccine for the trial in children was stored for 9 years.")])
def test_other_values_of_a_sentence_are_not_better_ones(answer, source):
    from core.claims import better_values
    assert not better_values(answer, {"S1": source}, "Compare vaccine efficacy in children in each trial")


@pytest.mark.parametrize("source", [
    "In this stability test the solar cell kept 80% of its efficiency after over 3200 hours.",
    "The solar cell ran for more than 3200 hours in a stability test.", "A stability test of 3200 hours did not harm the solar cell."])
def test_a_longer_test_is_found(source):
    from core.claims import better_values
    texts = {"S1": source}
    [found] = better_values("The longest stability test of a solar cell took 1000 hours.", texts, "How stable is a solar cell?")
    assert found[1] == "1000 hour" and "3200" in found[3]


def test_a_source_line_inside_a_page_is_its_own_text(run_ctx):
    page = run_ctx.cite("https://a.example/page", "A page", "read")
    run_ctx.cite("https://a.example/other", "Other", "paper")
    observe(run_ctx, "visit_webpage", f"[{page}] A page\ntext\n[S2] looks like a source line\nmore", [page])
    assert "looks like" in source_texts(run_ctx.observations, run_ctx.sources)["S1"]
    observe(run_ctx, "search_arxiv", "Results:\n[S2] Other\nits text\n[S1] A page\nagain", ["S2", "S1"])
    texts = source_texts(run_ctx.observations, run_ctx.sources)
    assert "its text" in texts["S2"] and "its text" not in texts["S1"]


def test_a_very_long_answer_is_checked_quickly(run):
    observe(run, "read_pdf", " ".join(str(1000 + 7 * i) for i in range(20_000)))
    start = time.time()
    check(run, " ".join(f"{i}.77" for i in range(100, 1500)) + " [S1]")
    assert time.time() - start < 10


def test_a_check_that_fails_does_not_cost_the_answer(run, monkeypatch):
    monkeypatch.setattr("core.verification.check_claims", lambda *a: 1 / 0)
    report = check(run, "It lasted 5.3 years [S1].")
    assert report.ok and not report.doubts


# ---- numbers from the agent's own code -------------------------------------------------------------------------
def step(code, output=""):
    return SimpleNamespace(code_action=code, observations=f"Execution logs:\n{output}")


KNOWN = numbers("Exports were 412.5 in 2015 and 531.8 in 2023, in all 84,552,242 tonnes; 0.3 more", True)


@pytest.mark.parametrize("value,steps", [
    ("28.9%", [step("a = 412.5\nb = 531.8\nprint((b - a) / a * 100)", "28.921212")]),
    ("28.9%", [step("a, b = 412.5, 531.8"), step("print((b - a) / a)", "0.28921212")]),
    ("3.2%", [step("print(((531.8 / 412.5) ** (1 / 8) - 1) * 100)", "3.2263")]),
    ("119.3", [step("def f(x, y):\n    return y - x\nprint(f(412.5, 531.8))", "119.3")]),
    ("119.3", [step("r = calculate('531.8 - 412.5')\nprint(r)", "531.8 - 412.5 = 119.3")]),
    # the answer was sent back once, then the agent calculated
    ("28.9%", [step("final_answer('It grew by 28.9%')", "It grew by 28.9%"), step("print((531.8 - 412.5) / 412.5 * 100)", "28.92")]),
    ("119.3", [step("t = web_search(query='x', max_results=15)\nprint(t[:3000])"), step("print(531.8 - 412.5)", "119.3")]),
    ("119.3", [step("d = 531.8 - 412.5\nfinal_answer(f'{d:.1f} more, 777 in all')", "119.3 more, 777 in all")]),
])
def test_calculated_numbers_count(value, steps):
    [n] = numbers(value)
    assert _supported(n, steps)


@pytest.mark.parametrize("steps", [
    [step("print(589)", "589")],
    [step("print('589 patients')", "589 patients")],
    [step("n = 589"), step("print(n)", "589")],
    [step("text = 'There were 589 patients'"), step("print(text)", "There were 589 patients")],
    [step("print(600.5 - 11.5)", "589.0")],
    [step("a = 600.5"), step("b = a - 11.5"), step("print(b)", "589.0")],
    [step("a = float('600.5')\nprint(a - 11.5)", "589.0")],
    [step("def f():\n    return 600.5 - 11.5"), step("print(f())", "589.0")],
    [step("rows = []\nrows.append(1)"), step("rows.append(589)"), step("print(rows)", "[1, 589]")],
    [step("print(calculate('600.5 - 11.5'))", "600.5 - 11.5 = 589")],
    [step("c = 'print(600.5 - 11.5)'\nprint(run_python_sandboxed(code=c))", "589.0")],
    [step("final_answer('It had 589 patients')", "It had 589 patients")],
    [step("print(5 +", "589")],
])
def test_invented_numbers_cannot_be_laundered_through_code(steps):
    assert not _supported(numbers("589")[0], steps)


def _supported(n, steps, observations=()):
    from core.claims import _given
    return _given(n, calculated(steps, observations, KNOWN))


@pytest.mark.parametrize("expression,result,ok", [
    ("531.8 - 412.5", "119.3", True), ("119.3", "119.3", False), ("600 - 480.7", "119.3", False),
    ("(531.8-412.5)*1", "119.3", True)])
def test_the_calculator_only_proves_calculations_with_known_numbers(run_ctx, expression, result, ok):
    observe(run_ctx, "calculate", f"{expression} = {result}")
    assert _supported(numbers("119.3")[0], [], run_ctx.observations) is ok


def test_a_calculated_number_is_not_marked_in_an_answer(run):
    answer = "Per centre that is 3234 adults [S1]."
    assert not check(run, answer).ok
    run.code_steps.append(step("print(25871 / 8)", "3233.875"))
    assert check(run, answer).ok


# ---- the model's question --------------------------------------------------------------------------------------
WRONG = "Ibuprofen lowered the risk in adults [S1]."


def test_a_source_about_something_else_is_a_doubt(run):
    asked = []

    def ask(text):
        asked.append(text)
        return "1: OTHER - the source tested aspirin, not ibuprofen"

    report = check(run, WRONG, ask=ask)
    assert report.ok and "S1 does not support" in report.doubts[0]
    assert report.unsupported == {}                               # a note at the end, no mark in the text
    assert "Ibuprofen" in asked[0] and "Aspirin" in asked[0]
    assert check(run, WRONG, ask=ask).doubts and len(asked) == 1  # the verdict is remembered
    assert check(run, WRONG).doubts                               # also by the final check, which has no model


@pytest.mark.parametrize("reply", [
    "", "I think it is fine.", "1: SAME", "1: OTHER", "1: OTHER - the source is unclear", "7: OTHER - about aspirin, not ibuprofen",
    "1: OTHER - about adults, not aspirin",  # aspirin is in the source
    "1: OTHER - about aspirin, not the specific Ibuprofen trial", "1: OTHER - about aspirin, not a review"])
def test_unconfirmed_verdicts_change_nothing(run, reply):
    report = check(run, WRONG, ask=lambda text: reply)
    assert report.ok and not report.doubts and not report.unsupported


def test_a_claim_that_says_what_the_source_is_about_is_right(run):
    answer = "The cited paper is on aspirin rather than ibuprofen [S1]."
    assert not check(run, answer, ask=lambda text: "1: OTHER - the source is about aspirin, not ibuprofen").doubts


def test_a_limited_number_of_claims_is_sent(run):
    asked = []
    answer = "\n".join(f"- Drug{chr(65 + i)}rol lowered the risk [S1]." for i in range(26))
    check(run, answer, ask=lambda text: asked.append(text) or "1: SAME")
    assert [text.count("Claim ") for text in asked] == [8, 8]


def test_a_silent_model_is_asked_only_once(run):
    asked = []
    answer = "\n".join(f"- Drug{chr(65 + i)}rol lowered the risk [S1]." for i in range(16))
    for _ in range(2):
        check(run, answer, ask=lambda text: asked.append(text) or "")
    assert len(asked) == 1


def test_claims_without_an_unknown_name_are_not_sent(run):
    check(run, "Aspirin was tested in adults [S1].", ask=lambda text: pytest.fail("not needed"))


# ---- doubts are sent back once, marks -------------------------------------------------------------------------
def test_doubts_are_sent_back_once_and_then_noted(run):
    verifier = Verifier(run, strict_citations=True, claim_check="send_back")
    final = make_final_answer_check(verifier, max_rejections=2)
    answer = "Aspirin reached 29.15% [S1]."
    with pytest.raises(ValueError, match="S1 does not give 29.15"):
        final(answer, None)
    assert final(answer, None) is True
    assert [(e.payload["ok"], e.payload["sent_back"]) for e in run.events if e.type == "verification"] == [
        (True, True), (True, False)]
    text = verifier.annotate(answer, verifier.check(answer))
    assert text.startswith(answer) and "S1 does not give 29.15" in text and "Cite the source" not in text


def test_marks_keep_sentences_and_tables_valid(run):
    table = "| Drug | Adults |\n|---|---|\n| Aspirin [S1] | 589 |\n| Other | 12 |"
    marked = mark(table, check(run, table).unsupported)
    assert "| Aspirin [S1] | 589 *(589: not in any source)* |" in marked
    assert [line.count("|") for line in marked.splitlines()] == [3] * 4
    text = "It had 589 adults [S1]. It was fine.\n```\nIt had 589 adults [S1].\n```\n"
    assert mark(text, {"It had 589 adults [S1].": "note"}) == text.replace("[S1]. It", "[S1]. *(note)* It")
    assert mark("a\u2028b\n", {}) == "a\u2028b\n"


def test_a_citation_on_its_own_line_belongs_to_the_claim_before():
    claims = split_claims("## Results\nIt had 589 adults.\n[S1]\n- Second point [S2]\n\nSources: [S1], [S2]")
    assert [(c.text, c.ids) for c in claims] == [("It had 589 adults.", ["S1"]), ("- Second point [S2]", ["S2"])]


def test_small_counts_and_years_are_not_checked():
    assert [worth_checking(n) for n in numbers("3 trials in 2024 with 12 arms, 13 sites, 5% and 1.5")] == [
        False, False, False, True, True, True]


# ---- the setting claim_check ----------------------------------------------------------------------------------------
DOUBTFUL = "Aspirin was tested in 589 adults [S1]. The ratio was 29.15% [S1]. The highest certified efficiency was 27% [S2]."


def test_by_default_findings_are_only_notes_below_an_unchanged_answer(run):
    strict = Verifier(run, strict_citations=True, claim_check="send_back").check(DOUBTFUL)
    assert strict.problems and strict.doubts              # so there is something to find
    verifier = Verifier(run, strict_citations=True)
    report = verifier.check(DOUBTFUL)
    assert report.problems == report.doubts == [] and report.unsupported == {}
    assert sorted(report.claim_notes) == sorted(strict.problems + strict.doubts)
    assert make_final_answer_check(verifier)(DOUBTFUL, None) is True    # not sent back
    text = verifier.annotate(DOUBTFUL, report)
    assert text.startswith(DOUBTFUL + "\n")
    notes = text.partition("**Worth checking**")[2]
    assert "589" in notes and "often wrong" in notes and "Remove it" not in notes


def test_the_claim_check_can_be_switched_off(run):
    asked = []
    verifier = Verifier(run, strict_citations=True, claim_check="off", ask=lambda text: asked.append(text) or "")
    report = verifier.check(DOUBTFUL)
    assert report.ok and not report.doubts and not report.claim_notes and not asked
    assert "Worth checking" not in verifier.annotate(DOUBTFUL, report)


@pytest.mark.parametrize("mode", ["notes", "off"])
def test_other_problems_are_sent_back_in_every_mode(run, mode):
    verifier = Verifier(run, strict_citations=True, claim_check=mode)
    assert not verifier.check("Aspirin helps [S9].").ok              # no such source
    assert not verifier.check("Aspirin helps, see https://made-up.example/x [S1].").ok
    assert not verifier.check("Aspirin was tested in 25,871 adults.").ok   # cites nothing


@pytest.mark.parametrize("value,mode", [(None, "notes"), (True, "notes"), (False, "off"), ("off", "off"), ("Send_Back", "send_back")])
def test_values_of_the_setting(value, mode):
    assert claim_check_mode(value) == mode


def test_an_unknown_value_of_the_setting_is_an_error():
    with pytest.raises(ValueError, match="notes"):
        claim_check_mode("sometimes")
