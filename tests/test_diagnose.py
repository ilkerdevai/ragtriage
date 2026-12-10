import pytest

from ragtriage import Case, Chunk, Config, Corpus, diagnose_case, load_cases, load_chunks, triage
from ragtriage.judge import JudgeError, Verdict

EXPECTED = {
    "q01": None,
    "q02": None,
    "q03": None,
    "q04": "missing_from_corpus",
    "q05": "chunk_boundary",
    "q06": "retrieval_miss_lexical",
    "q07": "retrieval_miss_semantic",
    "q08": "buried_evidence",
    "q09": "hallucination",
    "q10": "false_refusal",
    "q11": "generation_error",
    "q12": None,
}


@pytest.fixture
def report(demo_traces, demo_corpus):
    return triage(load_cases(demo_traces), Corpus(load_chunks(demo_corpus)))


def test_demo_finds_every_root_cause(report):
    got = {d.case.id: (d.cause.code if d.cause else None) for d in report.diagnoses}
    assert got == EXPECTED


def test_report_summary(report):
    assert (report.total, report.passed, report.failed) == (12, 4, 8)
    assert report.accuracy == pytest.approx(4 / 12)
    assert report.by_stage() == {"Ingestion": 1, "Chunking": 1, "Retrieval": 2, "Ranking": 1, "Generation": 3}
    plan = report.fix_plan()
    assert [i.cause.stage for i in plan][:2] == ["Ingestion", "Chunking"]  # ties go upstream first
    data = report.to_dict()
    assert data["summary"]["failed"] == 8 and len(data["cases"]) == 12


def test_correct_but_ungrounded_is_flagged(report):
    q03 = next(d for d in report.diagnoses if d.case.id == "q03")
    assert q03.passed
    assert any("memory" in n for n in q03.notes)


def test_explanations_name_the_chunks(report):
    by_id = {d.case.id: d for d in report.diagnoses}
    assert "billing-3" in by_id["q05"].explanation and "billing-4" in by_id["q05"].explanation
    assert by_id["q05"].signals.split_across == ["billing-3", "billing-4"]
    assert by_id["q06"].signals.lexical_rank == 1
    assert by_id["q08"].signals.evidence_rank == 6
    assert by_id["q09"].signals.unsupported_numbers == ["100"]


def test_without_corpus_falls_back_to_retrieval_miss(demo_traces):
    report = triage(load_cases(demo_traces))
    codes = {d.case.id: (d.cause.code if d.cause else None) for d in report.diagnoses}
    for qid in ("q04", "q05", "q06", "q07"):
        assert codes[qid] == "retrieval_miss"
    assert report.corpus_size is None


def _case(**kw):
    base = dict(
        question="How long is the trial?",
        answer="30 days.",
        expected_answer="14 days",
        retrieved=[Chunk("Every workspace starts with a 14-day free trial.")],
    )
    base.update(kw)
    return Case(**base)


def test_short_expected_answer_is_inconclusive():
    d = diagnose_case(
        _case(
            question="Is 2FA required?",
            expected_answer="Yes",
            answer="No, it is optional.",
            retrieved=[Chunk("Admins can enforce two-factor authentication.")],
        )
    )
    assert d.cause.code == "inconclusive"
    assert d.confidence == "low"


def test_label_overrides_heuristic():
    assert diagnose_case(_case(correct=True)).passed
    assert not diagnose_case(_case(answer="14 days", correct=False)).passed


def test_yes_no_answers():
    case = _case(question="Is SSO available?", expected_answer="Yes", answer="Yes, via SAML.", retrieved=[])
    assert diagnose_case(case).passed
    case = _case(question="Is SSO available?", expected_answer="Yes", answer="No.", retrieved=[])
    assert not diagnose_case(case).passed


def test_evidence_split_over_two_retrieved_chunks_counts_as_retrieved():
    case = _case(
        question="What SLA do Enterprise plans include?",
        expected_answer="99.95%",
        evidence="Enterprise plans include a 99.95% uptime SLA",
        answer="Enterprise plans include a 99.95 uptime SLA",
        retrieved=[Chunk("Enterprise plans include a"), Chunk("99.95% uptime SLA with service credits.")],
    )
    case.answer = "They include a 99.9% SLA."
    d = diagnose_case(case)
    assert d.signals.evidence_rank == 2
    assert d.cause.code == "hallucination"


def test_buried_rank_is_configurable():
    chunks = [Chunk(f"Unrelated chunk number {i} about billing.") for i in range(5)]
    chunks.append(Chunk("The trial lasts 14 days."))
    case = _case(retrieved=chunks, answer="The trial is 30 days long.")
    case.answer = "The trial lasts 14 weeks."
    assert diagnose_case(case).cause.code == "buried_evidence"
    assert diagnose_case(case, config=Config(buried_rank=10)).cause.code != "buried_evidence"


class StubJudge:
    model = "stub"

    def __init__(self, verdict=None, error=False):
        self.verdict, self.error = verdict, error

    def judge(self, question, answer, expected, context):
        if self.error:
            raise JudgeError("offline")
        return self.verdict


def test_llm_judge_decides_correctness_and_grounding():
    case = _case(answer="Two weeks.")  # paraphrase the heuristic cannot match
    assert not diagnose_case(case).passed
    d = diagnose_case(case, judge=StubJudge(Verdict(correct=True, grounded=True)))
    assert d.passed and d.signals.correctness_source == "llm"
    assert triage([case], judge=StubJudge(Verdict(True, True))).judge == "stub"


def test_judge_failure_falls_back_to_heuristics():
    d = diagnose_case(_case(answer="14 days"), judge=StubJudge(error=True))
    assert d.passed
    assert any("heuristics" in n for n in d.notes)


def test_triage_accepts_plain_dicts():
    report = triage(
        [
            {
                "user_input": "Trial length?",
                "response": "14 days",
                "reference": "14 days",
                "retrieved_contexts": ["The trial lasts 14 days."],
            }
        ],
        corpus=["The trial lasts 14 days.", "Billing is monthly."],
    )
    assert report.passed == 1 and report.corpus_size == 2
