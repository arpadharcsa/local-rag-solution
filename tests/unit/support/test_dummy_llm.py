"""The test double's contract: the other tests rely on these canned answers."""

from govassist.api.llm import Verdict
from govassist.api.rag.grading import Verdicts
from govassist.api.workflow.parsing import ComplianceParams, Subtasks
from tests.support.dummy_llm import DummyLLM

DEMO = (
    "We plan to host a customer-data chatbot in a non-EU region using a third-party model: "
    "which ADRs, security policies and incident runbooks apply?"
)


def test_dummy_is_deterministic():
    client = DummyLLM()
    for kind, prompt in [
        ("grade", "Question: q\nChunk: c"),
        ("rewrite", "q"),
        ("decompose", DEMO),
        ("extract_params", DEMO),
        ("answer", "- a chunk"),
    ]:
        assert client.invoke(kind, prompt) == client.invoke(kind, prompt)


def test_dummy_grade_and_rewrite_contract():
    client = DummyLLM()
    assert client.invoke_structured("grade", "anything", Verdict).yes
    rewritten = client.invoke("rewrite", "q")
    assert rewritten.startswith("q ") and len(rewritten) > 2
    # a second rewrite of the rewritten query adds a different keyword
    assert client.invoke("rewrite", rewritten) != rewritten


def test_dummy_decompose_multi_topic_gives_2_to_4_subtasks():
    subtasks = DummyLLM().invoke_structured("decompose", DEMO, Subtasks).root
    assert 2 <= len(subtasks) <= 4
    assert all(isinstance(s, str) and s for s in subtasks)
    assert len(subtasks) == 3


def test_dummy_decompose_single_topic_gives_one_subtask():
    q = "Which region may we host customer data in?"
    assert DummyLLM().invoke_structured("decompose", q, Subtasks).root == [q]


def test_dummy_extract_params_demo_question():
    params = DummyLLM().invoke_structured("extract_params", DEMO, ComplianceParams).model_dump()
    assert params == {
        "data_type": "customer_pii",
        "hosting_region": "us-east",
        "model_type": "third_party_api",
        "scenario": None,
    }


def test_dummy_extract_params_sees_an_incident():
    question = "Customer PII was exposed in us-east through a third-party model API: what now?"
    params = DummyLLM().invoke_structured("extract_params", question, ComplianceParams).model_dump()
    assert params["scenario"] == "incident"


def test_dummy_extract_params_undeterminable_gives_nulls():
    params = DummyLLM().invoke_structured("extract_params", "How do we rotate secrets?", ComplianceParams).model_dump()
    assert params == {"data_type": None, "hosting_region": None, "model_type": None, "scenario": None}


def test_dummy_answer_is_template_from_chunks():
    prompt = (
        "Question: x\nContext:\n- [a.md] EU only\n- [b.md] No third party\n"
        "Compliance: FAIL DR-01\nUnanswered: sub-task 2"
    )
    answer = DummyLLM().invoke("answer", prompt)
    for needle in ("a.md", "b.md", "DR-01", "Unanswered"):
        assert needle in answer


def test_dummy_batch_grade_answers_one_yes_per_chunk():
    answer = DummyLLM().invoke_structured("grade_batch", "Question: q\n\nChunk 1 (a): x\n\nChunk 2 (b): y", Verdicts)
    assert answer.root == ["yes", "yes"]
