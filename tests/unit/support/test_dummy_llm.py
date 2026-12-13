"""The test double's contract: the other tests rely on these canned answers."""

from govassist.api.compliance.tool import compliance_tool
from govassist.api.rag.grading import Verdicts
from govassist.api.workflow.parsing import Subtasks
from tests.support.dummy_llm import DummyLLM

DEMO = (
    "We plan to host a customer-data chatbot in a non-EU region using a third-party model: "
    "which ADRs, security policies and incident runbooks apply?"
)


def test_dummy_is_deterministic():
    client = DummyLLM()
    for kind, prompt in [
        ("grade_batch", "Question: q\n\nChunk 1 (a): c"),
        ("rewrite", "q"),
        ("decompose", DEMO),
        ("request_compliance_check", DEMO),
        ("answer", "- a chunk"),
    ]:
        assert client.invoke(kind, prompt) == client.invoke(kind, prompt)


def test_dummy_rewrite_contract():
    client = DummyLLM()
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


def _tool_call(question):
    return DummyLLM().invoke_tool("request_compliance_check", question, compliance_tool)


def test_dummy_calls_the_compliance_tool_for_the_demo_question():
    assert _tool_call(DEMO) == {
        "data_type": "customer_pii",
        "hosting_region": "us-east",
        "model_type": "third_party_api",
        "scenario": "planned_solution",
    }


def test_dummy_tool_call_sees_an_incident():
    arguments = _tool_call("Customer PII was exposed in us-east through a third-party model API: what now?")
    assert arguments["scenario"] == "incident"


def test_dummy_does_not_call_the_tool_when_a_parameter_is_missing():
    assert _tool_call("Can we process customer data with a self-hosted model?") is None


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
