import asyncio

from agent import AgentDecision
from config import settings
from retriever import Document
from tests.conftest import message, text_block, tool_use_block


def test_direct_answer_without_search(make_agent):
    rag_agent, calls, retriever = make_agent([message(text_block("الرياض هي عاصمة السعودية."))])

    response = asyncio.run(rag_agent.process_query("ما عاصمة السعودية؟"))

    assert response.decision == AgentDecision.DIRECT_ANSWER
    assert "الرياض" in response.answer
    assert retriever.queries == []
    request = calls.calls[0]
    assert request["model"] == settings.llm_model
    # Current Claude models reject sampling parameters.
    assert "temperature" not in request


def test_tool_use_runs_search_then_answers_from_sources(make_agent):
    docs = [Document(id="doc_0", text="وثيقة عن سياسة الإجازات", metadata={}, score=0.9)]
    rag_agent, calls, retriever = make_agent(
        [
            message(tool_use_block("سياسة الإجازات"), stop_reason="tool_use"),
            message(text_block("وفقاً للمصدر 1، الإجازة السنوية 30 يوماً.")),
        ],
        documents=docs,
    )

    response = asyncio.run(rag_agent.process_query("كم يوم الإجازة السنوية؟"))

    assert retriever.queries == ["سياسة الإجازات"]
    assert response.decision == AgentDecision.SEARCH_KNOWLEDGE_BASE
    assert "30 يوماً" in response.answer
    assert [s.id for s in response.sources] == ["doc_0"]
    assert len(calls.calls) == 2
    assert all("temperature" not in c for c in calls.calls)


def test_refusal_returns_a_safe_answer(make_agent):
    rag_agent, _, _ = make_agent([message(stop_reason="refusal")])

    response = asyncio.run(rag_agent.process_query("سؤال"))

    assert response.answer
    assert "refusal" in response.reasoning


def test_refusal_fallback_is_requested_when_enabled(make_agent, monkeypatch):
    monkeypatch.setattr(settings, "llm_refusal_fallback", True)
    rag_agent, calls, _ = make_agent([message(text_block("ok"))])

    asyncio.run(rag_agent.process_query("سؤال"))

    assert calls.calls[0]["fallbacks"] == "default"


def test_no_fallback_params_when_disabled(make_agent, monkeypatch):
    monkeypatch.setattr(settings, "llm_refusal_fallback", False)
    rag_agent, calls, _ = make_agent([message(text_block("ok"))])

    asyncio.run(rag_agent.process_query("سؤال"))

    assert "fallbacks" not in calls.calls[0]
    assert "betas" not in calls.calls[0]
