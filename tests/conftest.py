"""
Shared test setup: dummy API keys so the settings load without real credentials.
No test calls Anthropic or Pinecone; the client and retriever are replaced by fakes.
"""
import os
from types import SimpleNamespace

import pytest

os.environ.setdefault("ANTHROPIC_API_KEY", "test-anthropic-key")
os.environ.setdefault("PINECONE_API_KEY", "test-pinecone-key")


class FakeMessages:
    """Records every create() call and returns queued responses in order."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.responses.pop(0)


class FakeClient:
    """Stands in for anthropic.Anthropic; beta and non-beta share one queue."""

    def __init__(self, responses):
        self.messages = FakeMessages(responses)
        self.beta = SimpleNamespace(messages=self.messages)


class FakeRetriever:
    def __init__(self, documents=None):
        self.documents = documents or []
        self.queries = []

    def search(self, query, top_k=5, **kwargs):
        self.queries.append(query)
        return self.documents[:top_k]


def text_block(text):
    return SimpleNamespace(type="text", text=text)


def tool_use_block(query, block_id="toolu_test"):
    return SimpleNamespace(
        type="tool_use", name="search_knowledge_base", input={"query": query}, id=block_id
    )


def message(*blocks, stop_reason="end_turn"):
    return SimpleNamespace(content=list(blocks), stop_reason=stop_reason)


@pytest.fixture
def make_agent(monkeypatch):
    """Build an ArabicRAGAgent wired to a fake client and fake retriever."""
    import agent as agent_module

    def _make(responses, documents=None):
        retriever = FakeRetriever(documents)
        monkeypatch.setattr(agent_module, "get_retriever", lambda: retriever)
        rag_agent = agent_module.ArabicRAGAgent()
        rag_agent.client = FakeClient(responses)
        return rag_agent, rag_agent.client.messages, retriever

    return _make
