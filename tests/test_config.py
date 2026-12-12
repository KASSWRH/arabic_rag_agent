from config import RAGConfig, settings


def test_default_model_is_not_a_retired_claude_3_model():
    assert settings.llm_model
    assert not settings.llm_model.startswith("claude-3")


def test_max_tokens_leaves_room_for_thinking():
    assert settings.llm_max_tokens >= 4096


def test_search_tool_schema_is_valid():
    tool = RAGConfig.TOOLS[0]
    assert tool["name"] == "search_knowledge_base"
    assert tool["input_schema"]["type"] == "object"
    assert "query" in tool["input_schema"]["required"]
