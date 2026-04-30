"""LLMFactory 单元测试

运行：
    cd llmapi
    python -m pytest tests/test_llm_factory.py -v
"""
import pytest
from unittest.mock import MagicMock, patch


def test_llm_factory_create_invalid_type():
    from core.llm_factory import LLMFactory
    factory = LLMFactory()
    with pytest.raises(ValueError, match="不支持的模型类型"):
        factory.create(model_type="nonexistent_provider", model_name="model")


def test_llm_factory_invalid_temperature():
    from core.llm_factory import LLMFactory
    factory = LLMFactory()
    with pytest.raises(ValueError, match="temperature"):
        factory.create(model_type="openai", model_name="gpt-4o", temperature=3.0)


def test_llm_factory_invalid_top_p():
    from core.llm_factory import LLMFactory
    factory = LLMFactory()
    with pytest.raises(ValueError, match="top_p"):
        factory.create(model_type="openai", model_name="gpt-4o", top_p=2.0)


def test_llm_chat_adapter_chat_with_tools_returns_llm_response():
    from core.llm_factory import LLMChatAdapter
    from core.base import LLMResponse, TextBlock

    mock_llm = MagicMock()
    mock_llm.invoke.return_value = "Hello world"
    adapter = LLMChatAdapter(mock_llm)
    resp = adapter.chat_with_tools(
        prompt="Hi",
        messages=[{"role": "user", "content": "Hi"}],
    )
    assert isinstance(resp, LLMResponse)
    assert resp.stop_reason in ("end_turn", "tool_use")


def test_text_block_type():
    from core.base import TextBlock, ToolUseBlock
    tb = TextBlock(text="hello")
    assert tb.type == "text"
    assert tb.text == "hello"

    tu = ToolUseBlock(id="call_1", name="get_weather", input={"city": "Beijing"})
    assert tu.type == "tool_use"
    assert tu.name == "get_weather"
