import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.worker.agent_runtime.domain.models import LLMMessage, ToolDefinition
from src.worker.agent_runtime.llm.litellm_client import LiteLLMClient


@pytest.fixture
def llm() -> LiteLLMClient:
    """建立測試用 LiteLLMClient。"""
    return LiteLLMClient(
        model="ollama/llama3.2",
        api_base="http://localhost:11434",
        temperature=0.0,
    )


@pytest.fixture
def tool_definition() -> ToolDefinition:
    """建立測試用 Domain ToolDefinition。"""
    return ToolDefinition(
        name="get_weather",
        description="取得指定城市的天氣。",
        parameters={
            "type": "object",
            "properties": {
                "city": {
                    "type": "string",
                    "description": "城市名稱。",
                }
            },
            "required": ["city"],
        },
    )


def build_llm_response(
    content: str | None = "測試回覆", tool_calls: list | None = None
) -> SimpleNamespace:
    """建立模擬 LiteLLM ModelResponse。

    Args:
        content: Assistant message 的文字內容。
        tool_calls: Assistant message 的 Tool Calls。

    Returns:
        符合 LiteLLM Response 使用欄位的測試物件。
    """
    message = SimpleNamespace(
        content=content,
        tool_calls=tool_calls or [],
    )

    choice = SimpleNamespace(message=message)

    return SimpleNamespace(
        choices=[choice],
        model="ollama/llama3.2",
    )


def test_convert_tools_maps_domain_definition_to_litellm_schema(
    llm: LiteLLMClient,
    tool_definition: ToolDefinition,
) -> None:
    """驗證 Domain ToolDefinition 能正確轉換為 LiteLLM Schema。"""
    result = llm._convert_tools([tool_definition])

    assert result == [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "取得指定城市的天氣。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {
                            "type": "string",
                            "description": "城市名稱。",
                        }
                    },
                    "required": ["city"],
                },
            },
        }
    ]


def test_generate_maps_text_response_and_request(
    llm: LiteLLMClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """驗證一般文字推論的 Request 與 Response 映射。"""
    mock_completion = MagicMock(
        return_value=build_llm_response(content="這是一段測試回覆。")
    )

    monkeypatch.setattr(
        "src.worker.agent_runtime.llm.litellm_client.completion",
        mock_completion,
    )

    response = llm.generate(
        messages=[
            LLMMessage(
                role="system",
                content="你是一個助理。",
            ),
            LLMMessage(
                role="user",
                content="請介紹自己。",
            ),
        ]
    )

    mock_completion.assert_called_once_with(
        model="ollama/llama3.2",
        messages=[
            {
                "role": "system",
                "content": "你是一個助理。",
            },
            {
                "role": "user",
                "content": "請介紹自己。",
            },
        ],
        temperature=0.0,
        stream=False,
        api_base="http://localhost:11434",
    )

    assert response.content == "這是一段測試回覆。"
    assert response.tool_calls == []
    assert response.model == "ollama/llama3.2"
    assert response.usage == {}


def test_generate_maps_tool_definition_before_calling_provider(
    llm: LiteLLMClient,
    tool_definition: ToolDefinition,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """驗證 generate 將 Domain ToolDefinition 轉換後才傳給 Provider。"""
    mock_completion = MagicMock(return_value=build_llm_response())

    monkeypatch.setattr(
        "src.worker.agent_runtime.llm.litellm_client.completion",
        mock_completion,
    )

    llm.generate(
        messages=[
            LLMMessage(
                role="user",
                content="查詢台南天氣。",
            )
        ],
        tools=[tool_definition],
    )

    request_kwargs = mock_completion.call_args.kwargs

    assert request_kwargs["tools"] == llm._convert_tools([tool_definition])

    assert request_kwargs["tools"][0]["function"]["name"] == "get_weather"


def test_generate_omits_optional_parameters_when_not_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """驗證未設定 api_base 和 tools 時，不傳入對應參數。"""
    llm = LiteLLMClient(
        model="ollama/llama3.2",
        api_base=None,
    )

    mock_completion = MagicMock(return_value=build_llm_response())

    monkeypatch.setattr(
        "src.worker.agent_runtime.llm.litellm_client.completion",
        mock_completion,
    )

    llm.generate(
        messages=[
            LLMMessage(
                role="user",
                content="Hello",
            ),
        ],
        tools=None,
    )

    request_kwargs = mock_completion.call_args.kwargs

    assert "api_base" not in request_kwargs
    assert "tools" not in request_kwargs


@pytest.mark.parametrize("tools", [None, []])
def test_generate_omits_empty_tools(
    llm: LiteLLMClient,
    tools: list[ToolDefinition] | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """驗證 None 或空工具清單不會傳入 Provider。"""
    mock_completion = MagicMock(return_value=build_llm_response())

    monkeypatch.setattr(
        "src.worker.agent_runtime.llm.litellm_client.completion",
        mock_completion,
    )

    llm.generate(
        messages=[
            LLMMessage(
                role="user",
                content="Hello",
            ),
        ],
        tools=tools,
    )

    assert "tools" not in mock_completion.call_args.kwargs


def test_convert_tools_supports_multiple_definitions(
    llm: LiteLLMClient,
    tool_definition: ToolDefinition,
) -> None:
    """驗證多個 ToolDefinition 能依照原順序完成轉換。"""
    second_tool = ToolDefinition(
        name="search_documents",
        description="搜尋文件。",
        parameters={
            "type": "object",
            "properties": {},
        },
    )

    result = llm._convert_tools(
        [
            tool_definition,
            second_tool,
        ]
    )

    assert len(result) == 2
    assert result[0]["function"]["name"] == "get_weather"
    assert result[1]["function"]["name"] == "search_documents"
