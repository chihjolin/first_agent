import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from litellm.types.utils import ChatCompletionMessageToolCall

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
    """建立測試用天氣工具定義。"""
    return ToolDefinition(
        name="get_weather",
        description="取得指定城市的天氣。",
        parameters={
            "type": "object",
            "properties": {
                "city": {
                    "type": "string",
                }
            },
            "required": ["city"],
        },
    )


def build_tool_call(
    name: str = "get_weather",
    arguments: str = '{"city": "台中"}',
) -> ChatCompletionMessageToolCall:
    """建立 LiteLLM Tool Call 測試物件。

    Args:
        name: Tool Function 名稱。
        arguments: JSON 格式的工具參數。

    Returns:
        LiteLLM ChatCompletionMessageToolCall。
    """
    return ChatCompletionMessageToolCall(
        id="call_123",
        type="function",
        function={
            "name": name,
            "arguments": arguments,
        },
    )


def build_llm_response(
    tool_calls: list,
) -> SimpleNamespace:
    """建立包含 Tool Calls 的模擬 LiteLLM Response。

    Args:
        tool_calls: LiteLLM Tool Call 清單。

    Returns:
        符合 LiteLLM Response 使用欄位的測試物件。
    """
    message = SimpleNamespace(
        content=None,
        tool_calls=tool_calls,
    )

    choice = SimpleNamespace(message=message)

    return SimpleNamespace(
        choices=[choice],
        model="ollama/llama3.2",
    )


def test_generate_maps_tool_call_response(
    llm: LiteLLMClient,
    tool_definition: ToolDefinition,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """驗證 LiteLLM Tool Call 能正確轉換成 Domain ToolCall。"""
    mock_completion = MagicMock(return_value=build_llm_response([build_tool_call()]))

    monkeypatch.setattr(
        "src.worker.agent_runtime.llm.litellm_client.completion",
        mock_completion,
    )

    response = llm.generate(
        messages=[
            LLMMessage(
                role="user",
                content="請查詢台中天氣。",
            )
        ],
        tools=[tool_definition],
    )

    assert response.content is None
    assert len(response.tool_calls) == 1

    tool_call = response.tool_calls[0]

    assert tool_call.id == "call_123"
    assert tool_call.name == "get_weather"
    assert tool_call.arguments == {"city": "台中"}

    assert response.model == "ollama/llama3.2"


def test_generate_maps_multiple_tool_calls(
    llm: LiteLLMClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """驗證多個 Tool Calls 都能正確轉換並保留順序。"""
    mock_completion = MagicMock(
        return_value=build_llm_response(
            [
                build_tool_call(
                    name="get_weather",
                    arguments='{"city": "台南"}',
                ),
                ChatCompletionMessageToolCall(
                    id="call_456",
                    type="function",
                    function={
                        "name": "search_documents",
                        "arguments": '{"query": "產品規格"}',
                    },
                ),
            ]
        )
    )

    monkeypatch.setattr(
        "src.worker.agent_runtime.llm.litellm_client.completion",
        mock_completion,
    )

    response = llm.generate(
        messages=[
            LLMMessage(
                role="user",
                content="查詢天氣及文件。",
            )
        ]
    )

    assert len(response.tool_calls) == 2

    assert response.tool_calls[0].id == "call_123"
    assert response.tool_calls[0].name == "get_weather"
    assert response.tool_calls[0].arguments == {"city": "台南"}

    assert response.tool_calls[1].id == "call_456"
    assert response.tool_calls[1].name == "search_documents"
    assert response.tool_calls[1].arguments == {"query": "產品規格"}


def test_generate_raises_value_error_for_unsupported_tool_call_type(
    llm: LiteLLMClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """驗證不支援的 Tool Call 型別會觸發 ValueError。"""
    mock_completion = MagicMock(return_value=build_llm_response([object()]))

    monkeypatch.setattr(
        "src.worker.agent_runtime.llm.litellm_client.completion",
        mock_completion,
    )

    with pytest.raises(
        ValueError,
        match="Unsupported tool call type",
    ):
        llm.generate(
            messages=[
                LLMMessage(
                    role="user",
                    content="測試",
                )
            ]
        )


def test_generate_raises_value_error_when_tool_name_is_missing(
    llm: LiteLLMClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """驗證 Tool Call 缺少 Function Name 時會觸發 ValueError。"""
    tool_call = MagicMock(spec=ChatCompletionMessageToolCall)
    tool_call.id = "call_123"
    tool_call.function = SimpleNamespace(
        name=None,
        arguments="{}",
    )

    mock_completion = MagicMock(return_value=build_llm_response([tool_call]))

    monkeypatch.setattr(
        "src.worker.agent_runtime.llm.litellm_client.completion",
        mock_completion,
    )

    with pytest.raises(
        ValueError,
        match="without a function name",
    ):
        llm.generate(
            messages=[
                LLMMessage(
                    role="user",
                    content="測試",
                )
            ]
        )


def test_generate_propagates_json_decode_error(
    llm: LiteLLMClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """驗證 Tool Arguments 格式錯誤時會傳遞 JSONDecodeError。"""
    mock_completion = MagicMock(
        return_value=build_llm_response(
            [
                build_tool_call(
                    arguments="{'city': ",
                )
            ]
        )
    )

    monkeypatch.setattr(
        "src.worker.agent_runtime.llm.litellm_client.completion",
        mock_completion,
    )

    with pytest.raises(json.JSONDecodeError):
        llm.generate(
            messages=[
                LLMMessage(
                    role="user",
                    content="測試",
                )
            ]
        )


def test_generate_propagates_provider_exception(
    llm: LiteLLMClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """驗證 Provider 發生例外時會向上傳遞。"""
    mock_completion = MagicMock(side_effect=RuntimeError("Provider connection failed"))

    monkeypatch.setattr(
        "src.worker.agent_runtime.llm.litellm_client.completion",
        mock_completion,
    )

    with pytest.raises(
        RuntimeError,
        match="Provider connection failed",
    ):
        llm.generate(
            messages=[
                LLMMessage(
                    role="user",
                    content="測試",
                )
            ]
        )
