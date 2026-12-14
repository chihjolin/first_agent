import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from litellm.types.utils import ChatCompletionMessageToolCall

from src.worker.agent_runtime.domain.models import LLMMessage, ToolCall, ToolDefinition
from src.worker.agent_runtime.llm.litellm_client import LiteLLMClient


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


def test_generate_maps_tool_call_response(
    llm: LiteLLMClient,
    tool_definition: ToolDefinition,
    llm_response_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """驗證 LiteLLM Tool Call 能正確轉換成 Domain ToolCall。"""
    mock_completion = MagicMock(
        return_value=llm_response_factory(
            content=None,
            tool_calls=[build_tool_call()],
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
    llm_response_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """驗證多個 Tool Calls 都能正確轉換並保留順序。"""
    mock_completion = MagicMock(
        return_value=llm_response_factory(
            content=None,
            tool_calls=[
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
            ],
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
    llm_response_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """驗證不支援的 Tool Call 型別會觸發 ValueError。"""
    mock_completion = MagicMock(
        return_value=llm_response_factory(
            content=None,
            tool_calls=[object()],
        )
    )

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
    llm_response_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """驗證 Tool Call 缺少 Function Name 時會觸發 ValueError。"""
    tool_call = MagicMock(spec=ChatCompletionMessageToolCall)
    tool_call.id = "call_123"
    tool_call.function = SimpleNamespace(
        name=None,
        arguments="{}",
    )

    mock_completion = MagicMock(
        return_value=llm_response_factory(
            content=None,
            tool_calls=[tool_call],
        )
    )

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
    llm_response_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """驗證 Tool Arguments 格式錯誤時會傳遞 JSONDecodeError。"""
    mock_completion = MagicMock(
        return_value=llm_response_factory(
            content=None,
            tool_calls=[
                build_tool_call(
                    arguments="{'city': ",
                )
            ],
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


def test_generate_maps_assistant_message_with_tool_calls(
    llm: LiteLLMClient,
    llm_response_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """驗證包含 tool_calls 的 assistant 訊息能正確序列化後送給 Provider。"""
    mock_completion = MagicMock(
        return_value=llm_response_factory(
            content="OK",
            tool_calls=[],
        )
    )

    monkeypatch.setattr(
        "src.worker.agent_runtime.llm.litellm_client.completion",
        mock_completion,
    )

    llm.generate(
        messages=[
            LLMMessage(
                role="assistant",
                content=None,
                tool_calls=[
                    ToolCall(
                        id="call_123",
                        name="get_weather",
                        arguments={"city": "台中"},
                    )
                ],
            )
        ]
    )

    sent_messages = mock_completion.call_args.kwargs["messages"]

    assert len(sent_messages) == 1

    sent_message = sent_messages[0]

    assert sent_message["role"] == "assistant"
    assert sent_message["content"] is None

    assert len(sent_message["tool_calls"]) == 1

    sent_tool_call = sent_message["tool_calls"][0]

    assert sent_tool_call["id"] == "call_123"
    assert sent_tool_call["type"] == "function"
    assert sent_tool_call["function"]["name"] == "get_weather"
    assert isinstance(sent_tool_call["function"]["arguments"], str)
    assert json.loads(sent_tool_call["function"]["arguments"]) == {"city": "台中"}


def test_generate_omits_tool_calls_for_plain_assistant_message(
    llm: LiteLLMClient,
    llm_response_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """驗證一般 assistant 回覆不會夾帶空的 tool_calls 欄位。"""
    mock_completion = MagicMock(
        return_value=llm_response_factory(
            content="完成",
            tool_calls=[],
        )
    )
    monkeypatch.setattr(
        "src.worker.agent_runtime.llm.litellm_client.completion",
        mock_completion,
    )

    llm.generate(
        messages=[
            LLMMessage(
                role="assistant",
                content="你好，請問需要什麼協助？",
            )
        ]
    )

    sent_message = mock_completion.call_args.kwargs["messages"][0]

    assert sent_message == {
        "role": "assistant",
        "content": "你好，請問需要什麼協助？",
    }
    assert "tool_calls" not in sent_message


def test_generate_maps_tool_message_with_and_without_name(
    llm: LiteLLMClient,
    llm_response_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """驗證 role='tool' 訊息正確帶入 tool_call_id，且僅在有值時帶入 name。"""
    mock_completion = MagicMock(return_value=llm_response_factory())
    monkeypatch.setattr(
        "src.worker.agent_runtime.llm.litellm_client.completion",
        mock_completion,
    )

    llm.generate(
        messages=[
            LLMMessage(
                role="tool",
                tool_call_id="call_123",
                name="get_weather",
                content='{"temp": 26}',
            ),
            LLMMessage(
                role="tool",
                tool_call_id="call_456",
                name=None,
                content="",
            ),
        ]
    )

    sent_messages = mock_completion.call_args.kwargs["messages"]
    assert sent_messages == [
        {
            "role": "tool",
            "tool_call_id": "call_123",
            "name": "get_weather",
            "content": '{"temp": 26}',
        },
        {
            "role": "tool",
            "tool_call_id": "call_456",
            "content": "",
        },
    ]


def test_generate_maps_full_multi_turn_tool_calling_conversation(
    llm: LiteLLMClient,
    tool_definition: ToolDefinition,
    llm_response_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """驗證完整多輪 Tool Calling 對話歷程能正確轉換並產生最終回覆。"""
    final_response = llm_response_factory(
        content="台中目前晴天，氣溫 26 度。",
        tool_calls=[],
    )

    mock_completion = MagicMock(return_value=final_response)

    monkeypatch.setattr(
        "src.worker.agent_runtime.llm.litellm_client.completion",
        mock_completion,
    )

    messages = [
        LLMMessage(role="system", content="你是天氣助理。"),
        LLMMessage(role="user", content="台中天氣如何？"),
        LLMMessage(
            role="assistant",
            content=None,
            tool_calls=[
                ToolCall(
                    id="call_123",
                    name="get_weather",
                    arguments={"city": "台中"},
                )
            ],
        ),
        LLMMessage(
            role="tool",
            tool_call_id="call_123",
            name="get_weather",
            content='{"condition": "晴天", "temp": 26}',
        ),
    ]

    response = llm.generate(messages=messages, tools=[tool_definition])

    sent_messages = mock_completion.call_args.kwargs["messages"]

    assert len(sent_messages) == 4

    assert sent_messages[0] == {
        "role": "system",
        "content": "你是天氣助理。",
    }

    assert sent_messages[1] == {
        "role": "user",
        "content": "台中天氣如何？",
    }

    assert sent_messages[2]["role"] == "assistant"
    assert sent_messages[2]["tool_calls"][0]["id"] == "call_123"
    assert json.loads(sent_messages[2]["tool_calls"][0]["function"]["arguments"]) == {
        "city": "台中"
    }

    assert sent_messages[3] == {
        "role": "tool",
        "tool_call_id": "call_123",
        "name": "get_weather",
        "content": '{"condition": "晴天", "temp": 26}',
    }

    assert response.content == "台中目前晴天，氣溫 26 度。"
    assert response.tool_calls == []


def test_generate_raises_value_error_when_tool_message_missing_tool_call_id(
    llm: LiteLLMClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """驗證 tool 訊息缺少 tool_call_id 時應在呼叫 Provider 前直接拒絕。"""
    mock_completion = MagicMock()
    monkeypatch.setattr(
        "src.worker.agent_runtime.llm.litellm_client.completion",
        mock_completion,
    )

    with pytest.raises(ValueError, match="tool_call_id"):
        llm.generate(
            messages=[
                LLMMessage(
                    role="tool",
                    tool_call_id=None,
                    content="result",
                ),
            ]
        )

    mock_completion.assert_not_called()


@pytest.mark.parametrize("content", [None, 123])
def test_generate_raises_value_error_when_tool_message_content_is_not_string(
    llm: LiteLLMClient,
    content,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """驗證 tool 訊息的 content 必須為字串。"""
    mock_completion = MagicMock()

    monkeypatch.setattr(
        "src.worker.agent_runtime.llm.litellm_client.completion",
        mock_completion,
    )

    with pytest.raises(ValueError, match="content"):
        llm.generate(
            messages=[
                LLMMessage(
                    role="tool",
                    tool_call_id="call_123",
                    content=content,
                )
            ]
        )

    mock_completion.assert_not_called()


def test_generate_raises_value_error_when_non_assistant_message_has_tool_calls(
    llm: LiteLLMClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """驗證非 assistant 角色夾帶 tool_calls 時應直接拒絕。"""
    mock_completion = MagicMock()
    monkeypatch.setattr(
        "src.worker.agent_runtime.llm.litellm_client.completion",
        mock_completion,
    )

    with pytest.raises(ValueError, match="assistant"):
        llm.generate(
            messages=[
                LLMMessage(
                    role="user",
                    content="幫我查天氣",
                    tool_calls=[
                        ToolCall(
                            id="call_123",
                            name="get_weather",
                            arguments={},
                        )
                    ],
                )
            ]
        )

    mock_completion.assert_not_called()
