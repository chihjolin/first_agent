import json
from typing import Any, Sequence, cast

from litellm import completion
from litellm.types.utils import ChatCompletionMessageToolCall, Choices, ModelResponse

from src.worker.agent_runtime.domain.models import (
    LLMMessage,
    LLMResponse,
    ToolCall,
    ToolDefinition,
)
from src.worker.agent_runtime.llm.base import BaseLLM


class LiteLLMClient(BaseLLM):
    """使用 LiteLLM SDK 實作的 LLM Adapter。

    將 Agent Runtime 的 Domain Contract 轉換為 LiteLLM 所需的
    Request 格式，並將 Provider Response 正規化為 Domain Model。

    LiteLLM 負責處理底層 Provider 的通訊與格式差異，
    例如 Ollama、OpenAI 或 Anthropic。

    此 Adapter 目前支援一般文字推論與 Tool Calling，
    不負責實際執行工具。
    """

    def __init__(
        self,
        model: str,
        api_base: str | None = None,
        temperature: float = 0.0,
    ) -> None:
        """初始化 LiteLLM Client。

        Args:
            model: LiteLLM 使用的模型識別名稱，例如
                ``ollama/llama3.2``。
            api_base: Provider API Endpoint，例如 Ollama 的
                ``http://localhost:11434``。若為 None，使用 Provider
                預設設定。
            temperature: LLM Sampling Temperature，預設為 0.0。
        """
        self.model = model
        self.api_base = api_base
        self.temperature = temperature

    def generate(
        self,
        messages: Sequence[LLMMessage],
        tools: Sequence[ToolDefinition] | None = None,
    ) -> LLMResponse:
        """執行一次非 Streaming LLM 推論。

        將 Domain Message 與 ToolDefinition 轉換為 LiteLLM
        Request，呼叫 Provider 完成推論，再將回應轉換為
        Domain LLMResponse。

        支援一般文字回覆與 Tool Calling，但不負責工具執行。

        Args:
            messages: Agent 目前的對話上下文。
            tools: 可選的 Domain ToolDefinition 清單。

        Returns:
            正規化後的 LLMResponse，包含文字內容、Tool Calls
            與模型資訊。

        Raises:
            ValueError: 訊息格式或 Provider 回傳的 Tool Call 不合法。
            json.JSONDecodeError: Tool Call 的 arguments
                無法解析為有效 JSON。
            Exception: LiteLLM 或底層 Provider 發生錯誤時，
                將原始例外向上傳遞。
        """
        # ------------------------------------------
        # 1. 將 Domain Message 轉換為 LiteLLM format
        # ------------------------------------------
        request_messages = self._convert_messages(messages)

        # ------------------------------------------
        # 2. 建立 LiteLLM request
        # ------------------------------------------
        completion_kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": request_messages,
            "temperature": self.temperature,
            "stream": False,
        }

        if self.api_base:
            completion_kwargs["api_base"] = self.api_base

        if tools:
            completion_kwargs["tools"] = self._convert_tools(tools)

        # ------------------------------------------
        # 3. 呼叫 LiteLLM
        # 我們在這個 Adapter 的設計契約裡，不使用 streaming，因此這裡預期的是 ModelResponse
        # ------------------------------------------
        response = cast(
            ModelResponse,
            completion(**completion_kwargs),
        )

        # ------------------------------------------
        # 4. 取得 assistant message
        # ------------------------------------------

        choice = cast(
            Choices,
            response.choices[0],
        )

        message = choice.message

        # ------------------------------------------
        # 5. 將 Tool Calls 轉換為 Domain Model
        # ------------------------------------------
        tool_calls: list[ToolCall] = []

        if message.tool_calls:
            for tool_call in message.tool_calls:

                if not isinstance(
                    tool_call,
                    ChatCompletionMessageToolCall,
                ):
                    raise ValueError("Unsupported tool call type returned by LLM.")

                tool_name = tool_call.function.name

                if not tool_name:
                    raise ValueError(
                        "LLM returned a tool call without a function name."
                    )

                tool_calls.append(
                    ToolCall(
                        id=tool_call.id,
                        name=tool_name,
                        arguments=json.loads(
                            tool_call.function.arguments,
                        ),
                    )
                )

        # ------------------------------------------
        # 6. 將 LiteLLM response 轉換為 Domain Model
        # ------------------------------------------
        return LLMResponse(
            content=message.content,
            tool_calls=tool_calls,
            model=response.model,
            usage={},
        )

    @classmethod
    def _convert_messages(
        cls,
        messages: Sequence[LLMMessage],
    ) -> list[dict[str, Any]]:
        """將 Domain LLMMessage 序列轉換為 LiteLLM 支援的訊息格式。

        Args:
            messages: Agent Runtime 的對話訊息序列。

        Returns:
            LiteLLM 相容的訊息字典清單。

        Raises:
            ValueError: 任一訊息違反角色與欄位契約時。
        """
        return [cls._convert_message(message) for message in messages]

    @staticmethod
    def _convert_message(message: LLMMessage) -> dict[str, Any]:
        """將單一 Domain LLMMessage 轉換為 LiteLLM 訊息字典。

        Args:
            message: 單一對話訊息。

        Returns:
            符合 LiteLLM / OpenAI 規範的訊息字典。

        Raises:
            ValueError: 訊息角色與欄位組合不合法時。
        """
        # 1. 非 assistant 角色不可夾帶 tool_calls
        if message.tool_calls and message.role != "assistant":
            raise ValueError("Only assistant messages can include tool_calls.")

        # 2. 特別處理 role="tool"
        if message.role == "tool":

            # tool_call_id 必須是非空字串
            if (
                not isinstance(message.tool_call_id, str)
                or not message.tool_call_id.strip()
            ):
                raise ValueError("Tool message must include a non-empty tool_call_id.")

            # content 必須是字串，但允許空字串
            if not isinstance(message.content, str):
                raise ValueError("Tool message content must be a string.")

            payload: dict[str, Any] = {
                "role": "tool",
                "tool_call_id": message.tool_call_id,
                "content": message.content,
            }

            if message.name is not None:
                payload["name"] = message.name

            return payload

        # 3. 一般訊息：system / user / assistant
        payload = {
            "role": message.role,
            "content": message.content,
        }

        # 4. Assistant Tool Calls Mapping: 僅在 assistant 確實有 tool_calls 時才加入欄位
        if message.tool_calls:
            payload["tool_calls"] = [
                {
                    "id": tool_call.id,
                    "type": "function",
                    "function": {
                        "name": tool_call.name,
                        # LiteLLM / OpenAI-compatible Tool Call 的 function.arguments 預期是 JSON 字串。所以必須轉換成："{\"city\": \"台中\"}"
                        "arguments": json.dumps(
                            tool_call.arguments,
                            # 讓中文直接保留，而不是轉成 Unicode Escape
                            ensure_ascii=False,
                        ),
                    },
                }
                for tool_call in message.tool_calls
            ]

        return payload

    @staticmethod
    def _convert_tools(
        tools: Sequence[ToolDefinition],
    ) -> list[dict[str, Any]]:
        """將 Domain ToolDefinition 轉換為 LiteLLM Tool Schema。

        將 Provider-neutral 的工具定義映射為 LiteLLM
        所需的 Function Calling 格式，避免 Domain Layer
        直接依賴 Provider-specific Schema。

        Args:
            tools: Agent Runtime 的工具定義清單。

        Returns:
            LiteLLM 相容的 Function Tool Schema 清單。
        """
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            }
            for tool in tools
        ]
