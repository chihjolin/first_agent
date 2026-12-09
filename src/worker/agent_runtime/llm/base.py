from abc import ABC, abstractmethod
from typing import Sequence

from src.worker.agent_runtime.domain.models import (
    LLMMessage,
    LLMResponse,
    ToolDefinition,
)


class BaseLLM(ABC):
    """Agent Runtime 的 LLM 抽象介面。

    定義 Agent Runtime 與 Large Language Model 之間的統一契約，
    隔離上層 Agent Orchestration 與底層 LLM Provider 的實作差異。

    具體 Provider 應透過 Adapter 實作此介面，例如 LiteLLM、
    OpenAI 或其他 LLM Client。

    Attributes:
        此介面不定義實例屬性。
    """

    @abstractmethod
    def generate(
        self,
        messages: Sequence[LLMMessage],
        tools: Sequence[ToolDefinition] | None = None,
    ) -> LLMResponse:
        """根據對話上下文產生 LLM 回應。

        Args:
            messages: Agent 目前的對話上下文，包含 system、user、
                assistant 或 tool 等訊息。
            tools: 可選的工具定義清單。若提供，LLM 可以根據
                對話內容決定是否產生 ToolCall。

        Returns:
            統一的 LLMResponse，包含文字回覆、工具呼叫及模型資訊。

        Raises:
            NotImplementedError: 子類別尚未實作此方法時。
        """
        raise NotImplementedError
