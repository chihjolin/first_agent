from abc import ABC, abstractmethod

from src.worker.agent_runtime.domain.models import ToolCall, ToolDefinition, ToolResult


class BaseTool(ABC):
    """Agent Runtime 的工具抽象介面。

    定義工具的描述方式及執行契約，
    讓 Agent Orchestration 不需要依賴個別 Tool 的實作。
    """

    @property
    @abstractmethod
    def definition(self) -> ToolDefinition:
        """取得工具定義。

        Returns:
            工具名稱、描述及輸入參數 Schema。
        """
        raise NotImplementedError

    @abstractmethod
    def execute(
        self,
        tool_call: ToolCall,
    ) -> ToolResult:
        """執行工具。

        Args:
            tool_call: LLM 所產生的工具呼叫請求。

        Returns:
            對應此次 Tool Call 的執行結果。
        """
        raise NotImplementedError
