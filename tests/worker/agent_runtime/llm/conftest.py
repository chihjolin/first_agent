from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest

from src.worker.agent_runtime.domain.models import ToolDefinition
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


@pytest.fixture
def llm_response_factory() -> Callable[..., SimpleNamespace]:
    """建立模擬 LiteLLM ModelResponse 的 Factory。

    Returns:
        可依照 content 與 tool_calls 建立 ModelResponse 測試物件的函式。
    """

    def _build_response(
        content: str | None = "測試回應",
        tool_calls: list[Any] | None = None,
    ) -> SimpleNamespace:
        # 模擬 LiteLLM 的 Response 結構
        message = SimpleNamespace(
            content=content,
            tool_calls=tool_calls if tool_calls is not None else [],
        )

        choice = SimpleNamespace(message=message)

        return SimpleNamespace(
            choices=[choice],
            model="ollama/llama3.2",
        )

    return _build_response
