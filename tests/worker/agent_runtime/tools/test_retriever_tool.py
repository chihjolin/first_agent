from typing import Any
from unittest.mock import MagicMock

import pytest

from src.worker.agent_runtime.domain.models import RetrievedDocument, ToolCall
from src.worker.agent_runtime.tools.retriever_tool import RetrieverTool


def test_definition(retriever_tool: RetrieverTool) -> None:
    definition = retriever_tool.definition

    assert definition.name == "search_knowledge_base"

    parameters = definition.parameters

    assert parameters["type"] == "object"
    assert parameters["required"] == ["query"]
    assert parameters["additionalProperties"] is False

    properties = parameters["properties"]

    assert properties["query"]["type"] == "string"

    assert properties["limit"]["type"] == "integer"
    assert properties["limit"]["default"] == 5
    assert properties["limit"]["minimum"] == 1

    assert properties["document_id"]["type"] == "string"


@pytest.mark.parametrize(
    "arguments, expected",
    [
        (
            {"query": "AI Agent"},
            ("AI Agent", 5, None),
        ),
        (
            {"query": " AI Agent ", "limit": 3},
            ("AI Agent", 3, None),
        ),
        (
            {
                "query": "AI Agent",
                "limit": 5,
                "document_id": " doc_001 ",
            },
            ("AI Agent", 5, "doc_001"),
        ),
    ],
)
def test_validate_arguments_success(
    arguments: dict,
    expected: tuple,
) -> None:
    result = RetrieverTool._validate_arguments(arguments)

    assert result == expected


@pytest.mark.parametrize(
    "arguments",
    [
        None,
        [],
        {"query": ""},
        {"query": "   "},
        {"query": 123},
        {"query": "AI Agent", "limit": 0},
        {"query": "AI Agent", "limit": -1},
        {"query": "AI Agent", "limit": 1.5},
        {"query": "AI Agent", "limit": True},
        {"query": "AI Agent", "document_id": ""},
        {"query": "AI Agent", "document_id": "   "},
        {"query": "AI Agent", "document_id": 123},
        {"query": "AI Agent", "unknown": "value"},
    ],
)
def test_validate_arguments_invalid(arguments: Any) -> None:
    with pytest.raises(ValueError):
        RetrieverTool._validate_arguments(arguments)


def test_execute_success(
    retriever_tool: RetrieverTool,
    mock_retriever: MagicMock,
    tool_call: ToolCall,
    retrieved_documents: list[RetrievedDocument],
) -> None:

    mock_retriever.retrieve.return_value = retrieved_documents

    result = retriever_tool.execute(tool_call)

    mock_retriever.retrieve.assert_called_once_with(
        query="What is AI Agent?",
        limit=5,
        document_id=None,
    )

    assert result.tool_call_id == "call_123"
    assert result.name == "search_knowledge_base"
    assert result.is_error is False

    assert "Found 2 relevant document chunks" in result.content
    assert "doc_001" in result.content
    assert "AI Agent is an autonomous system." in result.content
    assert "Similarity Score: 0.9500" in result.content
    assert result.content.index("[Document 1]") < result.content.index("[Document 2]")


def test_execute_empty_results(
    retriever_tool: RetrieverTool,
    mock_retriever: MagicMock,
    tool_call: ToolCall,
) -> None:
    mock_retriever.retrieve.return_value = []

    result = retriever_tool.execute(tool_call)

    assert result.is_error is False
    assert "No relevant documents found" in result.content

    mock_retriever.retrieve.assert_called_once()


def test_execute_retriever_exception(
    retriever_tool: RetrieverTool,
    mock_retriever: MagicMock,
    tool_call: ToolCall,
) -> None:
    mock_retriever.retrieve.side_effect = RuntimeError(
        "Database connection failed"
    )  # 這個具體的錯誤訊息到底會記錄在哪裡?

    result = retriever_tool.execute(tool_call)

    assert result.is_error is True
    assert result.tool_call_id == "call_123"
    assert result.name == "search_knowledge_base"

    assert result.content == ("Knowledge base search failed. Please try again later.")


def test_execute_invalid_arguments(
    retriever_tool: RetrieverTool,
    mock_retriever: MagicMock,
) -> None:
    invalid_tool_call = ToolCall(
        id="call_invalid",
        name="search_knowledge_base",
        arguments={"query": ""},
    )

    result = retriever_tool.execute(invalid_tool_call)

    assert result.is_error is True
    assert result.tool_call_id == "call_invalid"
    assert "query must be a non-empty string" in result.content

    mock_retriever.retrieve.assert_not_called()


def test_execute_unsupported_tool_name(
    retriever_tool: RetrieverTool,
    mock_retriever: MagicMock,
) -> None:
    invalid_tool_call = ToolCall(
        id="call_invalid",
        name="unknown_tool",
        arguments={"query": "AI Agent"},
    )

    result = retriever_tool.execute(invalid_tool_call)

    assert result.is_error is True
    assert result.tool_call_id == "call_invalid"
    assert result.name == "unknown_tool"
    assert "Unsupported tool name" in result.content

    mock_retriever.retrieve.assert_not_called()
