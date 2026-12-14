from unittest.mock import MagicMock

import pytest

from src.worker.agent_runtime.domain.models import RetrievedDocument, ToolCall
from src.worker.agent_runtime.retrieval.base import BaseRetriever
from src.worker.agent_runtime.tools.retriever_tool import RetrieverTool


@pytest.fixture
def mock_retriever() -> MagicMock:
    """建立模擬 Retriever。"""
    return MagicMock(spec=BaseRetriever)


@pytest.fixture
def retriever_tool(mock_retriever: MagicMock) -> RetrieverTool:
    """建立 RetrieverTool 測試實例。"""
    return RetrieverTool(retriever=mock_retriever)


@pytest.fixture
def tool_call() -> ToolCall:
    """建立預設 ToolCall。"""
    return ToolCall(
        id="call_123",
        name="search_knowledge_base",
        arguments={
            "query": "What is AI Agent?",
            "limit": 5,
        },
    )


@pytest.fixture
def retrieved_documents() -> list[RetrievedDocument]:
    """建立模擬文件檢索結果。"""
    return [
        RetrievedDocument(
            id="chunk_001",
            document_id="doc_001",
            chunk_index=0,
            content="AI Agent is an autonomous system.",
            metadata={},
            similarity_score=0.95,
        ),
        RetrievedDocument(
            id="chunk_002",
            document_id="doc_001",
            chunk_index=1,
            content="AI Agent can use tools to perform tasks.",
            metadata={},
            similarity_score=0.88,
        ),
    ]
