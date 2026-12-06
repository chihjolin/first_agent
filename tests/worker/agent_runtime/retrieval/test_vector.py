from unittest.mock import MagicMock

import pytest

from src.shared.db.crud.sync.document import DocumentChunkSyncRepository
from src.shared.db.dtos.document import DocumentChunkSearchResult
from src.shared.embeddings.base import BaseEmbedder
from src.worker.agent_runtime.domain.models import RetrievedDocument
from src.worker.agent_runtime.retrieval.vector import VectorRetriever


@pytest.fixture
def mock_embedder():
    return MagicMock(spec=BaseEmbedder)


@pytest.fixture
def mock_repository():
    return MagicMock(spec=DocumentChunkSyncRepository)


@pytest.fixture
def vector_retriever(mock_embedder, mock_repository):
    return VectorRetriever(
        embedder=mock_embedder,
        repository=mock_repository,
    )


def test_retrieve_returns_mapped_documents(
    vector_retriever,
    mock_embedder,
    mock_repository,
):
    """驗證向量檢索流程及 Repository DTO 映射。"""
    query = "What is machine learning?"
    query_embedding = [0.1, 0.2, 0.3]

    search_results = [
        DocumentChunkSearchResult(
            id="chunk-001",
            document_id="doc-001",
            chunk_index=0,
            content="Machine learning is a subset of AI.",
            metadata={"source": "test.pdf"},
            cosine_distance=0.15,
        ),
        DocumentChunkSearchResult(
            id="chunk-002",
            document_id="doc-001",
            chunk_index=1,
            content="Deep learning uses neural networks.",
            metadata=None,
            cosine_distance=0.25,
        ),
    ]

    mock_embedder.embed_query.return_value = query_embedding
    mock_repository.similar_search.return_value = search_results

    results = vector_retriever.retrieve(
        query=query,
        limit=5,
        document_id="doc-001",
    )

    # 驗證 Embedder 呼叫
    mock_embedder.embed_query.assert_called_once_with(query)

    # 驗證 Repository 呼叫
    mock_repository.similar_search.assert_called_once_with(
        query_embedding=query_embedding,
        limit=5,
        document_id="doc-001",
    )

    # 驗證回傳型別
    assert len(results) == 2
    assert all(isinstance(item, RetrievedDocument) for item in results)

    # 驗證第一筆映射
    assert results[0].id == "chunk-001"
    assert results[0].document_id == "doc-001"
    assert results[0].chunk_index == 0
    assert results[0].content == "Machine learning is a subset of AI."
    assert results[0].metadata == {"source": "test.pdf"}
    assert results[0].similarity_score == pytest.approx(0.85)

    # 驗證第二筆映射
    assert results[1].id == "chunk-002"
    assert results[1].metadata is None
    assert results[1].similarity_score == pytest.approx(0.75)


def test_retrieve_returns_empty_list(
    vector_retriever,
    mock_embedder,
    mock_repository,
):
    """驗證 Repository 沒有搜尋結果時，回傳空列表。"""
    mock_embedder.embed_query.return_value = [0.1, 0.2]
    mock_repository.similar_search.return_value = []

    results = vector_retriever.retrieve(query="test_query")

    assert results == []
    mock_embedder.embed_query.assert_called_once_with("test_query")
    mock_repository.similar_search.assert_called_once()


def test_retrieve_without_document_id(
    vector_retriever,
    mock_embedder,
    mock_repository,
):
    """驗證未指定 document_id 時，能搜尋所有文件。"""

    mock_embedder.embed_query.return_value = [0.1, 0.2]
    mock_repository.similar_search.return_value = []

    vector_retriever.retrieve(
        query="test query",
        limit=3,
    )

    mock_repository.similar_search.assert_called_once_with(
        query_embedding=[0.1, 0.2],
        limit=3,
        document_id=None,
    )


@pytest.mark.parametrize("query", ["", " ", "   ", "\n"])
def test_retrieve_rejects_empty_query(
    vector_retriever,
    mock_embedder,
    mock_repository,
    query,
):
    """驗證空查詢會被拒絕。"""

    with pytest.raises(ValueError):
        vector_retriever.retrieve(query=query)

    mock_embedder.embed_query.assert_not_called()
    mock_repository.similar_search.assert_not_called()


@pytest.mark.parametrize("limit", [0, -1, -5])
def test_retrieve_rejects_invalid_limit(
    vector_retriever,
    mock_embedder,
    mock_repository,
    limit,
):
    """驗證 limit 必須大於零。"""

    with pytest.raises(ValueError):
        vector_retriever.retrieve(
            query="test query",
            limit=limit,
        )

    mock_embedder.embed_query.assert_not_called()
    mock_repository.similar_search.assert_not_called()


def test_retrieve_propagates_embedding_exception(
    vector_retriever,
    mock_embedder,
    mock_repository,
):
    """驗證 Embedder 發生錯誤時，原始例外會向上傳遞。"""

    mock_embedder.embed_query.side_effect = RuntimeError(
        "Embedding service unavailable"
    )

    with pytest.raises(
        RuntimeError,
        match="Embedding service unavailable",
    ):
        vector_retriever.retrieve(query="test query")

    mock_repository.similar_search.assert_not_called()


def test_retrieve_propagates_repository_exception(
    vector_retriever,
    mock_embedder,
    mock_repository,
):
    """驗證 Repository 發生錯誤時，原始例外會向上傳遞。"""

    mock_embedder.embed_query.return_value = [0.1, 0.2]

    mock_repository.similar_search.side_effect = RuntimeError("Database unavailable")

    with pytest.raises(
        RuntimeError,
        match="Database unavailable",
    ):
        vector_retriever.retrieve(query="test query")
