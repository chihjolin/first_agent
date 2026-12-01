import pytest
from sqlalchemy import select

from src.shared.db.crud.sync.document import DocumentChunkSyncRepository
from src.shared.db.dtos.document import DocumentChunkSearchResult
from src.shared.db.models import DocumentChunk
from src.shared.db.session import get_sync_db

pytestmark = pytest.mark.integration


# ============================================================
# Test Helpers
# ============================================================
def _make_vector(index: int, value: float = 1.0) -> list[float]:
    """建立指定維度的 768 維向量。

    Args:
        index: 要設定非零值的維度索引。
        value: 指定維度的數值。

    Returns:
        list[float]: 768 維向量。
    """
    vector = [0.0] * 768
    vector[index] = value
    return vector


def _make_chunk(
    document_id: str,
    chunk_index: int,
    content: str,
    embedding: list[float] | None = None,
    metadata: dict | None = None,
) -> DocumentChunk:
    """建立測試用 DocumentChunk ORM Object。

    Args:
        document_id: 所屬文件的識別碼。
        chunk_index: Chunk 在文件中的順序。
        content: Chunk 文字內容。
        embedding: Chunk 的向量表示。
        metadata: Chunk 的額外 metadata。

    Returns:
        DocumentChunk: 測試用 ORM Object。
    """
    return DocumentChunk(
        document_id=document_id,
        chunk_index=chunk_index,
        content=content,
        embedding=embedding,
        metadata_=metadata,
    )


def _persist_chunks(chunks: list[DocumentChunk]) -> list[str]:
    """將測試資料寫入 PostgreSQL。

    使用獨立 Session Commit，讓後續測試可以透過另一個
    Session 驗證資料持久化與 Repository 查詢結果。

    Args:
        chunks: 待寫入的 DocumentChunk ORM Objects。

    Returns:
        list[str]: 寫入資料的 Chunk IDs。
    """
    with get_sync_db() as session:
        session.add_all(chunks)
        session.flush()

        chunk_ids = [chunk.id for chunk in chunks]

    return chunk_ids


# ============================================================
# Test create_many()
# ============================================================
def test_create_many_with_empty_list() -> None:
    """空列表不應觸發資料庫寫入，也不應拋出例外。"""
    with get_sync_db() as session:
        repository = DocumentChunkSyncRepository(session)

        repository.create_many([])


def test_create_many_persists_chunks(document_id_factory) -> None:
    """批次新增 Chunk 後，資料應正確持久化。

    驗證：
        1. 多筆 Chunk 可以批次寫入。
        2. ID 可以由 ORM default 自動產生。
        3. created_at 可以由 PostgreSQL server_default 產生。
        4. metadata_ 可以正確保存。
        5. nullable 欄位可以保存 None。
    """
    document_id = document_id_factory()

    chunks = [
        _make_chunk(
            document_id=document_id,
            chunk_index=0,
            content="Document chunk A",
            metadata={"page_number": 1},
        ),
        _make_chunk(
            document_id=document_id,
            chunk_index=1,
            content="Document chunk B",
            metadata={"page_number": 2},
        ),
        _make_chunk(
            document_id=document_id,
            chunk_index=2,
            content="Document chunk C",
            metadata=None,
        ),
    ]

    # Act：透過 Repository 批次寫入。
    with get_sync_db() as session:
        repository = DocumentChunkSyncRepository(session)
        repository.create_many(chunks)

    # Assert：使用另一個 Session 驗證 Commit 後的資料。
    with get_sync_db() as session:
        records = session.scalars(
            select(DocumentChunk)
            .where(DocumentChunk.document_id == document_id)
            .order_by(DocumentChunk.chunk_index)
        ).all()

        assert len(records) == 3

        assert [record.chunk_index for record in records] == [0, 1, 2]

        assert [record.content for record in records] == [
            "Document chunk A",
            "Document chunk B",
            "Document chunk C",
        ]

        assert all(record.id is not None for record in records)

        assert all(record.created_at is not None for record in records)

        assert records[0].metadata_ == {"page_number": 1}
        assert records[1].metadata_ == {"page_number": 2}
        assert records[2].metadata_ is None


# ============================================================
# Test similar_search()
# ============================================================
def test_similar_search_orders_by_cosine_distance(
    document_id_factory,
) -> None:
    """向量搜尋應依 Cosine Distance 由小到大排序。

    使用三種可預期的向量：
        Same:       Cosine Distance = 0
        Orthogonal: Cosine Distance = 1
        Opposite:   Cosine Distance = 2
    """
    document_id = document_id_factory()

    query = _make_vector(0)

    chunks = [
        _make_chunk(
            document_id=document_id,
            chunk_index=0,
            content="Opposite vector",
            embedding=_make_vector(0, -1.0),
        ),
        _make_chunk(
            document_id=document_id,
            chunk_index=1,
            content="Orthogonal vector",
            embedding=_make_vector(1),
        ),
        _make_chunk(
            document_id=document_id,
            chunk_index=2,
            content="Same vector",
            embedding=_make_vector(0),
            metadata={"page_number": 1},
        ),
    ]

    _persist_chunks(chunks)

    # Act：執行 Repository 向量搜尋。
    with get_sync_db() as session:
        repository = DocumentChunkSyncRepository(session)

        results = repository.similar_search(
            query_embedding=query,
            limit=3,
            document_id=document_id,
        )

    # Assert：結果數量。
    assert len(results) == 3

    # Assert：Cosine Distance 排序。
    assert results[0].cosine_distance == pytest.approx(0.0)
    assert results[1].cosine_distance == pytest.approx(1.0)
    assert results[2].cosine_distance == pytest.approx(2.0)

    # Assert：內容順序。
    assert [item.content for item in results] == [
        "Same vector",
        "Orthogonal vector",
        "Opposite vector",
    ]

    # Assert：回傳的是 Domain-independent Repository DTO。
    assert all(isinstance(item, DocumentChunkSearchResult) for item in results)

    # Assert：欄位映射正確。
    assert results[0].metadata == {"page_number": 1}
    assert results[0].document_id == document_id
    assert results[0].chunk_index == 2


def test_similar_search_respects_limit(
    document_id_factory,
) -> None:
    """向量搜尋應遵守 limit 限制。"""
    document_id = document_id_factory()

    query = _make_vector(0)

    chunks = [
        _make_chunk(
            document_id=document_id,
            chunk_index=index,
            content=f"Chunk {index}",
            embedding=_make_vector(index),
        )
        for index in range(3)
    ]

    _persist_chunks(chunks)

    with get_sync_db() as session:
        repository = DocumentChunkSyncRepository(session)

        results = repository.similar_search(
            query_embedding=query,
            limit=2,
        )

    assert len(results) == 2


def test_similar_search_filters_by_document_id(
    document_id_factory,
) -> None:
    """指定 document_id 時，只能回傳該文件的 Chunk。"""
    target_document_id = document_id_factory()
    other_document_id = document_id_factory()

    query = _make_vector(0)

    chunks = [
        _make_chunk(
            document_id=target_document_id,
            chunk_index=0,
            content="Target document chunk",
            embedding=_make_vector(0),
        ),
        _make_chunk(
            document_id=other_document_id,
            chunk_index=0,
            content="Other document chunk",
            embedding=_make_vector(0),
        ),
    ]

    _persist_chunks(chunks)

    with get_sync_db() as session:
        repository = DocumentChunkSyncRepository(session)

        results = repository.similar_search(
            query_embedding=query,
            limit=10,
            document_id=target_document_id,
        )

    assert len(results) == 1

    assert results[0].document_id == target_document_id
    assert results[0].content == "Target document chunk"


def test_similar_search_excludes_null_embeddings(
    document_id_factory,
) -> None:
    """向量搜尋不應回傳 embedding 為 NULL 的 Chunk。"""
    document_id = document_id_factory()

    chunks = [
        _make_chunk(
            document_id=document_id,
            chunk_index=0,
            content="Valid embedding",
            embedding=_make_vector(0),
        ),
        _make_chunk(
            document_id=document_id,
            chunk_index=1,
            content="Null embedding",
            embedding=None,
        ),
    ]

    _persist_chunks(chunks)

    with get_sync_db() as session:
        repository = DocumentChunkSyncRepository(session)

        results = repository.similar_search(
            query_embedding=_make_vector(0),
            limit=10,
            document_id=document_id,
        )

    assert len(results) == 1
    assert results[0].content == "Valid embedding"
