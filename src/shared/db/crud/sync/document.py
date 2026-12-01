from typing import List, Optional, Sequence

from sqlalchemy import insert, inspect, select
from sqlalchemy.orm import Session

from src.shared.db.crud.sync.base import BaseSyncRepository
from src.shared.db.dtos.document import DocumentChunkSearchResult
from src.shared.db.models import DocumentChunk


class DocumentChunkSyncRepository(BaseSyncRepository[DocumentChunk]):
    """DocumentChunk 同步資料庫存取層。"""

    # 未顯式賦值時，應交由 ORM default 或 PostgreSQL server_default 自動產生的欄位
    _DEFAULT_OMIT_KEYS: frozenset[str] = frozenset({"id", "created_at"})

    def __init__(self, session: Session):
        super().__init__(session, DocumentChunk)

    def create_many(self, chunks: List[DocumentChunk]) -> None:
        """批次新增文件切塊（高效能 Bulk Insert）。

        略過 ORM 狀態追蹤，改用 SQLAlchemy 2.0 Core INSERT 寫入，
        以因應 Ingestion 流程動輒數千筆切塊的寫入需求。

        Args:
            chunks: 待寫入的 DocumentChunk ORM 物件列表。
        """
        if not chunks:
            return

        # 僅擷取實際對應到資料表欄位的屬性，排除 relationship、hybrid_property 等
        mapper = inspect(DocumentChunk)

        # 將 ORM 物件轉為純字典陣列：
        # 1. 僅略過為 None 的預設值欄位（id、created_at），避免以 NULL 覆寫 default / server_default
        # 2. 保留其他 nullable 欄位（如 metadata_），確保整批字典的 key 結構一致
        # note: 這個寫法假設同一批次 chunks 裡，id 與 created_at 的狀態是一致的（例如全部都沒填，或全部都有填；這在目前的 Ingestion Pipeline 裡成立）
        values = [
            {
                attr.key: value
                for attr in mapper.column_attrs
                if not (
                    (value := getattr(chunk, attr.key)) is None
                    and attr.key in self._DEFAULT_OMIT_KEYS
                )
            }
            for chunk in chunks
        ]

        # SQLAlchemy 2.0 官方推薦的高效能批次寫入路徑
        self.session.execute(insert(DocumentChunk), values)
        self.session.flush()

    def similar_search(
        self,
        query_embedding: List[float],
        limit: int = 5,
        document_id: Optional[str] = None,
    ) -> Sequence[DocumentChunkSearchResult]:
        """
        根據 Query Embedding 搜尋最相似的 Document Chunks。

        使用 pgvector Cosine Distance 運算子(<=>)進行排序，
        並將查詢結果映射成 Repository DTO。

        Args:
            query_embedding: 查詢文字的向量表示。
            limit: 最多回傳的搜尋結果數量。
            document_id: 可選的文件識別碼，用於限定搜尋範圍。

        Returns:
            依 Cosine Distance 由小到大排序的搜尋結果。

        Raises:
            SQLAlchemyError: 資料庫查詢失敗時拋出。
        """
        distance = DocumentChunk.embedding.cosine_distance(query_embedding).label(
            "cosine_distance"
        )

        stmt = select(
            DocumentChunk.id,
            DocumentChunk.document_id,
            DocumentChunk.chunk_index,
            DocumentChunk.content,
            DocumentChunk.metadata_,
            distance,
        ).where(DocumentChunk.embedding.is_not(None))

        if document_id:
            stmt = stmt.where(DocumentChunk.document_id == document_id)

        stmt = stmt.order_by(distance).limit(limit)

        # 概念上 SQL 會類似：
        # SELECT
        #     id,
        #     document_id,
        #     chunk_index,
        #     content,
        #     metadata,
        #     embedding <=> :query_embedding AS cosine_distance
        # FROM document_chunks
        # ORDER BY cosine_distance
        # LIMIT 5;

        rows = self.session.execute(stmt).all()

        return [
            DocumentChunkSearchResult(
                id=row.id,
                document_id=row.document_id,
                chunk_index=row.chunk_index,
                content=row.content,
                metadata=row.metadata_,
                cosine_distance=float(row.cosine_distance),
            )
            for row in rows
        ]
