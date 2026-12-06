import logging

from src.shared.db.crud.sync.document import DocumentChunkSyncRepository
from src.shared.embeddings.base import BaseEmbedder
from src.worker.agent_runtime.domain.models import RetrievedDocument
from src.worker.agent_runtime.retrieval.base import BaseRetriever

logger = logging.getLogger(__name__)


class VectorRetriever(BaseRetriever):
    """使用向量相似度搜尋文件的 Retriever。

    負責協調 Embedder 與 Repository，
    並將 Repository DTO 轉換為 Agent Runtime Domain Model。
    """

    def __init__(
        self,
        embedder: BaseEmbedder,
        repository: DocumentChunkSyncRepository,
    ):
        """初始化 VectorRetriever。

        Args:
            embedder: 負責將查詢文字轉換為向量的 Embedder。
            repository: 負責執行文件向量搜尋的 Repository。
        """
        self._embedder = embedder
        self._repository = repository

    def retrieve(
        self,
        query: str,
        limit: int = 5,
        document_id: str | None = None,
    ) -> list[RetrievedDocument]:
        """根據查詢內容檢索相關文件。

        Args:
            query: 使用者的自然語言查詢。
            limit: 最多回傳的文件切塊數量。
            document_id: 可選的文件識別碼，用於限定檢索範圍。

        Returns:
            依照相似度排序的文件檢索結果。

        Raises:
            ValueError: 查詢內容為空或 limit 小於等於零。
        """
        if not query.strip():
            raise ValueError("query 不可為空字串。")

        if limit <= 0:
            raise ValueError("limit 必須大於零。")

        logger.info(
            "開始執行向量檢索：limit=%s, document_id=%s",
            limit,
            document_id,
        )

        # Step 1. 將使用者查詢轉換成向量
        query_embedding = self._embedder.embed_query(query)

        # Step 2. 使用 Repository 執行向量相似度搜尋
        search_results = self._repository.similar_search(
            query_embedding=query_embedding,
            limit=limit,
            document_id=document_id,
        )

        # Step 3. 將 Repository DTO 轉換為 Domain Model
        documents = [
            RetrievedDocument(
                id=result.id,
                document_id=result.document_id,
                chunk_index=result.chunk_index,
                content=result.content,
                metadata=result.metadata,
                similarity_score=1.0 - result.cosine_distance,
            )
            for result in search_results
        ]

        logger.info(
            "向量檢索完成：returned_count=%s",
            len(documents),
        )

        return documents
