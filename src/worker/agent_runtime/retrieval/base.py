from abc import ABC, abstractmethod

from src.worker.agent_runtime.domain.models import RetrievedDocument


class BaseRetriever(ABC):
    """文件檢索的抽象介面。

    定義 Agent Runtime 與不同 Retrieval Provider 之間的契約，
    讓上層只依賴統一的 RetrievedDocument，
    不需要了解底層的資料庫或向量搜尋實作。
    """

    @abstractmethod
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
            依相關程度排序的文件檢索結果。

        Raises:
            ValueError: 查詢內容為空或 limit 小於等於零。
        """
        raise NotImplementedError
