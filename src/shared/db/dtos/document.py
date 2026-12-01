from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class DocumentChunkSearchResult:
    """資料庫向量搜尋的結果 DTO。

    封裝 DocumentChunk 的必要欄位與向量搜尋距離，
    避免將 SQLAlchemy ORM Model 或 Row 暴露給上層。

    Attributes:
        id: Chunk 的唯一識別碼。
        document_id: 所屬文件的識別碼。
        chunk_index: Chunk 在原始文件中的順序。
        content: Chunk 的文字內容。
        metadata: Chunk 的額外 metadata。
        cosine_distance: Query 與 Chunk 之間的 Cosine Distance。
    """

    id: str
    document_id: str
    chunk_index: int
    content: str
    metadata: dict[str, Any] | None
    cosine_distance: float
