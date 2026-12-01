from collections.abc import Callable, Iterator
from uuid import uuid4

import pytest
from sqlalchemy import delete

from src.shared.db.models import DocumentChunk
from src.shared.db.session import get_sync_db


@pytest.fixture
def document_id_factory() -> Iterator[Callable[[], str]]:
    """建立測試專用的 Document ID，並在測試結束後清理資料。

    每次呼叫 factory 都會產生唯一的 Document ID。
    Fixture teardown 時，會刪除所有使用這些 ID 建立的 DocumentChunk。

    Yields:
        Callable[[], str]: 用來產生測試專用 Document ID 的 Factory。
    """
    # 同一個測試可以產生多個 Document ID。建立一個集合（Closure 外部變數)，用來登記這個測試函式期間所有發出去的 document_id。用 set 可確保不重複且新增效率高。
    document_ids: set[str] = set()

    def create_document_id() -> str:
        """產生並記錄唯一的測試 Document ID。

        Returns:
            str: 測試專用的 Document ID。
        """
        document_id = f"pytest-{uuid4()}"
        document_ids.add(document_id)
        return document_id

    # 暫停 fixture，把「函式本體」（注意沒加括號）交給測試函式。測試執行完畢（無論成功或失敗）後，pytest 會從下一行繼續執行。
    yield create_document_id

    # Teardown：只清除本次測試建立的資料。
    if document_ids:
        with get_sync_db() as session:
            session.execute(
                delete(DocumentChunk).where(DocumentChunk.document_id.in_(document_ids))
            )
