import time
from concurrent.futures import Future, ThreadPoolExecutor
from threading import Event

import pytest
from sqlalchemy import text
from sqlalchemy.exc import OperationalError

from src.shared.db.crud.sync.chat import ChatSessionSyncRepository
from src.shared.db.session import get_sync_db
from src.worker.agent_runtime.domain.models import LLMMessage, ToolCall
from src.worker.agent_runtime.memory.database import DatabaseMemory


def _wait_until_blocked_by(
    blocked_pid: int,
    blocker_pid: int,
    blocked_future: Future[None],
    timeout: float = 5.0,
    poll_interval: float = 0.05,
) -> None:
    """輪詢 PostgreSQL pg_stat_activity，直到確認目標 Session 正被指定 PID 阻塞。

    Args:
        blocked_pid: 預期會被阻塞的 PostgreSQL Backend PID（Thread B）。
        blocker_pid: 持有鎖的 PostgreSQL Backend PID（Thread A）。
        blocked_future: Thread B 的 Future，用於偵測提早結束或例外。
        timeout: 最長等待秒數。
        poll_interval: 每次輪詢間隔秒數。

    Raises:
        pytest.fail.Exception: Thread B 未等待鎖就結束，或逾時仍未觀察到阻塞。
        Exception: Thread B 執行期間拋出的原始例外。
    """
    deadline = time.monotonic() + timeout
    last_row = None

    while time.monotonic() < deadline:
        # 當 Thread B 真的乖乖被鎖住時，done() 是 False
        # 若 Thread B 提早結束，立刻檢查原因，避免白等到 timeout
        if blocked_future.done():
            # 若 Future 有例外，會重新拋出原始例外。
            blocked_future.result()

            pytest.fail(
                f"Session {blocked_pid} completed without waiting for "
                f"row lock held by Session {blocker_pid}"
            )

        with get_sync_db() as observer_db:
            row = (
                observer_db.execute(
                    text("""
                            SELECT 
                                wait_event_type,
                                wait_event,
                                pg_blocking_pids(pid) AS blocking_pids
                            FROM pg_stat_activity
                            WHERE pid = :blocked_pid
                            """),
                    {"blocked_pid": blocked_pid},
                )
                .mappings()
                .one_or_none()
            )

        last_row = row

        if (
            row is not None
            and row["wait_event_type"] == "Lock"
            and blocker_pid in (row["blocking_pids"] or [])
        ):
            return

        time.sleep(poll_interval)

    last_state = dict(last_row) if last_row is not None else None
    pytest.fail(
        f"Timed out waiting for Session {blocked_pid} to be blocked by "
        f"Session {blocker_pid}. Last observed state: {last_state}"
    )


def test_get_for_update_acquires_row_lock(
    chat_session_id: str,
) -> None:
    """驗證 Repository 的 get_for_update 會取得 PostgreSQL Row Lock。

    Session A 持有 Row Lock 時，Session B 嘗試鎖定同一筆資料，
    預期因 lock_timeout 而失敗。

    Args:
        chat_session_id: 已 Commit 的測試用 ChatSession 主鍵。
    """
    with get_sync_db() as db_a:
        repo_a = ChatSessionSyncRepository(db_a)

        locked_session = repo_a.get_for_update(chat_session_id)

        assert locked_session is not None
        # Session A 尚未 Commit，持續持有 Row Lock。
        # Session B 的例外必須離開 get_sync_db context，
        # 讓 context manager 有機會執行 Rollback。
        with pytest.raises(OperationalError) as exc_info:
            with get_sync_db() as db_b:
                db_b.execute(text("SET LOCAL lock_timeout = '100ms'"))

                repo_b = ChatSessionSyncRepository(db_b)
                repo_b.get_for_update(chat_session_id)

        # PostgreSQL SQLSTATE 55P03:
        # lock_not_available（包含 lock_timeout）。
        original_error = exc_info.value.orig
        sqlstate = getattr(original_error, "sqlstate", None) or getattr(
            original_error, "pgcode", None
        )

        assert sqlstate == "55P03", (
            f"Expected PostgreSQL lock timeout (55P03), "
            f"but received SQLSTATE: {sqlstate}"
        )


def test_database_memory_persistence_across_sessions(chat_session_id: str) -> None:
    """
    Session A 寫入並 Commit。
    Session B 重新讀取，驗證 PostgreSQL Persistence。
    """
    messages = [
        LLMMessage(
            role="user",
            content="台北天氣如何？",
        ),
        LLMMessage(
            role="assistant",
            content=None,
            tool_calls=[
                ToolCall(
                    id="call_123",
                    name="get_weather",
                    arguments={"city": "Taipei"},
                )
            ],
        ),
        LLMMessage(
            role="tool",
            content="台北目前晴天。",
            tool_call_id="call_123",
            name="get_weather",
        ),
        LLMMessage(
            role="assistant",
            content="台北目前是晴天。",
        ),
    ]

    # Session A：寫入 + Commit
    with get_sync_db() as db:
        memory = DatabaseMemory(db)
        for message in messages:
            memory.append(chat_session_id, message)

    # Session B：重新讀取
    with get_sync_db() as db:
        memory = DatabaseMemory(db)
        loaded_messages = memory.load(chat_session_id)
        assert loaded_messages == messages


def test_database_memory_rollback(chat_session_id: str) -> None:
    """
    驗證 Memory.append() 已 flush，
    但 Transaction 發生 Exception 時，
    PostgreSQL 不會保留該次修改。
    """
    message = LLMMessage(
        role="user",
        content="這筆訊息應該被 Rollback",
    )

    # Session A：Write + Flush + Exception
    with pytest.raises(
        RuntimeError,
        match="Simulated failure",
    ):
        with get_sync_db() as db:
            memory = DatabaseMemory(db)

            memory.append(
                chat_session_id,
                message,
            )
            # append() 內部已將變更 flush 至 DB，但尚未 Commit

            raise RuntimeError("Simulated failure")

    # Session B：Verify Rollback
    with get_sync_db() as db:
        memory = DatabaseMemory(db)
        loaded_messages = memory.load(chat_session_id)
        assert loaded_messages == []


def test_database_memory_load_missing_session() -> None:
    missing_session_id = "00000000-0000-0000-0000-000000000000"

    with get_sync_db() as db:
        memory = DatabaseMemory(db)

        with pytest.raises(
            ValueError,
            match="Chat session not found",
        ):
            memory.load(missing_session_id)


def test_database_memory_concurrent_append(
    chat_session_id: str,
) -> None:
    """確定性驗證並行追加訊息時的 Lock Contention 與資料完整性。

    透過 PostgreSQL pg_stat_activity 確認 Thread B
    確實受到 Thread A 的 Row Lock 阻塞，再允許 A Commit。

    驗證：
        1. Thread B 確實等待 Thread A 釋放 Row Lock（確定性 Lock Contention）。
        2. Thread A Commit 後，Thread B 能讀取最新狀態並正確追加，不會發生 Lost Update。
        3. 最終訊息順序嚴格為 [Message A, Message B]。

    Args:
        chat_session_id: Fixture 建立並提交的 ChatSession 主鍵。

    Returns:
        None。

    Raises:
        AssertionError: 訊息遺失、內容不符或同步訊號逾時。
        TimeoutError: Thread 等待提交訊號或 Future 結果逾時。
        Exception: Worker Thread 執行期間發生的其他例外。
    """
    # Event 是 Python Threading 提供的同步工具，它主要用來讓不同 Thread 彼此通知：
    # 某件事情已經發生了。可以把 Event 理解成一個只有兩種狀態的訊號：(False：尚未觸發，True：已觸發)
    # 建立 Event，初始狀態是：False
    first_flushed = Event()
    allow_first_commit = Event()
    second_pid_ready = Event()
    pids: dict[str, int] = {}
    ready_flags = {"a": False, "b": False}

    message_a = LLMMessage(
        role="user",
        content="Message A",
    )

    message_b = LLMMessage(
        role="user",
        content="Message B",
    )

    def append_first() -> None:
        """取得 PID、追加第一筆訊息並保持 Transaction 開啟以持有 Row Lock。

        Returns:
            None。

        Raises:
            TimeoutError: 等待 Commit 訊號逾時。
        """
        try:
            with get_sync_db() as db:
                pids["a"] = db.execute(text("SELECT pg_backend_pid()")).scalar_one()

                memory = DatabaseMemory(db)
                memory.append(chat_session_id, message_a)

                # 已 flush 且持有 Row Lock，通知 Main Thread 啟動 Thread B
                ready_flags["a"] = True
                first_flushed.set()

                # event.wait(): 如果 Event 尚未觸發，就等待。這段程式會持續等待，直到其他 Thread 執行：event.set()。回傳值是True，代表 Event 已觸發。通常會加入 Timeout，避免無限等待。
                # Main Thread allow_first_commit尚未觸發，所以 Thread A 會停在這裡。(Thread A 雖然暫停執行 Python 程式，但它的 SQLAlchemy Transaction 仍然開啟。PostgreSQL Row Lock 仍然存在。)
                if not allow_first_commit.wait(timeout=10):
                    raise TimeoutError("Timed out waiting to commit A")

            # 離開 with 後 Commit，釋放 Row Lock

        except Exception:
            # 發生異常時立刻喚醒 Main Thread，避免白等 timeout
            first_flushed.set()
            raise

    def append_second() -> None:
        """使用獨立 Transaction，取得 PID 後嘗試追加第二筆訊息，預期會在 Row Lock 處阻塞等待 A。

        Returns:
            None。

        Raises:
            Exception: 資料庫查詢或寫入失敗。
        """
        try:
            with get_sync_db() as db:
                pids["b"] = db.execute(text("SELECT pg_backend_pid()")).scalar_one()
                ready_flags["b"] = True
                second_pid_ready.set()

                memory = DatabaseMemory(db)

                # 如果 Thread A 仍然持有該 Row Lock，Thread B 就必須等待。等 Thread A Commit 後，Thread B 才能取得鎖，讀取最新的 History，追加 Message B。最後 Thread B Commit。
                memory.append(chat_session_id, message_b)

        except Exception:
            second_pid_ready.set()
            raise

    # 建立一個 Thread Pool，最多使用兩個 Worker Thread 執行工作。
    with ThreadPoolExecutor(max_workers=2) as executor:

        # 啟動 Thread A
        # submit() 會把 Function 與參數提交給 Thread Pool
        # 相當於要求：請找一個可用的 Worker Thread 執行該 Function
        # Future:它代表一個可能尚未完成的工作。(Pending, Running, Finished)
        future_a = executor.submit(append_first)
        future_b: Future[None] | None = None

        try:
            # 1. Main Thread 等待 A 完成 Flush並持有 Row Lock。
            # 它確保：在啟動 Thread B 之前，Thread A 已經完成 append / flush。因此我們知道 Thread A 已經取得 Row Lock，而且尚未 Commit。
            assert first_flushed.wait(
                timeout=10
            ), "First transaction did not flush in time"

            if not ready_flags["a"]:
                future_a.result(timeout=5)

            # 2. 啟動 Thread B，並等待它取得自己的 PostgreSQL Backend PID
            future_b = executor.submit(append_second)

            assert second_pid_ready.wait(
                timeout=10
            ), "Second transaction did not acquire DB connection in time"

            if not ready_flags["b"]:
                future_b.result(timeout=5)

            # 3. 向 PostgreSQL 確認 B 真的正在等 A 的鎖，才放行 A Commit
            _wait_until_blocked_by(
                blocked_pid=pids["b"],
                blocker_pid=pids["a"],
                blocked_future=future_b,
                timeout=5.0,
            )

        finally:
            # 允許 A Commit
            # 當 Main Thread 執行 allow_first_commit.set()，Thread A 的：allow_first_commit.wait()就會結束等待。接著離開with get_sync_db() as db:觸發db.commit()，PostgreSQL 提交 Transaction，釋放 Row Lock。

            # 無論測試成功或失敗，都必須釋放 A: 即使 Main Thread assertion 失敗，也要讓 A 有機會結束，避免測試本身造成永久等待。
            allow_first_commit.set()

        # 4. 等待兩個 Thread 完成
        # Future.result(): 如果工作還沒完成，Main Thread 會等待；如果工作成功，回傳 Function 的結果。如果 Worker Thread 裡發生 Exception，`result()` 會在呼叫端重新拋出該 Exception，確保 Worker 的 Exception 能讓 pytest 判定測試失敗。

        # 如果任何一個 Thread 發生 Exception，測試會失敗。如果超過指定等待時間，`Future.result()` 會拋出 concurrent.futures.TimeoutError。但它不會自動終止仍在執行的 Thread，因此每個 Thread 內部的等待也應有合理的 Timeout。
        future_a.result(timeout=15)

        if future_b is not None:
            future_b.result(timeout=15)

    # 5. 重新建立Session，驗證最終資料及嚴格順序（A 先 Commit，B 等鎖後再追加，順序必然為 A -> B）。
    with get_sync_db() as db:
        memory = DatabaseMemory(db)

        loaded_messages = memory.load(chat_session_id)

        assert [message.content for message in loaded_messages] == [
            "Message A",
            "Message B",
        ]
