import logging
from typing import Any

from src.worker.agent_runtime.domain.models import (
    RetrievedDocument,
    ToolCall,
    ToolDefinition,
    ToolResult,
)
from src.worker.agent_runtime.retrieval.base import BaseRetriever
from src.worker.agent_runtime.tools.base import BaseTool

logger = logging.getLogger(__name__)


class RetrieverTool(BaseTool):
    """提供 Agent 使用的知識庫檢索工具。

    將 BaseRetriever 包裝為 Agent 可呼叫的 Tool，
    負責輸入參數驗證、文件檢索及結果格式化。

    不直接依賴特定 Retriever Provider、Embedder
    或 Repository，維持 Tool Layer 與底層檢索實作的解耦。
    """

    def __init__(self, retriever: BaseRetriever) -> None:
        """初始化 RetrieverTool。

        Args:
            retriever: 負責執行文件檢索的 Retriever。
        """
        self._retriever = retriever

    @property
    def definition(self) -> ToolDefinition:
        """取得知識庫檢索工具定義。

        Returns:
            包含工具名稱、描述及輸入參數 Schema 的 ToolDefinition。
        """
        return ToolDefinition(
            name="search_knowledge_base",
            description=(
                "Search the knowledge base for relevant documents. "
                "Use this tool when you need information from uploaded "
                "documents or the knowledge base."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The natural language search query.",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of relevant chunks to return.",
                        "default": 5,
                        "minimum": 1,
                    },
                    "document_id": {
                        "type": "string",
                        "description": "Optional document ID to restrict the search.",
                    },
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        )

    def execute(self, tool_call: ToolCall) -> ToolResult:
        """執行知識庫檢索。

        驗證 ToolCall arguments，呼叫 Retriever 取得相關文件，
        並將檢索結果轉換為 LLM 可讀取的文字。

        Args:
            tool_call: LLM 所產生的工具呼叫請求。

        Returns:
            對應此次 Tool Call 的執行結果。
            若輸入驗證或檢索過程發生錯誤，is_error 將設為 True。
        """
        tool_name = self.definition.name

        if tool_call.name != tool_name:
            return self._error_result(
                tool_call=tool_call,
                message=f"Unsupported tool name: {tool_call.name}",
            )

        try:
            query, limit, document_id = self._validate_arguments(tool_call.arguments)

        except ValueError as exc:
            logger.warning(
                "RetrieverTool 輸入驗證失敗：tool_call_id=%s, error=%s",
                tool_call.id,
                exc,
            )

            return self._error_result(
                tool_call=tool_call,
                message=str(exc),
            )

        logger.info(
            "開始執行知識庫檢索：tool_call_id=%s, limit=%s, document_id=%s",
            tool_call.id,
            limit,
            document_id,
        )

        try:
            documents = self._retriever.retrieve(
                query=query,
                limit=limit,
                document_id=document_id,
            )

        except Exception:
            logger.exception(
                "RetrieverTool 執行失敗：tool_call_id=%s",
                tool_call.id,
            )

            return self._error_result(
                tool_call=tool_call,
                message="Knowledge base search failed. Please try again later.",
            )

        content = self._format_documents(
            documents,
            query,
        )

        logger.info(
            "知識庫檢索完成：tool_call_id=%s, returned_count=%s",
            tool_call.id,
            len(documents),
        )

        return ToolResult(
            tool_call_id=tool_call.id,
            name=tool_name,
            content=content,
            is_error=False,
        )

    @staticmethod
    def _validate_arguments(
        arguments: dict[str, Any],
    ) -> tuple[str, int, str | None]:
        """驗證 RetrieverTool 的輸入參數。

        Args:
            arguments: LLM 傳入的工具參數。

        Returns:
            驗證後的 query、limit 及 document_id。

        Raises:
            ValueError: 必要參數缺失或參數型別不符合預期。
        """
        if not isinstance(arguments, dict):
            raise ValueError("Tool arguments must be an object.")

        query = arguments.get("query")

        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")

        limit = arguments.get("limit", 5)
        # bool 是 int 的子類別，因此必須另外排除。
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError("limit must be an integer.")

        if limit <= 0:
            raise ValueError("limit must be greater than zero.")

        document_id = arguments.get("document_id")

        if document_id is not None:
            if not isinstance(document_id, str) or not document_id.strip():
                raise ValueError("document_id must be a non-empty string.")

            document_id = document_id.strip()

        allowed_arguments = {"query", "limit", "document_id"}
        unexpected_arguments = set(arguments) - allowed_arguments

        if unexpected_arguments:
            raise ValueError(
                f"Unexpected arguments: {', '.join(sorted(unexpected_arguments))}"
            )

        return query.strip(), limit, document_id

    @staticmethod
    def _format_documents(
        documents: list[RetrievedDocument],
        query: str,
    ) -> str:
        """將多筆檢索結果組合為 LLM 可讀取的文字。

        Args:
            documents: Retriever 回傳的文件清單。
            query: 原始檢索查詢。

        Returns:
            組合後的文件內容；若沒有檢索結果，則回傳無結果說明。
        """
        if not documents:
            return f"No relevant documents found for query: {query}"

        sections = [f"Found {len(documents)} relevant document chunks:"]

        sections.extend(
            RetrieverTool._format_document(document, index)
            for index, document in enumerate(documents, start=1)
        )

        return "\n\n".join(sections)

    @staticmethod
    def _format_document(
        document: RetrievedDocument,
        index: int,
    ) -> str:
        """將單筆檢索結果格式化為 LLM 可讀取的文字。

        Args:
            document: 單筆文件檢索結果。
            index: 文件在本次檢索結果中的順序。

        Returns:
            格式化後的文件內容。
        """
        return "\n".join(
            [
                f"[Document {index}]",
                f"Document ID: {document.document_id}",
                f"Chunk Index: {document.chunk_index}",
                f"Similarity Score: {document.similarity_score:.4f}",
                f"Content:\n{document.content}",
            ]
        )

    @staticmethod
    def _error_result(
        tool_call: ToolCall,
        message: str,
    ) -> ToolResult:
        """建立工具執行失敗的結果。

        Args:
            tool_call: 原始工具呼叫請求。
            message: 提供給 Agent 的錯誤訊息。

        Returns:
            標記為錯誤的 ToolResult。
        """
        return ToolResult(
            tool_call_id=tool_call.id,
            name=tool_call.name,
            content=message,
            is_error=True,
        )
