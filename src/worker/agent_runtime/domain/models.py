from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class ToolCall:
    """
    LLM 要求執行 Tool 時所產生的 Tool Call Contract。

    例如 LLM 決定：

        search_knowledge_base(
            query="開立證券戶條件"
        )

    就可以轉換成：

        ToolCall(
            id="call_123",
            name="search_knowledge_base",
            arguments={
                "query": "開立證券戶條件"
            },
        ),

    注意：
    ToolCall 只描述「LLM 想做什麼」， 不負責實際執行 Tool。
    """

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(slots=True)
class LLMMessage:
    """
    LLM 對話訊息的 Domain Contract。

    這是 Agent Runtime 自己定義的 Message 格式，
    不直接使用 LangChain 的 HumanMessage / AIMessage / ToolMessage。
    後續由 LLM Adapter 負責將這個 Domain Model 轉換成 LiteLLM / LangChain 所需要的格式。

    例如：

        - 一般 user message

            LLMMessage(
                role="user",
                content="如何開立證券戶？"
            )

        - assistant 普通回覆

            LLMMessage(
                role="assistant",
                content="我來幫你查詢。",
            )

        - assistant Tool Call

            LLMMessage(
                role="assistant",
                content=None,
                tool_calls=[
                    ToolCall(
                        id="call_123",
                        name="get_weather",
                        arguments={"city": "台北"},
                    )
                ],
            )

        - tool result

            LLMMessage(
                role="tool",
                content="台北目前 25°C，晴天。",
                tool_call_id="call_123",
                name="get_weather",
            )



    role 表示誰產生這個 message，預期包含：
        - system
        - user
        - assistant
        - tool

    content：
        實際訊息內容。
        但是 Tool Calling 時，content=None是合法的，因為這一輪 assistant 不一定在說話，而是在提出 Tool Call。


    tool_calls :
        只有 assistant message 需要。

    tool_call_id:
        Tool message 用來說：「這個 Tool Result 是回應哪一個 Tool Call？」

    name:
        主要讓 tool message 可以保留實際 Tool 名稱

    """

    role: str
    content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None


@dataclass(slots=True)
class LLMResponse:
    """
    LLM 推論結果的 Domain Contract。

    用來隔離不同 LLM Provider 的 Response 格式。

    例如 LiteLLM、Ollama、OpenAI 等 Provider 最後都應該被 Adapter 正規化成這個格式。

    content：
        LLM 產生的文字內容。

    tool_calls：
        如果 LLM 決定呼叫 Tool， 則會在這裡提供 ToolCall。

    model：
        實際使用的模型名稱。

    usage：
        Token 使用量等資訊。 不同 Provider 提供的欄位可能不同， 因此使用 Dict 保留彈性。
    """

    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)

    model: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ToolResult:
    """
    Tool 執行結果的 Domain Contract。

    ToolCall 描述： 「LLM 要做什麼」
    ToolResult 描述： 「Tool 實際做完後得到什麼」

    例如：
        ToolResult(
            tool_call_id="call_123",
            name="search_knowledge_base",
            content="開立證券戶需要準備..."
        )

    tool_call_id：
        用來對應原本的 ToolCall。

    name：
        實際執行的 Tool 名稱。

    content：
        Tool 回傳給 Agent / LLM 的結果。

    is_error：
        表示 Tool 執行是否失敗。
    """

    tool_call_id: str
    name: str
    content: str
    is_error: bool = False


@dataclass(slots=True)
class AgentResult:
    """
    Agent Workflow 最終輸出的 Domain Contract。

    這是整個 Agent Runtime 對外傳遞的最終推論結果。

    例如：

        AgentResult(
            answer="開立證券戶需要準備...",
            model="llama3.1",
            usage={"total_tokens": 250},
        )

    answer：
        Agent 最終回覆給使用者的文字。

    model：
        最終使用的 LLM。

    usage：
        Token 使用量等資訊。

    tool_calls：
        本次 Agent 推論過程中使用過的 Tool， 可用於 logging、debugging、observability。

    metadata：
        保留額外的 workflow metadata， 例如 latency、retrieved_documents 等資訊。
    """

    answer: str
    model: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    tool_calls: list[ToolCall] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class RetrievedDocument:
    """Agent Runtime 使用的文件檢索結果。

    將不同 Retrieval Provider 的搜尋結果統一為 Domain Contract，
    避免上層 Agent 依賴特定資料庫或向量搜尋實作。

    Attributes:
        id: Chunk 的唯一識別碼。
        document_id: 所屬文件的識別碼。
        chunk_index: Chunk 在原始文件中的順序。
        content: Chunk 的文字內容。
        metadata: Chunk 的額外 metadata。
        similarity_score: Query 與 Chunk 之間的餘弦相似度。
    """

    id: str
    document_id: str
    chunk_index: int
    content: str
    metadata: dict[str, Any] | None
    similarity_score: float
