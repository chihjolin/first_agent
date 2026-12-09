from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class ToolDefinition:
    """Agent Runtime 使用的工具定義。

    描述工具的名稱、用途及輸入參數，
    不包含任何特定 LLM Provider 的格式。

    Attributes:
        name: 工具的唯一名稱，例如 search_knowledge_base。
        description: 讓 LLM 理解工具用途的描述。
        parameters: 工具輸入參數的 JSON Schema。
    """

    name: str
    description: str
    parameters: dict[str, Any]


@dataclass(slots=True)
class ToolCall:
    """LLM 要求執行工具時產生的呼叫請求。

    僅描述 LLM 決定呼叫的工具名稱與參數意圖，
    不負責實際執行工具邏輯。

    Attributes:
        id: 此次工具呼叫的唯一識別碼，用於與 ToolResult 對應。
        name: 欲呼叫的工具名稱，例如 search_knowledge_base。
        arguments: 傳遞給工具的輸入參數字典。
    """

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(slots=True)
class LLMMessage:
    """Agent Runtime 使用的對話訊息模型。

    統一系統內部與 LLM 互動的訊息格式，避免直接依賴特定框架
    （如 LangChain 的 Message 類別），由 Adapter 負責對外格式轉換。

    Attributes:
        role: 訊息發送者角色，預期為 system、user、assistant 或 tool。
        content: 訊息文字內容；當 assistant 發起 Tool Call 時可為 None。
        tool_calls: assistant 要求執行的工具呼叫清單，僅 assistant 角色使用。
        tool_call_id: 對應原始 ToolCall 的識別碼，僅 tool 角色使用。
        name: 實際執行的工具名稱，主要供 tool 角色保留來源工具資訊。
    """

    role: str
    content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None


@dataclass(slots=True)
class LLMResponse:
    """Agent Runtime 使用的 LLM 單次推論結果。

    隔離 LiteLLM、Ollama、OpenAI 等不同 LLM Provider 的原始回應格式，由 Adapter 正規化後提供給上層 Agent 迴圈判斷下一步。

    Attributes:
        content: LLM 生成的文字回覆內容；若僅觸發工具呼叫則可能為 None。
        tool_calls: LLM 決定呼叫的工具請求清單。
        model: 實際執行本次推論的模型名稱。
        usage: Token 消耗等用量資訊，保留字典結構以相容各 Provider 差異。
    """

    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    model: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ToolResult:
    """Agent Runtime 使用的工具執行結果。

    與 ToolCall 對應，描述工具實際執行完成後回傳給 Agent 與 LLM 的輸出狀態。

    Attributes:
        tool_call_id: 對應原始 ToolCall 的識別碼。
        name: 實際執行的工具名稱。
        content: 工具執行後回傳的文字結果或錯誤說明。
        is_error: 標記本次工具執行是否發生錯誤。
    """

    tool_call_id: str
    name: str
    content: str
    is_error: bool = False


@dataclass(slots=True)
class AgentResult:
    """Agent Workflow 最終輸出的推論結果。

    作為整個 Agent Runtime 對外回傳的統一契約，
    包含最終回覆、模型用量與可供觀測除錯的執行歷程。

    Attributes:
        answer: Agent 最終回覆給使用者的文字內容。
        model: 最終產生回覆所使用的 LLM 名稱。
        usage: 整體推論流程的 Token 使用量等統計資訊。
        tool_calls: 本次推論過程中使用過的工具呼叫紀錄，供日誌與追蹤使用。
        metadata: 額外的流程中繼資料，例如延遲時間或檢索到的文件清單。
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
