"""Data models returned by the document API."""

from datetime import date, datetime
from enum import Enum
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator


DepartmentCode = Literal[
    "general", "hr", "finance", "rd", "sales", "legal", "security", "executive"
]


class HealthComponentResponse(BaseModel):
    """Health status for one infrastructure dependency."""

    status: Literal["ok", "unavailable"]
    latency_ms: float = Field(ge=0, description="本次检查耗时（毫秒）")
    detail: str = Field(description="不包含密码或连接串的检查说明")


class ReadinessResponse(BaseModel):
    """Whether the API can currently provide the complete RAG workflow."""

    status: Literal["ready", "not_ready"]
    checked_at: datetime
    components: dict[str, HealthComponentResponse]


class LoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    username: str = Field(min_length=1, max_length=64, description="登录用户名")
    password: str = Field(min_length=1, max_length=256, description="登录密码")


class CurrentUserResponse(BaseModel):
    username: str
    role: Literal["user", "admin"]
    department: DepartmentCode


class DepartmentResponse(BaseModel):
    code: DepartmentCode
    name: str


class ManagedUserResponse(BaseModel):
    id: int
    username: str
    role: Literal["user", "admin"]
    department: DepartmentCode
    active: bool
    system_account: bool
    created_at: datetime


class CreateUserRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    username: str = Field(min_length=1, max_length=64, description="登录用户名")
    password: str = Field(min_length=8, max_length=256, description="初始密码")
    role: Literal["user", "admin"] = Field(default="user", description="系统角色")
    department: DepartmentCode = Field(description="账号所属部门")


class UpdateUserRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "admin"] | None = None
    department: DepartmentCode | None = None
    active: bool | None = None

    @model_validator(mode="after")
    def require_a_change(self) -> "UpdateUserRequest":
        if self.role is None and self.department is None and self.active is None:
            raise ValueError("至少提供一个要修改的字段")
        return self


class ResetPasswordRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    password: str = Field(min_length=8, max_length=256, description="新密码")


class DeleteUserResponse(BaseModel):
    user_id: int
    username: str
    deleted: bool


class ConversationTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=2000)


class DocumentStatus(str, Enum):
    """Lifecycle shared by synchronous and asynchronous ingestion."""

    UPLOADED = "uploaded"
    PARSING = "parsing"
    INDEXING = "indexing"
    READY = "ready"
    FAILED = "failed"


class DocumentBlockType(str, Enum):
    """Normalized content types emitted by every document parser."""

    TITLE = "title"
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    LIST_ITEM = "list_item"
    TABLE = "table"
    CODE = "code"
    PICTURE = "picture"


class BoundingBox(BaseModel):
    """A rectangular source region using the parser's original coordinates."""

    left: float
    top: float
    right: float
    bottom: float
    coordinate_origin: Literal["top_left", "bottom_left"] = "top_left"


class DocumentBlock(BaseModel):
    """One parser-independent document unit with source provenance."""

    id: str = Field(description="内容块唯一编号，格式为 文档ID:block:序号")
    document_id: UUID = Field(description="内容块所属文档编号")
    block_index: int = Field(ge=0, description="内容块在文档阅读顺序中的位置")
    block_type: DocumentBlockType = Field(description="标题、段落、表格等统一类型")
    content: str = Field(description="可检索的纯文本或 Markdown 表格")
    heading_path: list[str] = Field(
        default_factory=list,
        description="该内容块所在的多级标题路径",
    )
    page_number: int | None = Field(
        default=None,
        ge=1,
        description="PDF/Word 中从 1 开始的页码",
    )
    bbox: BoundingBox | None = Field(
        default=None,
        description="内容块在原页中的矩形坐标",
    )
    sheet_name: str | None = Field(default=None, description="Excel Sheet 名称")
    cell_range: str | None = Field(default=None, description="Excel 单元格区域，如 A1:D8")
    slide_number: int | None = Field(
        default=None,
        ge=1,
        description="PPT 中从 1 开始的幻灯片编号",
    )


class Document(BaseModel):
    """Metadata saved for one uploaded text document."""

    id: UUID = Field(description="系统为文档生成的唯一编号")
    filename: str = Field(description="用户上传时的原始文件名")
    content_type: str = Field(description="文档的 MIME 类型")
    size_bytes: int = Field(description="文件大小，单位为字节")
    sha256: str = Field(description="根据文件内容计算的 SHA-256 指纹")
    status: DocumentStatus = Field(description="文档当前处理状态")
    chunk_count: int = Field(default=0, description="文档被切分出的文本块数量")
    failure_reason: str | None = Field(default=None, description="处理失败原因；正常时为空")
    object_key: str | None = Field(
        default=None,
        description="原始文件在 MinIO 中的对象键；旧版本地文档为空",
    )
    ingestion_task_id: str | None = Field(
        default=None,
        description="Celery 后台任务编号，用于排查入库任务",
    )
    parser_name: str | None = Field(default=None, description="实际使用的解析器")
    block_count: int = Field(default=0, ge=0, description="解析生成的统一内容块数量")
    page_count: int | None = Field(default=None, ge=0, description="解析得到的页数")
    created_at: datetime = Field(description="文档上传时间，使用 UTC 时区")
    title: str | None = Field(default=None, description="文档标题")
    source_type: str = Field(default="upload", description="来源类型，例如 wiki、jira、email")
    department: str = Field(default="general", description="文档归属部门")
    allowed_users: list[str] = Field(default_factory=list, description="允许访问的用户名")
    allowed_departments: list[str] = Field(
        default_factory=lambda: ["all"], description="允许访问的部门"
    )
    classification: Literal["public", "internal", "confidential", "restricted"] = Field(
        default="public", description="文档密级"
    )
    version: int = Field(default=1, ge=1, description="文档版本号")
    effective_date: date | None = Field(default=None, description="文档生效日期")
    is_current: bool = Field(default=True, description="是否为当前有效版本")


class DocumentStatusResponse(BaseModel):
    """Compact response used when a client only needs processing status."""

    document_id: UUID = Field(description="文档唯一编号")
    status: DocumentStatus = Field(description="文档当前处理状态")
    failure_reason: str | None = Field(default=None, description="处理失败原因；正常时为空")
    ingestion_task_id: str | None = Field(default=None, description="Celery 后台任务编号")


class DeleteDocumentResponse(BaseModel):
    """Confirmation returned after a document and its local data are removed."""

    document_id: UUID = Field(description="已删除文档的唯一编号")
    filename: str = Field(description="已删除文档的原始文件名")
    deleted: bool = Field(description="是否删除成功")


class TextChunk(BaseModel):
    """A searchable piece of a document with its original character range."""

    id: str = Field(description="文本块唯一编号，格式为 文档ID:序号")
    document_id: UUID = Field(description="该文本块所属的文档编号")
    chunk_index: int = Field(description="文本块在文档中的顺序，从 0 开始")
    content: str = Field(description="文本块正文")
    char_start: int = Field(description="文本块在原文中的起始字符位置")
    char_end: int = Field(description="文本块在原文中的结束字符位置")
    block_ids: list[str] = Field(
        default_factory=list,
        description="组成该文本块的 DocumentBlock 编号",
    )
    page_number: int | None = Field(default=None, ge=1, description="证据页码")
    bbox: BoundingBox | None = Field(default=None, description="证据在页面中的位置")
    sheet_name: str | None = Field(default=None, description="证据所在 Excel Sheet")
    cell_range: str | None = Field(default=None, description="证据所在单元格区域")
    slide_number: int | None = Field(default=None, ge=1, description="证据所在幻灯片")


class QueryRequest(BaseModel):
    """Configuration for permission-aware keyword, vector, or hybrid retrieval."""

    query: str = Field(
        min_length=1,
        max_length=200,
        description="要在知识库中搜索的问题或关键词",
        examples=["FastAPI 有什么特点？"],
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=50,
        description="最多返回多少个相关文本块，可填写 1 到 50",
        examples=[5],
    )
    mode: Literal["keyword", "vector", "hybrid"] = Field(
        default="keyword",
        description="检索方式：keyword 为关键词，vector 为语义向量，hybrid 为融合检索",
        examples=["hybrid"],
    )
    keyword_weight: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="混合检索中的关键词排名权重",
    )
    vector_weight: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="混合检索中的向量排名权重",
    )
    rrf_k: int = Field(
        default=10,
        ge=0,
        le=1000,
        description="RRF 排名平滑参数；越小越重视每一路检索的前几名",
    )
    rerank: bool = Field(
        default=False,
        description="是否使用本地交叉编码器对前 20 个候选重新排序",
    )
    context_top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="上下文证据上限；系统还会根据相关性动态减少实际数量",
    )
    context_token_budget: int = Field(
        default=1200,
        ge=500,
        le=20000,
        description="上下文的估算 Token 上限",
    )
    max_contexts_per_document: int = Field(
        default=1,
        ge=1,
        le=4,
        description="同一篇文档最多贡献多少个上下文；当前安全上限固定为 1",
    )
    answer_mode: Literal["strict", "knowledge_first"] = Field(
        default="knowledge_first",
        description="strict 只允许知识库答案；knowledge_first 无证据时可使用模型常识",
    )
    conversation_history: list[ConversationTurn] = Field(
        default_factory=list,
        max_length=6,
        description="最近六条对话，用于理解省略表达和改写追问",
    )

    @model_validator(mode="after")
    def validate_hybrid_weights(self) -> "QueryRequest":
        if (
            self.mode == "hybrid"
            and self.keyword_weight == 0
            and self.vector_weight == 0
        ):
            raise ValueError("混合检索的两个权重不能同时为 0")
        return self


class SearchResult(BaseModel):
    """One evidence chunk returned by keyword retrieval."""

    document_id: UUID = Field(description="命中文档的唯一编号")
    filename: str = Field(description="命中文档的原始文件名")
    chunk_id: str = Field(description="命中文本块的唯一编号")
    content: str = Field(description="可作为回答依据的原文内容")
    char_start: int = Field(description="该证据在原文中的起始字符位置")
    char_end: int = Field(description="该证据在原文中的结束字符位置")
    score: float = Field(description="关键词相关性分数；越大表示越相关")
    matched_keywords: list[str] = Field(description="查询与正文共同出现的关键词")
    block_ids: list[str] = Field(default_factory=list, description="证据对应的内容块编号")
    page_number: int | None = Field(default=None, description="证据页码")
    bbox: BoundingBox | None = Field(default=None, description="证据在原页中的位置")
    sheet_name: str | None = Field(default=None, description="证据所在 Excel Sheet")
    cell_range: str | None = Field(default=None, description="证据所在单元格区域")
    slide_number: int | None = Field(default=None, description="证据所在幻灯片")
    source_available: bool = Field(default=False, description="是否可从对象存储打开原文")
    source_type: str = "upload"
    department: str = "general"
    classification: str = "public"
    version: int = 1
    effective_date: date | None = None


class QueryWarning(BaseModel):
    """A document-level problem that did not prevent the overall query."""

    document_id: UUID = Field(description="出现问题的文档编号")
    filename: str = Field(description="出现问题的文档名")
    message: str = Field(description="该文档未参与检索的原因")


class EvidenceContext(BaseModel):
    """One deduplicated evidence block prepared for answer generation."""

    citation_id: str = Field(description="本次查询内的证据编号，例如 C1")
    document_id: UUID = Field(description="证据所属文档编号")
    filename: str = Field(description="证据所属文档名")
    chunk_ids: list[str] = Field(description="合并到该证据中的原始文本块编号")
    content: str = Field(description="准备交给大模型阅读的证据正文")
    char_start: int = Field(description="证据在原文中的起始字符位置")
    char_end: int = Field(description="证据在原文中的结束字符位置")
    score: float = Field(description="组成该证据的最高检索或重排序分数")
    estimated_tokens: int = Field(description="该证据的估算 Token 数")
    quality_level: Literal["authoritative", "general", "opinion"] = Field(
        default="general",
        description="根据文本线索得到的来源质量提示，不代表事实已经人工核验",
    )
    quality_note: str = Field(
        default="一般资料：回答时应保持审慎表述。",
        description="提供给模型和用户的证据使用提醒",
    )
    source_type: str = "upload"
    department: str = "general"
    classification: str = "public"
    version: int = 1
    effective_date: date | None = None
    block_ids: list[str] = Field(default_factory=list, description="证据对应的统一内容块")
    page_number: int | None = Field(default=None, description="原文页码")
    bbox: BoundingBox | None = Field(default=None, description="原文高亮位置")
    sheet_name: str | None = Field(default=None, description="Excel Sheet")
    cell_range: str | None = Field(default=None, description="Excel 单元格区域")
    slide_number: int | None = Field(default=None, description="PPT 幻灯片编号")
    source_available: bool = Field(default=False, description="是否可打开 MinIO 原文")


class ExtractiveAnswer(BaseModel):
    """A deterministic no-model answer copied from one evidence sentence."""

    text: str = Field(description="关闭大模型时，从原文抽取的简短回答")
    citation_ids: list[str] = Field(description="支持该抽取结果的证据编号")


class QueryResponse(BaseModel):
    """Permission-filtered retrieval output and citation-ready context."""

    query: str = Field(description="本次实际执行的查询内容")
    mode: Literal["keyword", "vector", "hybrid"] = Field(
        description="本次使用的检索方式"
    )
    embedding_model: str | None = Field(
        default=None,
        description="向量检索使用的模型；关键词检索时为空",
    )
    reranker_model: str | None = Field(
        default=None,
        description="执行重排序时使用的模型；未启用时为空",
    )
    results: list[SearchResult] = Field(description="按照相关性从高到低排列的证据")
    contexts: list[EvidenceContext] = Field(
        default_factory=list,
        description="去重、合并并编号后，可交给大模型的上下文证据",
    )
    context_token_count: int = Field(
        default=0,
        description="本次上下文使用的估算 Token 总数",
    )
    context_text: str = Field(
        default="",
        description="带 C1、C2 证据编号，可直接提供给大模型的上下文文本",
    )
    extractive_answer: ExtractiveAnswer | None = Field(
        default=None,
        description="未调用大模型时可直接展示的原文抽取结果；无证据时为空",
    )
    warnings: list[QueryWarning] = Field(
        default_factory=list,
        description="未导致整次查询失败的文档级警告",
    )


class AnswerClaim(BaseModel):
    """One answer statement and the evidence identifiers supporting it."""

    text: str = Field(description="由知识库证据直接支持的一条结论")
    citation_ids: list[str] = Field(description="支持该结论的 C1、C2 等证据编号")


class AnswerResponse(BaseModel):
    """Grounded, general, or system answer together with its retrieval trace."""

    answer: str = Field(description="带证据编号、可直接展示给用户的最终答案")
    claims: list[AnswerClaim] = Field(description="经过引用校验的结构化结论")
    insufficient_evidence: bool = Field(description="现有知识库证据是否不足以回答")
    model: str | None = Field(description="生成答案的 DeepSeek 模型；未调用时为空")
    retrieval: QueryResponse = Field(description="生成答案所依据的完整检索结果")
    intent: Literal["identity", "realtime", "knowledge", "general"] = Field(
        default="knowledge",
        description="系统识别的问题类型",
    )
    answer_source: Literal[
        "knowledge_base", "model_general", "system", "none"
    ] = Field(
        default="knowledge_base",
        description="答案实际来自企业知识库、模型通用知识、系统说明或无答案",
    )
    rewritten_query: str | None = Field(
        default=None,
        description="多轮追问被补全后的检索问题；没有改写时为空",
    )


class DocumentEmbeddings(BaseModel):
    """Cached dense vectors for all chunks of one document."""

    document_id: UUID
    content_sha256: str
    model_name: str
    dimension: int
    chunk_ids: list[str]
    vectors: list[list[float]]


