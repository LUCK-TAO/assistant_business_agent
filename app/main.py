"""Permission-aware hybrid retrieval and grounded enterprise Q&A API."""

from datetime import UTC, datetime
from hashlib import sha256
import json
import os
from pathlib import Path
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile, status
from fastapi.responses import FileResponse, RedirectResponse
from app import agent

from app.chunking import blocks_from_text, chunk_blocks, chunk_text
from app.auth import (
    AuthStore,
    AuthUser,
    DuplicateUsernameError,
    ManagedUser,
    UserNotFoundError,
)
from app.answer_routing import (
    classify_intent,
    filter_context_candidates,
    is_high_risk_query,
    select_context_candidates,
    should_rewrite_query,
)
from app.config import load_env_file
from app.context_assembly import assemble_contexts, estimate_tokens, format_contexts_for_llm
from app.embeddings import EmbeddingProvider, FastEmbedProvider
from app.extractive_answer import build_extractive_answer
from app.hybrid_retrieval import reciprocal_rank_fusion
from app.health import ReadinessChecker, SystemReadinessChecker
from app.llm import (
    DeepSeekProvider,
    LLMConfigurationError,
    LLMProvider,
    LLMServiceError,
    validate_citations,
)
from app.models import (
    AnswerClaim,
    AnswerResponse,
    CreateUserRequest,
    CurrentUserResponse,
    DeleteUserResponse,
    DepartmentResponse,
    DeleteDocumentResponse,
    Document,
    DocumentBlock,
    DocumentEmbeddings,
    DocumentStatus,
    DocumentStatusResponse,
    LoginRequest,
    ManagedUserResponse,
    ReadinessResponse,
    QueryRequest,
    QueryResponse,
    QueryWarning,
    ResetPasswordRequest,
    SearchResult,
    TextChunk,
    UpdateUserRequest,
)
from app.dispatch import CeleryIngestionDispatcher, IngestionDispatcher
from app.object_storage import ObjectStore, minio_from_env
from app.permissions import can_access_document
from app.retrieval import search_chunks
from app.reranking import FastEmbedReranker, RerankerProvider, rerank_results
from app.storage import DuplicateDocumentError, LocalDocumentStore
from app.vector_retrieval import deduplicate_semantic_results, search_vectors
from app.celery_app import celery_app, redis_url


MAX_DOCUMENT_FILE_SIZE = 25 * 1024 * 1024
SUPPORTED_UPLOADS = {
    ".txt": "text/plain",
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
}
RERANK_CANDIDATE_COUNT = 20
PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_env_file(PROJECT_ROOT / ".env")
PROJECT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_DATA_DIR = Path(
    os.environ.get("APP_DATA_DIR", str(PROJECT_DATA_DIR))
).resolve()
MODEL_CACHE_DIR = Path(
    os.environ.get("APP_MODEL_CACHE_DIR", str(PROJECT_DATA_DIR / "model_cache"))
).resolve()
DEMO_DATASET_PATH = PROJECT_ROOT / "datasets" / "enterprise_demo" / "questions.json"
UPLOAD_PAGE = Path(__file__).resolve().parent / "static" / "index.html"


app = FastAPI(
    title="企业知识库助手 API",
    description=(
        "这是企业知识助手的后端调试页面。系统支持登录和文档权限过滤、多格式异步入库、"
        "MinIO 原文存储、Docling/OCR 解析、"
        "关键词和语义向量混合检索、交叉编码器重排序、动态证据截断，以及 DeepSeek "
        "证据问答和引用校验。页面中的 Curl 是自动生成的命令示例，"
        "Request URL 是请求地址，Server response 是后端实际返回结果。"
    ),
    version="0.2.0",
    openapi_tags=[
        {"name": "系统", "description": "查看服务是否正常以及接口文档入口。"},
        {"name": "用户管理", "description": "管理员创建账号并分配角色、部门和启用状态。"},
        {"name": "文档", "description": "上传多格式文档，查询状态、统一内容块和检索切块。"},
        {"name": "检索", "description": "使用关键词或语义向量从文档中寻找相关证据。"},
        {"name": "问答", "description": "检索证据并调用 DeepSeek 生成带引用的答案。"},
    ],
)
app.state.document_store = LocalDocumentStore(DEFAULT_DATA_DIR)
app.state.object_store = minio_from_env()
app.state.ingestion_dispatcher = CeleryIngestionDispatcher()
app.state.embedding_provider = FastEmbedProvider(MODEL_CACHE_DIR)
app.state.reranker_provider = FastEmbedReranker(MODEL_CACHE_DIR)
app.state.llm_provider = DeepSeekProvider(
    api_key=os.environ.get("DEEPSEEK_API_KEY", ""),
    model_name=os.environ.get("DEEPSEEK_MODEL", "deepseek-v4-flash"),
    base_url=os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
)
app.state.auth_store = AuthStore(
    os.environ["DATABASE_URL"],
    admin_username=os.environ.get("ADMIN_USERNAME", "admin"),
    admin_password=os.environ.get("ADMIN_PASSWORD", "change-this-admin-password"),
    user_username=os.environ.get("USER_USERNAME", "user"),
    user_password=os.environ.get("USER_PASSWORD", "change-this-user-password"),
    admin_department=os.environ.get("ADMIN_DEPARTMENT", "executive"),
    user_department=os.environ.get("USER_DEPARTMENT", "rd"),
)
app.state.agent_runs = agent.RunStore(os.environ["DATABASE_URL"])
SESSION_COOKIE = "knowledge_assistant_session"


def get_document_store(request: Request) -> LocalDocumentStore:
    """Expose storage through dependency injection for easy replacement/testing."""

    return request.app.state.document_store


def get_object_store(request: Request) -> ObjectStore:
    return request.app.state.object_store


def get_ingestion_dispatcher(request: Request) -> IngestionDispatcher:
    return request.app.state.ingestion_dispatcher


def get_embedding_provider(request: Request) -> EmbeddingProvider:
    """Return the configured local embedding provider."""

    return request.app.state.embedding_provider


def get_reranker_provider(request: Request) -> RerankerProvider:
    """Return the optional local cross-encoder provider."""

    return request.app.state.reranker_provider


def get_llm_provider(request: Request) -> LLMProvider:
    """Return the configured answer-generation provider."""

    return request.app.state.llm_provider


def get_auth_store(request: Request) -> AuthStore:
    return request.app.state.auth_store


def get_readiness_checker(request: Request) -> ReadinessChecker:
    return SystemReadinessChecker(
        auth_store=request.app.state.auth_store,
        object_store=request.app.state.object_store,
        redis_url=redis_url,
        celery_app=celery_app,
        model_cache_dir=MODEL_CACHE_DIR,
    )


def require_user(
    request: Request,
    auth: AuthStore = Depends(get_auth_store),
) -> AuthUser:
    user = auth.user_for_session(request.cookies.get(SESSION_COOKIE))
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="请先登录后再使用知识库。",
        )
    return user


def require_admin(user: AuthUser = Depends(require_user)) -> AuthUser:
    if user.role != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="只有管理员可以管理知识库文档。",
        )
    return user


def public_run(run):
    return {k: v for k, v in run.items() if k not in ("scope", "sources")}


def owned_run(state, uid, user):
    run = state.agent_runs.get(uid, user.id)
    agent.validate_access(run, user, state.document_store)
    return run


@app.post("/agent/runs", tags=["Agent"], summary="执行多步任务，返回工具记录和证据")
def start_run(goal: agent.Goal, request: Request, user: AuthUser = Depends(require_user)):
    state = request.app.state
    parent = owned_run(state, goal.parent, user) if goal.parent else None
    if parent and parent["status"] not in ("approved", "completed"):
        raise HTTPException(409, "只能接续已完成的任务")
    run = agent.execute(
        goal, user, state.document_store, lambda: require_user(request, state.auth_store),
        lambda q: query_documents(q, state.document_store, state.embedding_provider,
                                  state.reranker_provider, user),
        state.llm_provider, parent,
    )
    state.agent_runs.save(run, user.id)
    return public_run(run)


@app.get("/agent/runs/{uid}", tags=["Agent"], summary="重新校验权限并查看本人任务")
def view_run(uid: UUID, request: Request, user: AuthUser = Depends(require_user)):
    return public_run(owned_run(request.app.state, uid, user))


@app.post("/agent/runs/{uid}/decision", tags=["Agent"], summary="确认或拒绝本人报告草稿")
def decide_run(uid: UUID, decision: agent.Decision, request: Request,
               user: AuthUser = Depends(require_user)):
    state = request.app.state
    owned_run(state, uid, user)
    status = "approved" if decision.approve else "rejected"
    return public_run(state.agent_runs.decide(uid, user.id, status))


@app.post("/auth/login", response_model=CurrentUserResponse, tags=["系统"])
def login(
    credentials: LoginRequest,
    response: Response,
    auth: AuthStore = Depends(get_auth_store),
) -> CurrentUserResponse:
    user = auth.authenticate(credentials.username, credentials.password)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="用户名或密码错误。",
        )
    token = auth.create_session(user.id)
    response.set_cookie(
        SESSION_COOKIE,
        token,
        httponly=True,
        samesite="lax",
        secure=False,
        max_age=12 * 60 * 60,
    )
    return CurrentUserResponse(
        username=user.username, role=user.role, department=user.department
    )


@app.get("/auth/me", response_model=CurrentUserResponse, tags=["系统"])
def current_user(user: AuthUser = Depends(require_user)) -> CurrentUserResponse:
    return CurrentUserResponse(
        username=user.username, role=user.role, department=user.department
    )


@app.post("/auth/logout", tags=["系统"])
def logout(
    request: Request,
    response: Response,
    auth: AuthStore = Depends(get_auth_store),
) -> dict[str, bool]:
    auth.delete_session(request.cookies.get(SESSION_COOKIE))
    response.delete_cookie(SESSION_COOKIE)
    return {"logged_out": True}


DEPARTMENTS = (
    ("general", "通用"),
    ("hr", "人力资源部"),
    ("finance", "财务部"),
    ("rd", "研发部"),
    ("sales", "销售部"),
    ("legal", "法务部"),
    ("security", "安全部"),
    ("executive", "管理层"),
)


def _managed_user_response(user: ManagedUser) -> ManagedUserResponse:
    return ManagedUserResponse(
        id=user.id,
        username=user.username,
        role=user.role,
        department=user.department,
        active=user.active,
        system_account=user.system_account,
        created_at=user.created_at,
    )


@app.get(
    "/departments",
    response_model=list[DepartmentResponse],
    tags=["用户管理"],
    summary="查看可分配部门",
)
def list_departments(
    _admin: AuthUser = Depends(require_admin),
) -> list[DepartmentResponse]:
    return [DepartmentResponse(code=code, name=name) for code, name in DEPARTMENTS]


@app.get(
    "/admin/users",
    response_model=list[ManagedUserResponse],
    tags=["用户管理"],
    summary="查看用户账号",
)
def list_managed_users(
    auth: AuthStore = Depends(get_auth_store),
    _admin: AuthUser = Depends(require_admin),
) -> list[ManagedUserResponse]:
    return [_managed_user_response(user) for user in auth.list_users()]


@app.post(
    "/admin/users",
    response_model=ManagedUserResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["用户管理"],
    summary="创建用户并分配部门",
)
def create_managed_user(
    request: CreateUserRequest,
    auth: AuthStore = Depends(get_auth_store),
    _admin: AuthUser = Depends(require_admin),
) -> ManagedUserResponse:
    try:
        user = auth.create_user(
            request.username,
            request.password,
            request.role,
            request.department,
        )
    except DuplicateUsernameError as error:
        raise HTTPException(status_code=409, detail="用户名已经存在。") from error
    return _managed_user_response(user)


@app.patch(
    "/admin/users/{user_id}",
    response_model=ManagedUserResponse,
    tags=["用户管理"],
    summary="修改用户角色、部门或状态",
)
def update_managed_user(
    user_id: int,
    request: UpdateUserRequest,
    auth: AuthStore = Depends(get_auth_store),
    admin: AuthUser = Depends(require_admin),
) -> ManagedUserResponse:
    target = auth.get_user(user_id)
    if target is None:
        raise HTTPException(status_code=404, detail="没有找到这个用户。")
    if target.system_account and (
        request.role is not None or request.active is not None
    ):
        raise HTTPException(
            status_code=400,
            detail="系统内置账号只能修改所属部门；角色和启用状态由 .env 管理。",
        )
    if target.id == admin.id and (
        request.role == "user" or request.active is False
    ):
        raise HTTPException(status_code=400, detail="不能降低或停用当前登录账号。")
    try:
        updated = auth.update_user(
            user_id,
            role=request.role,
            department=request.department,
            active=request.active,
        )
    except UserNotFoundError as error:
        raise HTTPException(status_code=404, detail="没有找到这个用户。") from error
    return _managed_user_response(updated)


@app.post(
    "/admin/users/{user_id}/reset-password",
    tags=["用户管理"],
    summary="重置用户密码",
)
def reset_managed_user_password(
    user_id: int,
    request: ResetPasswordRequest,
    auth: AuthStore = Depends(get_auth_store),
    _admin: AuthUser = Depends(require_admin),
) -> dict[str, bool]:
    target = auth.get_user(user_id)
    if target is None:
        raise HTTPException(status_code=404, detail="没有找到这个用户。")
    if target.system_account:
        raise HTTPException(
            status_code=400,
            detail="系统内置账号的密码请在 .env 中修改并重启服务。",
        )
    auth.reset_password(user_id, request.password)
    return {"password_reset": True}


@app.delete(
    "/admin/users/{user_id}",
    response_model=DeleteUserResponse,
    tags=["用户管理"],
    summary="删除非系统用户",
)
def delete_managed_user(
    user_id: int,
    auth: AuthStore = Depends(get_auth_store),
    admin: AuthUser = Depends(require_admin),
) -> DeleteUserResponse:
    target = auth.get_user(user_id)
    if target is None:
        raise HTTPException(status_code=404, detail="没有找到这个用户。")
    if target.system_account:
        raise HTTPException(status_code=400, detail="系统内置账号不能删除。")
    if target.id == admin.id:
        raise HTTPException(status_code=400, detail="不能删除当前登录账号。")
    auth.delete_user(user_id)
    return DeleteUserResponse(user_id=user_id, username=target.username, deleted=True)


@app.get("/", tags=["系统"], summary="查看服务入口")
def read_root() -> dict[str, str]:
    """Return a friendly message for people opening the API in a browser."""

    return {
        "message": "企业知识库助手 API 正在运行",
        "docs": "/docs",
        "ui": "/ui",
    }


@app.get("/demo/queries", include_in_schema=False)
def list_demo_queries(
    store: LocalDocumentStore = Depends(get_document_store),
    _user: AuthUser = Depends(require_user),
) -> dict[str, object]:
    """Expose sample questions when the enterprise demo corpus is active."""

    enterprise_documents = [
        document
        for document in store.list_all()
        if document.department != "general" and document.source_type != "upload"
    ]
    if not enterprise_documents:
        return {"enabled": False, "queries": []}
    if not DEMO_DATASET_PATH.exists():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="没有找到企业演示问题集，请先运行企业语料安装脚本。",
        )
    dataset = json.loads(DEMO_DATASET_PATH.read_text(encoding="utf-8"))
    queries = []
    for item in dataset["queries"]:
        query = dict(item)
        query["relevant_document_ids"] = [
            str(uuid5(NAMESPACE_URL, f"enterprise-demo:{semantic_id}"))
            for semantic_id in item.get("expected_documents", [])
        ]
        queries.append(query)
    return {
        "enabled": True,
        "company": dataset.get("company"),
        "document_count": len(enterprise_documents),
        "query_count": len(queries),
        "queries": queries,
    }


@app.get(
    "/ui",
    tags=["系统"],
    summary="打开中文操作页面",
    include_in_schema=False,
)
def read_upload_page() -> FileResponse:
    """Return the beginner-friendly upload and query page."""

    return FileResponse(UPLOAD_PAGE)


@app.get("/health", tags=["系统"], summary="检查服务是否正常")
def health_check() -> dict[str, str]:
    """Backward-compatible basic health endpoint."""

    return {"status": "ok"}


@app.get("/health/live", tags=["系统"], summary="检查 API 进程是否存活")
def liveness_check() -> dict[str, str]:
    """Report process liveness without contacting external dependencies."""

    return {"status": "alive"}


@app.get(
    "/health/ready",
    response_model=ReadinessResponse,
    tags=["系统"],
    summary="检查完整问答链路是否就绪",
    responses={503: {"description": "一个或多个关键依赖当前不可用"}},
)
def readiness_check(
    response: Response,
    checker: ReadinessChecker = Depends(get_readiness_checker),
) -> ReadinessResponse:
    """Check PostgreSQL, Redis, MinIO, Celery and the local model cache."""

    result = checker.check()
    if result.status != "ready":
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return result


@app.post(
    "/documents",
    response_model=Document,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["文档"],
    summary="上传文档并异步入库",
    description=(
        "接收 TXT、PDF、DOCX、PPTX、XLSX 和常见图片。原始文件保存到 MinIO，"
        "Redis/Celery 在后台执行解析、OCR、切块和向量化；请通过状态接口轮询进度。"
    ),
    responses={
        409: {
            "description": "相同内容的文件已经存在",
            "content": {
                "application/json": {
                    "example": {
                        "detail": {
                            "code": "duplicate_document",
                            "message": "相同内容的文件已经上传，无需重复上传。",
                            "existing_document_id": "已有文档的 UUID",
                        }
                    }
                }
            },
        }
    },
)
async def upload_document(
    file: UploadFile = File(..., description="请选择 TXT、PDF、Office 文档或图片"),
    department: str = Form("general", description="文档归属部门"),
    classification: str = Form("internal", description="public/internal/confidential/restricted"),
    allowed_departments: str = Form("all", description="允许部门，多个值用逗号分隔"),
    allowed_users: str = Form("", description="允许用户，多个用户名用逗号分隔"),
    store: LocalDocumentStore = Depends(get_document_store),
    object_store: ObjectStore = Depends(get_object_store),
    dispatcher: IngestionDispatcher = Depends(get_ingestion_dispatcher),
    _admin: AuthUser = Depends(require_admin),
) -> Document:
    """Validate, persist, and queue one document without blocking on parsing."""

    filename = file.filename or ""
    if classification not in {"public", "internal", "confidential", "restricted"}:
        raise HTTPException(status_code=422, detail="文档密级不合法。")
    department_permissions = [
        item.strip() for item in allowed_departments.split(",") if item.strip()
    ]
    user_permissions = [
        item.strip() for item in allowed_users.split(",") if item.strip()
    ]
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_UPLOADS:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="支持 TXT、PDF、DOCX、PPTX、XLSX、PNG、JPG 和 TIFF 文件。",
        )

    expected_content_type = SUPPORTED_UPLOADS[suffix]
    if file.content_type not in {expected_content_type, "application/octet-stream", None}:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"文件扩展名与 MIME 类型不匹配，应为 {expected_content_type}。",
        )

    content = await file.read(MAX_DOCUMENT_FILE_SIZE + 1)
    await file.close()

    if not content:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="上传文件不能为空。",
        )
    if len(content) > MAX_DOCUMENT_FILE_SIZE:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="上传文件超过了 25 MiB 的大小限制。",
        )

    if suffix == ".txt":
        try:
            content.decode("utf-8")
        except UnicodeDecodeError as error:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="TXT 文件必须使用 UTF-8 编码。",
            ) from error

    document_id = uuid4()
    task_id = f"document:{uuid4()}"
    safe_filename = Path(filename).name
    object_key = f"originals/{document_id}/{safe_filename}"
    document = Document(
        id=document_id,
        filename=safe_filename,
        content_type=expected_content_type,
        size_bytes=len(content),
        sha256=sha256(content).hexdigest(),
        status=DocumentStatus.UPLOADED,
        object_key=object_key,
        ingestion_task_id=task_id,
        created_at=datetime.now(UTC),
        title=Path(safe_filename).stem,
        source_type="upload",
        department=department.strip() or "general",
        allowed_users=user_permissions,
        allowed_departments=department_permissions,
        classification=classification,
    )
    try:
        store.create(document)
    except DuplicateDocumentError as error:
        existing = error.existing_document
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "code": "duplicate_document",
                "message": "相同内容的文件已经上传，无需重复上传。",
                "existing_document_id": str(existing.id),
                "existing_filename": existing.filename,
            },
        ) from error
    try:
        object_store.put(object_key, content, expected_content_type)
        dispatcher.enqueue(document_id, task_id)
    except Exception as error:
        store.update_processing(
            document_id,
            DocumentStatus.FAILED,
            failure_reason=f"异步入库任务提交失败：{error}",
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="文档已登记，但对象存储或任务队列暂时不可用；请检查 MinIO、Redis 和 Celery。",
        ) from error
    return store.get(document_id) or document


@app.get(
    "/documents",
    response_model=list[Document],
    tags=["文档"],
    summary="查看文档列表",
)
def list_documents(
    store: LocalDocumentStore = Depends(get_document_store),
    _admin: AuthUser = Depends(require_admin),
) -> list[Document]:
    """List all locally stored documents."""

    return store.list_all()


@app.get(
    "/documents/{document_id}",
    response_model=Document,
    tags=["文档"],
    summary="查看文档详情",
)
def get_document(
    document_id: UUID,
    store: LocalDocumentStore = Depends(get_document_store),
    _admin: AuthUser = Depends(require_admin),
) -> Document:
    """Return the metadata for one document."""

    document = store.get(document_id)
    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="没有找到这个文档，请检查 document_id。",
        )
    return document


@app.delete(
    "/documents/{document_id}",
    response_model=DeleteDocumentResponse,
    tags=["文档"],
    summary="删除文档",
    description="删除文档元数据、原始 TXT 和已经生成的文本块。此操作不可撤销。",
)
def delete_document(
    document_id: UUID,
    store: LocalDocumentStore = Depends(get_document_store),
    object_store: ObjectStore = Depends(get_object_store),
    _admin: AuthUser = Depends(require_admin),
) -> DeleteDocumentResponse:
    """Delete one document and all of its locally stored artifacts."""

    existing = store.get(document_id)
    if existing is not None and existing.object_key:
        try:
            object_store.delete(existing.object_key)
        except Exception as error:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="MinIO 中的原始文件删除失败，文档元数据尚未删除。",
            ) from error
    document = store.delete(document_id)
    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="没有找到这个文档，可能已经被删除。",
        )
    return DeleteDocumentResponse(
        document_id=document.id,
        filename=document.filename,
        deleted=True,
    )


@app.get(
    "/documents/{document_id}/source",
    tags=["文档"],
    summary="打开原始文档",
    response_class=RedirectResponse,
)
def open_document_source(
    document_id: UUID,
    page: int | None = None,
    store: LocalDocumentStore = Depends(get_document_store),
    object_store: ObjectStore = Depends(get_object_store),
    user: AuthUser = Depends(require_user),
) -> RedirectResponse:
    """Redirect an authorized user to a short-lived MinIO download URL."""

    document = store.get(document_id)
    if document is None or not can_access_document(user, document):
        raise HTTPException(status_code=404, detail="没有找到这个文档。")
    if not document.object_key:
        raise HTTPException(status_code=409, detail="旧版本地文档没有 MinIO 原文链接。")
    url = object_store.presigned_get_url(document.object_key)
    if page is not None and page > 0 and document.content_type == "application/pdf":
        url = f"{url}#page={page}"
    return RedirectResponse(url)


@app.get(
    "/documents/{document_id}/status",
    response_model=DocumentStatusResponse,
    tags=["文档"],
    summary="查看文档处理状态",
)
def get_document_status(
    document_id: UUID,
    store: LocalDocumentStore = Depends(get_document_store),
    _admin: AuthUser = Depends(require_admin),
) -> DocumentStatusResponse:
    """Return only the processing state for one document."""

    document = store.get(document_id)
    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="没有找到这个文档，请检查 document_id。",
        )
    return DocumentStatusResponse(
        document_id=document.id,
        status=document.status,
        failure_reason=document.failure_reason,
        ingestion_task_id=document.ingestion_task_id,
    )


class DocumentContentMissingError(Exception):
    """Raised when metadata exists but the corresponding upload is missing."""


def _load_or_create_chunks(
    document: Document,
    store: LocalDocumentStore,
) -> list[TextChunk]:
    """Load chunks and lazily migrate documents uploaded by the older version."""

    chunks = store.read_chunks(document.id)
    if not chunks:
        if document.object_key:
            reason = "文档已标记为 ready，但检索切块缺失，请重新触发后台入库。"
            store.mark_failed(document.id, reason)
            raise DocumentContentMissingError(reason)
        try:
            content = store.read_content(document.id)
        except FileNotFoundError as error:
            reason = "文档元数据存在，但原始 TXT 文件缺失。请重新上传该文档。"
            store.mark_failed(document.id, reason)
            raise DocumentContentMissingError(reason) from error
        chunks = chunk_text(document.id, content)
        store.save_chunks(document.id, chunks)
        store.update_chunk_count(document.id, len(chunks))
    return chunks


def _load_or_create_embeddings(
    document: Document,
    chunks: list[TextChunk],
    store: LocalDocumentStore,
    provider: EmbeddingProvider,
) -> DocumentEmbeddings:
    """Reuse valid vectors or generate them once and persist the result."""

    cached = store.read_embeddings(document, provider.model_name)
    chunk_ids = [chunk.id for chunk in chunks]
    if cached is not None and cached.chunk_ids == chunk_ids:
        return cached

    vectors = provider.embed_passages([chunk.content for chunk in chunks])
    dimension = len(vectors[0]) if vectors else 0
    embeddings = DocumentEmbeddings(
        document_id=document.id,
        content_sha256=document.sha256,
        model_name=provider.model_name,
        dimension=dimension,
        chunk_ids=chunk_ids,
        vectors=vectors,
    )
    store.save_embeddings(embeddings)
    return embeddings


@app.get(
    "/documents/{document_id}/blocks",
    response_model=list[DocumentBlock],
    tags=["文档"],
    summary="查看统一解析内容块",
)
def get_document_blocks(
    document_id: UUID,
    store: LocalDocumentStore = Depends(get_document_store),
    _admin: AuthUser = Depends(require_admin),
) -> list[DocumentBlock]:
    document = store.get(document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="没有找到这个文档。")
    return store.read_blocks(document_id)


@app.get(
    "/documents/{document_id}/chunks",
    response_model=list[TextChunk],
    tags=["文档"],
    summary="查看文档切块",
    description="返回文档被切分后的正文，以及每个文本块在原文中的字符位置。",
)
def get_document_chunks(
    document_id: UUID,
    store: LocalDocumentStore = Depends(get_document_store),
    _admin: AuthUser = Depends(require_admin),
) -> list[TextChunk]:
    """Expose searchable chunks for learning, inspection, and debugging."""

    document = store.get(document_id)
    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="没有找到这个文档，请检查 document_id。",
        )
    if document.status != DocumentStatus.READY:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"文档当前为 {document.status.value}，尚不能读取检索切块。",
        )
    try:
        return _load_or_create_chunks(document, store)
    except DocumentContentMissingError as error:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(error),
        ) from error


@app.post(
    "/query",
    response_model=QueryResponse,
    tags=["检索"],
    summary="在企业知识库中查询",
    description=(
        "在当前用户有权访问且仍有效的文档中检索，返回原始排名、经过置信度门控的 "
        "C1、C2 上下文，以及关闭大模型时可展示的抽取式答案。"
        "mode=keyword 使用关键词检索，"
        "mode=vector 使用本地中文模型进行语义检索，mode=hybrid 使用 RRF 融合；"
        "rerank=true 时使用交叉编码器重排序并动态截断低相关证据。"
    ),
)
def query_documents(
    request: QueryRequest,
    store: LocalDocumentStore = Depends(get_document_store),
    provider: EmbeddingProvider = Depends(get_embedding_provider),
    reranker: RerankerProvider = Depends(get_reranker_provider),
    _user: AuthUser = Depends(require_user),
) -> QueryResponse:
    """Retrieve evidence and assemble compact citation-aware LLM context."""

    documents_and_chunks = []
    warnings: list[QueryWarning] = []
    searched_hashes: set[str] = set()
    for document in store.list_all():
        if not can_access_document(_user, document):
            continue
        if not document.is_current:
            continue
        if document.status != DocumentStatus.READY:
            warnings.append(
                QueryWarning(
                    document_id=document.id,
                    filename=document.filename,
                    message=document.failure_reason or f"文档当前为 {document.status.value}，尚未完成入库。",
                )
            )
            continue
        if document.sha256 in searched_hashes:
            warnings.append(
                QueryWarning(
                    document_id=document.id,
                    filename=document.filename,
                    message="存在内容相同的较新文档，本次检索已跳过这个历史重复记录。",
                )
            )
            continue
        try:
            chunks = _load_or_create_chunks(document, store)
        except DocumentContentMissingError as error:
            warnings.append(
                QueryWarning(
                    document_id=document.id,
                    filename=document.filename,
                    message=str(error),
                )
            )
            continue
        searched_hashes.add(document.sha256)
        documents_and_chunks.append((document, chunks))

    context_candidate_count = max(request.top_k, RERANK_CANDIDATE_COUNT)
    candidate_k = max(
        50 if request.mode == "hybrid" else request.top_k,
        context_candidate_count,
    )
    keyword_results = search_chunks(
        request.query,
        documents_and_chunks,
        candidate_k,
    )

    vector_results: list[SearchResult] = []
    vector_scores_by_chunk_id: dict[str, float] = {}
    vectors_by_chunk_id: dict[str, list[float]] = {}
    if request.mode in {"vector", "hybrid"}:
        try:
            indexed_documents = []
            for document, chunks in documents_and_chunks:
                embeddings = _load_or_create_embeddings(
                    document,
                    chunks,
                    store,
                    provider,
                )
                indexed_documents.append((document, chunks, embeddings.vectors))
                vectors_by_chunk_id.update(
                    zip(embeddings.chunk_ids, embeddings.vectors, strict=True)
                )
            query_vector = provider.embed_query(request.query) if indexed_documents else []
            vector_results = search_vectors(
                query_vector,
                indexed_documents,
                candidate_k,
            )
            vector_scores_by_chunk_id = {
                result.chunk_id: result.score for result in vector_results
            }
        except Exception as error:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=(
                    "本地语义模型暂时无法使用。首次使用需要下载模型，请检查网络后重试。"
                ),
            ) from error

    if request.mode == "keyword":
        ranked_candidates = keyword_results
        embedding_model = None
    elif request.mode == "vector":
        ranked_candidates = vector_results
        embedding_model = provider.model_name
    else:
        ranked_candidates = reciprocal_rank_fusion(
            keyword_results,
            vector_results,
            context_candidate_count,
            rrf_k=request.rrf_k,
            keyword_weight=request.keyword_weight,
            vector_weight=request.vector_weight,
        )
        embedding_model = provider.model_name

    reranker_model = None
    if request.rerank and ranked_candidates:
        try:
            ranked_candidates = rerank_results(
                request.query,
                ranked_candidates[:RERANK_CANDIDATE_COUNT],
                reranker,
                RERANK_CANDIDATE_COUNT,
            )
            reranker_model = reranker.model_name
        except Exception as error:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=(
                    "本地重排序模型暂时无法使用。首次使用需要下载约 1 GB 模型，"
                    "请检查网络和磁盘空间后重试。"
                ),
            ) from error

    results = ranked_candidates[: request.top_k]
    relevant_candidates = filter_context_candidates(
        ranked_candidates,
        vector_scores_by_chunk_id,
    )
    relevant_candidates = select_context_candidates(
        relevant_candidates,
        mode=request.mode,
        reranked=reranker_model is not None,
        requested_limit=request.context_top_k,
    )
    context_candidates = (
        deduplicate_semantic_results(relevant_candidates, vectors_by_chunk_id)
        if vectors_by_chunk_id
        else relevant_candidates
    )
    contexts = assemble_contexts(
        context_candidates,
        max_contexts=request.context_top_k,
        token_budget=request.context_token_budget,
        max_contexts_per_document=min(request.max_contexts_per_document, 1),
    )

    context_text = format_contexts_for_llm(contexts)
    return QueryResponse(
        query=request.query,
        mode=request.mode,
        embedding_model=embedding_model,
        reranker_model=reranker_model,
        results=results,
        contexts=contexts,
        context_token_count=estimate_tokens(context_text),
        context_text=context_text,
        extractive_answer=build_extractive_answer(request.query, contexts),
        warnings=warnings,
    )


@app.post(
    "/answer",
    response_model=AnswerResponse,
    tags=["问答"],
    summary="检索知识库并生成带引用的答案",
    description=(
        "先执行与 /query 相同的本地检索和上下文组装，再把问题与 C1、C2 证据发送给 "
        "DeepSeek。后端会校验模型返回的每个引用编号，证据不足时明确拒答。"
    ),
    responses={
        502: {"description": "DeepSeek 服务异常或模型答案未通过引用校验"},
        503: {"description": "尚未配置有效 API Key"},
    },
)
def answer_question(
    request: QueryRequest,
    store: LocalDocumentStore = Depends(get_document_store),
    provider: EmbeddingProvider = Depends(get_embedding_provider),
    reranker: RerankerProvider = Depends(get_reranker_provider),
    llm: LLMProvider = Depends(get_llm_provider),
    user: AuthUser = Depends(require_user),
) -> AnswerResponse:
    """Retrieve local evidence, call DeepSeek, and validate all citations."""

    intent = classify_intent(request.query)
    if intent == "identity":
        retrieval = _empty_query_response(request)
        return AnswerResponse(
            answer=(
                "我是企业知识库助手。我会优先检索你有权限访问的资料，"
                "并用 DeepSeek 组织带引用的回答。"
            ),
            claims=[],
            insufficient_evidence=False,
            model=None,
            retrieval=retrieval,
            intent="identity",
            answer_source="system",
        )
    if intent == "realtime":
        retrieval = _empty_query_response(request)
        return AnswerResponse(
            answer="当前项目还没有接入实时网络搜索，因此无法可靠提供最新新闻、天气或价格。",
            claims=[],
            insufficient_evidence=True,
            model=None,
            retrieval=retrieval,
            intent="realtime",
            answer_source="system",
        )

    rewritten_query = None
    retrieval_request = request
    if should_rewrite_query(request.query, request.conversation_history):
        history_text = "\n".join(
            f"{turn.role}: {turn.content}" for turn in request.conversation_history
        )
        try:
            rewritten_query = llm.rewrite_query(request.query, history_text)
            retrieval_request = request.model_copy(
                update={"query": rewritten_query, "conversation_history": []}
            )
        except (LLMConfigurationError, LLMServiceError):
            rewritten_query = None

    retrieval = query_documents(retrieval_request, store, provider, reranker, user)
    if not retrieval.contexts:
        if request.answer_mode == "knowledge_first" and not is_high_risk_query(request.query):
            try:
                general_answer = llm.generate_general(request.query)
            except LLMConfigurationError as error:
                raise HTTPException(status_code=503, detail=str(error)) from error
            except LLMServiceError as error:
                raise HTTPException(status_code=502, detail=str(error)) from error
            return AnswerResponse(
                answer=general_answer,
                claims=[],
                insufficient_evidence=False,
                model=llm.model_name,
                retrieval=_without_enterprise_evidence(retrieval),
                intent="general",
                answer_source="model_general",
                rewritten_query=rewritten_query,
            )
        return AnswerResponse(
            answer="根据当前知识库证据，暂时无法回答这个问题。",
            claims=[],
            insufficient_evidence=True,
            model=None,
            retrieval=retrieval,
            intent="knowledge",
            answer_source="none",
            rewritten_query=rewritten_query,
        )

    try:
        generated = llm.generate(rewritten_query or request.query, retrieval.context_text)
        validate_citations(
            generated,
            {context.citation_id for context in retrieval.contexts},
        )
    except LLMConfigurationError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(error),
        ) from error
    except LLMServiceError as error:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(error),
        ) from error

    claims = [
        AnswerClaim(text=claim.text, citation_ids=claim.citation_ids)
        for claim in generated.claims
    ]
    if (
        generated.insufficient_evidence
        and request.answer_mode == "knowledge_first"
        and not is_high_risk_query(request.query)
    ):
        try:
            general_answer = llm.generate_general(request.query)
        except LLMConfigurationError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        except LLMServiceError as error:
            raise HTTPException(status_code=502, detail=str(error)) from error
        return AnswerResponse(
            answer=general_answer,
            claims=[],
            insufficient_evidence=False,
            model=llm.model_name,
            retrieval=_without_enterprise_evidence(retrieval),
            intent="general",
            answer_source="model_general",
            rewritten_query=rewritten_query,
        )
    if generated.insufficient_evidence:
        answer = "根据当前知识库证据，暂时无法回答这个问题。"
    else:
        answer = "\n".join(
            f"{claim.text} "
            + " ".join(f"[{citation_id}]" for citation_id in claim.citation_ids)
            for claim in claims
        )

    return AnswerResponse(
        answer=answer,
        claims=claims,
        insufficient_evidence=generated.insufficient_evidence,
        model=llm.model_name,
        retrieval=retrieval,
        intent="knowledge",
        answer_source="knowledge_base",
        rewritten_query=rewritten_query,
    )


def _empty_query_response(request: QueryRequest) -> QueryResponse:
    return QueryResponse(
        query=request.query,
        mode=request.mode,
        embedding_model=None,
        reranker_model=None,
        results=[],
        contexts=[],
        context_token_count=0,
        context_text="",
        warnings=[],
    )


def _without_enterprise_evidence(retrieval: QueryResponse) -> QueryResponse:
    """Remove irrelevant retrieval traces from a model-general answer."""

    return retrieval.model_copy(
        update={
            "results": [],
            "contexts": [],
            "context_token_count": 0,
            "context_text": "",
            "extractive_answer": None,
        }
    )

