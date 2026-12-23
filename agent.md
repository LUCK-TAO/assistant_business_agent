一、最终系统目标
用户登录后，只能搜索自己有权限访问的文档。系统对 PDF、Word、PPT、Excel 等资料进行解析、切块和索引，通过“关键词检索 + 向量检索 + 重排”寻找证据，再让大模型基于证据回答并提供可点击引用。
文档上传
   ↓
对象存储 MinIO
   ↓
异步解析/OCR → 结构化文档 → 分块
   ↓
关键词索引 + 向量索引
   ↓
用户提问
   ↓
身份和权限过滤
   ↓
关键词召回 + 向量召回
   ↓
RRF 融合 → Cross Encoder 重排
   ↓
上下文组装 → LLM 生成
   ↓
引用校验 → 返回答案、页码和原文位置
二、推荐技术栈
模块	技术
前端	React/Next.js + TypeScript
后端	Python + FastAPI + SQLAlchemy
异步任务	Celery + Redis
关系数据库	PostgreSQL
向量检索	pgvector
文件存储	MinIO
文档解析	Docling
OCR	PaddleOCR 或 Tesseract
中文分词	jieba，后期可换 OpenSearch
Embedding	BAAI/bge-m3
Reranker	BAAI/bge-reranker-v2-m3
大模型	封装统一 Provider，可接云模型或本地模型
认证	JWT；增强版使用 Keycloak/OIDC
链路追踪	OpenTelemetry
指标	Prometheus + Grafana
部署	Docker Compose，后期扩展 Kubernetes
测试	pytest + Locust/k6


Docling 能把 PDF、DOCX、PPTX、XLSX、HTML、图片等格式统一解析，并保留标题、表格、页码、边界框等来源信息，适合后续实现精确引用。Docling 格式说明
pgvector 支持精确向量检索、HNSW/IVFFlat 近似检索，并明确建议与 PostgreSQL 全文搜索、RRF、Cross Encoder 结合实现混合检索。pgvector 官方仓库
对于中文资料，可先采用 bge-m3 + bge-reranker-v2-m3。BGE-M3 支持中文、多语言和长文本，其模型卡也推荐“混合检索 + 重排”流程。BGE-M3、BGE Reranker
三、项目目录结构
enterprise-knowledge-assistant/
├─ apps/
│  ├─ api/                    # FastAPI
│  ├─ worker/                 # 文档解析和索引任务
│  └─ web/                    # Next.js
├─ src/
│  ├─ auth/                   # 登录、JWT、权限
│  ├─ documents/              # 上传、版本、元数据
│  ├─ ingestion/              # 解析、OCR、清洗
│  ├─ chunking/               # 结构化切块
│  ├─ embeddings/             # Embedding Provider
│  ├─ retrieval/              # 稀疏、稠密、RRF、重排
│  ├─ generation/             # LLM Provider、Prompt
│  ├─ citations/              # 引用生成与验证
│  ├─ evaluation/             # 离线评测
│  └─ observability/          # 指标、日志、Trace
├─ migrations/
├─ tests/
│  ├─ unit/
│  ├─ integration/
│  ├─ security/
│  └─ evaluation/
├─ datasets/
│  ├─ sample_documents/
│  └─ eval_cases/
├─ deploy/
│  ├─ docker-compose.yml
│  ├─ prometheus.yml
│  ├─ otel-collector.yml
│  └─ grafana/
├─ scripts/
├─ docs/
│  ├─ architecture.md
│  ├─ threat-model.md
│  └─ evaluation-report.md
├─ .env.example
└─ README.md
四、数据库设计
至少需要以下表。
1. 用户和组织
organizations
departments
users
user_departments
用户可以属于多个部门。
2. 文档
documents
- id
- organization_id
- owner_id
- title
- mime_type
- current_version
- status
- created_at

document_versions
- id
- document_id
- version
- object_key
- sha256
- parser_version
- created_at
用 SHA-256 做文件去重。文档发生更新时创建新版本，不覆盖旧版本。
3. 权限
document_acl
- id
- document_id
- principal_type   # user / department
- principal_id
- permission       # viewer / editor / owner
首版先实现：
- 用户私有
- 部门可见
- 指定用户共享
- 全组织可见
不要一开始实现复杂的继承、显式拒绝和嵌套用户组。
4. 文档块
chunks
- id
- document_id
- document_version_id
- parent_chunk_id
- content
- lexical_text
- embedding
- heading_path
- page_start
- page_end
- source_locator       # bbox、单元格、幻灯片等 JSON
- char_start
- char_end
- token_count
- content_hash
索引：
CREATE INDEX chunks_embedding_hnsw
ON chunks USING hnsw (embedding vector_cosine_ops);

CREATE INDEX chunks_lexical_gin
ON chunks USING gin (to_tsvector('simple', lexical_text));
中文全文检索不能直接照搬英文配置。MVP 可以先用 jieba 将文本切成空格分隔的词，再写入 lexical_text；规模增大后再迁移到 OpenSearch。
5. 查询与评测
query_logs
retrieval_results
answer_citations
user_feedback
eval_cases
eval_runs
eval_results
查询日志至少记录：
- 检索配置版本
- Prompt 版本
- Embedding/Reranker/LLM 模型版本
- 各阶段耗时
- 输入和输出 Token
- 估算成本
- 检索到的 chunk ID
- 最终引用 ID
- 是否命中缓存
- 是否触发降级
五、第一阶段：搭建最小骨架
先不要写 Agent。第一周只搭基础设施：
FastAPI
PostgreSQL + pgvector
Redis
Celery Worker
MinIO
Alembic
Docker Compose
实现基础 API：
POST   /auth/login
GET    /users/me

POST   /documents
GET    /documents
GET    /documents/{id}
DELETE /documents/{id}
GET    /documents/{id}/status
POST   /documents/{id}/permissions

POST   /query
GET    /queries/{id}
POST   /queries/{id}/feedback
上传接口不要直接在 HTTP 请求中解析文件。正确流程是：
1. 验证文件大小、MIME 和扩展名。
2. 计算 SHA-256。
3. 保存到 MinIO。
4. 写入文档和任务记录。
5. 将解析任务放入队列。
6. 立即返回 document_id 和 job_id。
7. Worker 后台解析。
8. 前端轮询或通过 SSE/WebSocket 获取进度。
验收标准：
- 一条命令启动全部服务。
- 上传失败可以重试。
- 相同任务重复消费不会产生重复索引。
- 文档状态包含 uploaded/parsing/indexing/ready/failed。
六、第二阶段：多格式文档解析
统一定义中间结构：
class DocumentBlock:
    block_id: str
    block_type: str       # title/paragraph/table/list/code/image
    text: str
    heading_path: list[str]
    page_number: int | None
    bbox: list[float] | None
    sheet_name: str | None
    cell_range: str | None
    slide_number: int | None
不同文件的引用方式不同：
- PDF：页码 + bounding box。
- Word：标题路径 + 段落索引；最好额外生成 PDF 预览。
- PPT：幻灯片编号 + 元素位置。
- Excel：工作表 + 单元格范围。
- HTML/Markdown：标题路径 +字符范围。
- 扫描 PDF：OCR 页码 + bounding box。
解析时完成：
- 去除重复页眉页脚
- 修复断行和连字符
- 保留标题层级
- 表格转为 Markdown，同时保留单元格结构
- 保存原始页码
- 保存解析器和版本
- 标记 OCR 置信度
- 对失败页面单独记录，不要让整个文档静默失败
验收数据至少包含：
- 普通 PDF
- 扫描 PDF
- 带表格的 Word
- 带图表的 PPT
- 多 Sheet Excel
- 中英文混合文档
- 目录、页眉页脚复杂的文档
七、第三阶段：结构化切块
不要简单地每 500 字切一次。建议采用“父子块”结构。
子块
用于检索：
- 约 300–500 tokens
- 重叠 50–80 tokens
- 不跨越一级/二级标题
- 表格尽量整体保留
- 带上标题路径
父块
用于给大模型阅读：
- 约 800–1500 tokens
- 包含完整小节
- 子块命中后返回父块或相邻块
每个子块真正用于 Embedding 的文本可以是：
文档：员工差旅管理制度
章节：第三章 > 住宿标准
正文：一线城市住宿费用上限为……
标题和文档名能显著增加短段落的可检索性。
需要测试：
- 同一段内容不会被意外切断。
- 一个表格不会变成无法理解的零散单元格。
- 文档更新后旧块被正确失效。
- 相同内容不会重复生成 Embedding。
八、第四阶段：先建立向量检索基线
第一版只做向量检索：
问题 → Embedding → pgvector Top 20 → 取 Top 5 → LLM
SQL 思路：
SELECT id, document_id, content,
       1 - (embedding <=> :query_embedding) AS similarity
FROM chunks
WHERE organization_id = :organization_id
  AND document_id IN (:authorized_document_ids)
ORDER BY embedding <=> :query_embedding
LIMIT 20;
关键原则：
权限过滤必须在数据库检索阶段执行，不能先召回所有文档，再在应用层过滤。

否则即使最终答案隐藏了，未授权内容也可能进入日志、缓存、重排模型或大模型上下文。
建立基线后立刻运行评测，得到真实的 Recall@5。后续所有优化都必须与这个版本比较。
九、第五阶段：混合检索和重排
完整流程：
                      ┌─ 向量检索 Top 50 ─┐
用户问题 → 查询规范化 ┤                    ├→ RRF → Top 30
                      └─ 关键词检索 Top 50 ┘
                                              ↓
                                        Reranker
                                              ↓
                                           Top 8
                                              ↓
                                      上下文组装
1. 关键词检索
适合处理：
- 产品型号
- 人名
- 错误码
- 合同编号
- 精确政策名称
- 数字和缩写
2. 向量检索
适合处理：
- 同义表达
- 自然语言问题
- 语义相近但词汇不同的内容
3. RRF 融合
不要直接把全文分数和余弦相似度相加，因为两者量纲不同。可以使用：
RRF(d) = Σ weight_i / (60 + rank_i(d))
初始参数：
dense_weight  = 1.0
sparse_weight = 1.0
dense_top_k   = 50
sparse_top_k  = 50
fused_top_k   = 30
4. Cross Encoder 重排
将问题和每个候选段落成对输入 Reranker：
pairs = [(query, chunk.content) for chunk in candidates]
scores = reranker.compute_score(pairs)
取 Top 8，再做两项限制：
- 单个文档最多进入 3–4 个上下文块。
- 高度重复的相邻块合并或去重。
5. 推荐实验顺序
不要一次打开所有功能。逐项实验：
实验	检索方式
A	向量 Top 5
B	向量 + 结构化切块
C	关键词 + 向量 + RRF
D	C + Reranker
E	D + 查询改写
F	E + 父子块和上下文压缩


只有这样才能诚实地写出“哪项优化带来了多少提升”。
十、第六阶段：答案引用和证据定位
传给大模型的上下文要带不可伪造的引用编号：
[C1]
document_id: d_123
chunk_id: c_456
title: 员工差旅管理制度
page: 8
text: 一线城市住宿费用上限为每晚……
要求模型输出结构化 JSON：
{
  "answer": "一线城市住宿费用上限为每晚 600 元。",
  "claims": [
    {
      "text": "一线城市住宿费用上限为每晚 600 元。",
      "citation_ids": ["C1"]
    }
  ],
  "insufficient_evidence": false
}
服务端必须再次校验：
- 引用 ID 是否属于本次上下文。
- 引用块是否仍对当前用户可见。
- 引用文本是否来自正确文档版本。
- 引用是否支持对应结论。
- 模型不能自行生成文件 URL。
前端点击引用时：
1. 请求引用详情。
2. 后端重新检查权限。
3. 返回短期有效的文件预览 URL。
4. 跳转至页码。
5. 根据 bbox 高亮原文。
对于没有足够证据的问题，输出：
根据当前可访问的知识库，无法找到足够证据回答该问题。
“拒绝回答”本身是需要评测的能力。
十一、第七阶段：权限隔离
建议同时实现两层权限。
应用层过滤
查询前计算用户拥有的主体：
user:{user_id}
department:{department_id_1}
department:{department_id_2}
organization:{organization_id}
检索 SQL 必须与 document_acl 联表。
数据库 RLS
对关键表启用 PostgreSQL Row-Level Security。RLS 能按用户限制哪些行可查询或修改；启用后若没有适用策略，默认拒绝访问。PostgreSQL RLS 文档
连接建立事务后设置：
SET LOCAL app.user_id = '...';
SET LOCAL app.organization_id = '...';
策略再读取这些值判断权限。应用连接账户不能使用表所有者或拥有绕过 RLS 的权限。
必须写安全测试：
用户 A 上传 A-secret.pdf
用户 B 上传 B-secret.pdf

用户 A：
- 可以搜索 A 文档
- 不能列出 B 文档
- 使用 B 文档中的精确句子搜索也不能命中
- 不能通过引用接口访问 B
- 不能通过猜测 MinIO 路径下载 B

管理员：
- 按组织策略决定是否可以访问
缓存键必须包含：
tenant_id + user_acl_hash + query_hash + retrieval_version
否则可能出现用户 B 命中了用户 A 的缓存答案。
十二、第八阶段：建立问答评测集
准备约 150 条问题：
类型	数量
单文档事实题	40
精确术语、编号、数字	25
跨段落问题	20
跨文档问题	15
表格问题	15
无答案问题	15
权限隔离问题	20


每条样本保存：
{
  "question": "一线城市住宿标准是多少？",
  "reference_answer": "每晚不超过600元。",
  "relevant_document_ids": ["d1"],
  "relevant_chunk_ids": ["c12"],
  "allowed_user_id": "u1",
  "question_type": "numeric",
  "must_abstain": false
}
检索指标
Hit@K
Recall@K
MRR
nDCG@10
其中：
Recall@K =
Top K 中找到的相关块数量 / 所有标注相关块数量
答案指标
- Answer correctness
- Faithfulness
- Answer relevance
- Citation precision
- Citation coverage
- 无答案问题拒答率
- 越权泄露率
Ragas 提供 Context Precision、Context Recall 和 Faithfulness 等指标，可以辅助自动评测，但最好对至少 20% 样本进行人工复核。Ragas 指标说明
不要直接把 LLM Judge 分数当绝对真值。固定评审模型和 Prompt，保留原始评分理由，并对版本做盲测比较。
防止伪造简历数据
假设真实实验得到：
版本	Recall@5	MRR	Faithfulness
Dense baseline	71.2%	0.68	82.5%
+ 结构化切块	77.4%	0.73	85.1%
+ Hybrid RRF	84.6%	0.81	87.2%
+ Reranker	89.1%	0.86	91.0%


那么才能写：
在150条人工标注企业问答集上，将Recall@5从71.2%提升至89.1%。
一定要注明数据集大小和评价条件。
十三、第九阶段：延迟、成本与缓存
每次请求分别记录：
query_rewrite_ms
embedding_ms
dense_retrieval_ms
sparse_retrieval_ms
rerank_ms
context_build_ms
llm_first_token_ms
llm_total_ms
end_to_end_ms
报告：
- P50
- P95
- P99
- 平均值
- 错误率
Prometheus 的 Histogram 适合统计可聚合的请求延迟分布和分位数。Prometheus Histogram 文档
成本公式
query_cost =
  query_embedding_cost
  + reranker_compute_cost
  + input_tokens × input_price
  + output_tokens × output_price
缓存顺序
先实现安全、容易解释的缓存：
1. 文档内容哈希缓存
2. Embedding 缓存
3. 查询 Embedding 缓存
4. Reranker 结果缓存
5. 最后才做答案缓存
降低成本的方法：
- 合并重复上下文
- 限制每篇文档的候选块数量
- 根据 Token 预算组装上下文
- 对历史对话进行摘要
- 简单问题使用较小模型
- 无检索结果时不调用生成模型
- 流式返回，改善体感延迟
比较优化前后相同评测集的总成本，才能得到真实的“成本降低 32%”。
十四、第十阶段：模型失败降级
设计明确的降级链：
Reranker 超时
→ 使用 RRF 排名

Embedding 服务失败
→ 只使用关键词检索

主 LLM 429/5xx
→ 指数退避重试
→ 切换备用模型

全部 LLM 不可用
→ 返回检索摘要和原文引用，不生成答案

证据不足
→ 明确拒答

解析器失败
→ 标记 needs_review，禁止进入索引
还需要：
- 超时限制
- 熔断器
- 最大重试次数
- 幂等任务 ID
- Dead Letter Queue
- 服务健康检查
- 降级次数指标
权限服务或数据库异常时应当“拒绝访问”，不能为了可用性绕过权限。
十五、第十一阶段：监控
OpenTelemetry 可以自动采集 FastAPI 请求 Trace，也能通过 Hook 添加自定义阶段信息；注意清洗 Cookie、Authorization 和用户隐私字段。OpenTelemetry FastAPI 文档
建议监控：
rag_query_total
rag_query_errors_total
rag_end_to_end_duration_seconds
rag_retrieval_duration_seconds
rag_rerank_duration_seconds
rag_generation_duration_seconds
rag_input_tokens_total
rag_output_tokens_total
rag_estimated_cost_total
rag_cache_hit_total
rag_fallback_total
rag_no_answer_total
ingestion_queue_depth
ingestion_failures_total
不要把 user_id、document_id 直接用作 Prometheus Label，会产生高基数问题。它们可以进入脱敏日志或 Trace。
Grafana 至少做四个面板：
- 请求量、错误率、P95 延迟
- 各阶段耗时
- Token 和成本
- 解析队列与失败任务
十六、测试体系
单元测试
- 不同格式解析
- 标题感知切块
- RRF 计算
- Token 预算
- 引用 ID 校验
- 成本计算
- 权限规则
集成测试
上传 → MinIO → Worker → 解析 → 切块 → Embedding
→ 数据库索引 → 查询 → 重排 → 回答 → 引用
安全测试
- 跨组织访问
- 跨部门访问
- 猜测文档 ID
- 猜测引用 ID
- Prompt injection
- 恶意文件
- 超大压缩包
- 文件伪造 MIME
- 缓存越权
- 日志敏感信息泄漏
性能测试
建议准备：
- 1,000–10,000 份文档
- 10 万以上 Chunk
- 10、30、50 个并发用户
- 冷缓存和热缓存两种场景
报告查询 P95、索引吞吐量、CPU、内存和数据库连接数。
十七、10 周实施安排
第 1 周：基础设施
- FastAPI、PostgreSQL、Redis、Celery、MinIO
- Docker Compose
- 数据库迁移
- 登录和上传 API
第 2 周：文档解析
- PDF、DOCX、PPTX、XLSX
- OCR
- 统一文档结构
- 解析状态和失败重试
第 3 周：切块和索引
- 标题感知切块
- 父子块
- Embedding
- pgvector HNSW
第 4 周：基础 RAG
- 向量召回
- 上下文组装
- LLM Provider
- 流式回答
- 建立第一版评测基线
第 5 周：混合检索
- 中文关键词索引
- RRF
- Reranker
- 去重与多样性控制
第 6 周：引用系统
- 结构化答案
- 页码和 bbox
- PDF 高亮
- 引用有效性检查
第 7 周：权限
- 用户和部门
- ACL
- PostgreSQL RLS
- 安全测试
- 审计日志
第 8 周：评测和优化
- 150 条评测集
- Recall@K、MRR、正确率
- 消融实验
- Prompt 和检索参数版本化
第 9 周：监控和降级
- OpenTelemetry
- Prometheus、Grafana
- 成本统计
- 缓存
- 熔断、重试和降级
第 10 周：求职交付
- 完整 README
- 架构图
- API 文档
- 评测报告
- 压测报告
- 威胁模型
- 演示视频
- 一键部署
十八、Git 提交安排
可以按可验证里程碑提交：
feat: 搭建文档上传和异步任务基础设施
feat: 实现多格式文档解析和统一数据模型
feat: 实现结构化切块和向量索引
feat: 实现基础RAG问答链路
feat: 增加混合检索和重排
feat: 增加答案引用和原文定位
feat: 实现用户部门ACL和数据库RLS
test: 建立RAG离线评测集和消融实验
feat: 增加监控缓存和模型降级
docs: 完善部署文档和性能评测报告
十九、最终简历表述模板
完成真实评测后，可以写成：
设计并实现企业级知识助手，支持PDF、Word、PPT、Excel及扫描文档的
异步解析、结构化切块、版本管理和原文定位。

构建关键词与向量混合召回、RRF融合及Cross Encoder重排链路，
在150条人工标注问答集上将Recall@5从X%提升至Y%。

实现组织、部门、用户和文档级ACL，并通过PostgreSQL RLS实现数据库层
权限隔离，安全测试中跨租户文档泄露率为0。

基于OpenTelemetry、Prometheus和Grafana监控检索、重排和生成链路，
通过Embedding缓存、上下文压缩和模型路由将单次问答成本降低X%，
P95延迟从X秒降至Y秒。

设计关键词检索、备用模型和原文摘要三级降级机制，提高模型服务异常时
的系统可用性。
最重要的实施原则是：**第四周先得到一个可测量的向量检索基线，后续每项改进都跑同一套评测集。**这样最后得到的指标、实验报告和简历描述才可信。