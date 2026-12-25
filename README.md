# Enterprise Knowledge Assistant

这是一个循序渐进实现的企业知识库问答项目。最终目标是让用户上传文档，
在权限范围内检索内容，并让大模型根据检索证据回答且提供原文引用。

## 当前里程碑 · 可调用工具的企业 Agent

在 [聊天页](http://127.0.0.1:8000/ui) 勾选 **Agent 任务**。普通问答仍走原有接口。
Agent 会把问题、上一轮任务摘要信息（问题和回答）和所调工具的结果发给配置的 DeepSeek 服务。
企业资料须确认允许发送给该服务后再使用。账号有阅读权限并不代表允许外发。

### 体验步骤

1. 先在新对话输入「请调用计算器算 720 减 650，再将差额乘 3」。查看两步计算及最终结果 210。
2. 对允许外发的模拟资料，可以试「查北京住宿费上限。每晚 720 元住 3 晚，用计算器算实际总价、额度和超标额，说明审批要求，生成带引用的差旅报告草稿。」
3. 点击引用检查是否来自差旅制度 v2。按每晚 650 元计算，实际 2160 元，额度 1950 元，超标 210 元。制度要求部门负责人和财务负责人共同审批。
4. 确认定稿后可以下载 TXT，也可以拒绝草稿。这里确认的是报告文字，不会发起真实报销或审批。再问「如果改为 4 晚呢」，观察是否重新检索并计算。

### 技术选择

- DeepSeek Function Calling 让模型提出结构化工具请求。服务器用 Pydantic 检查参数并限制五种工具，模型不能自行指定账号或执行任意命令。
- LangGraph 将模型决策和工具执行连成循环。每次读到结果后再决定下一步，最多调用 8 次。检索沿用权限过滤、混合检索和可选重排。模型服务短暂失败会重试一次，检索模型不可用时尝试关键词检索。
- search_knowledge 查制度，read_document 按本轮证据编号读同文档分块，get_user_info 取当前角色和部门，calculator 通过进程内 MCP 使用 Decimal 计算，create_report 生成待确认草稿。MCP 计算器无需单独启动服务。
- PostgreSQL 自动创建 agent_runs 表。任务完成后保存问题、回答或草稿、执行摘要、证据和权限信息。刷新后按任务 ID 重新校验账号、部门、来源版本和访问权。仅接续相邻已完成或已确认的 Agent 任务。清空浏览器对话不会删除服务器任务，拒绝的草稿仍在库中。
- POST /agent/runs 执行任务，GET /agent/runs/{uid} 查看，POST /agent/runs/{uid}/decision 传入 {"approve":true} 或 {"approve":false}。同一草稿只能处理一次。
- 运行 `.venv\Scripts\python.exe -m pytest tests/test_agent.py -q` 验证工具链与权限。测试使用模拟模型响应，真实执行检索逻辑和 MCP 调用，不评定线上模型准确率。需本地 PostgreSQL 可连接。

当前使用同步 HTTP 请求，结束后一次性显示步骤，执行中断不会自动续跑。引用校验只检查编号是否存在，报告内容仍需人工核对。

## 多格式文档解析与异步入库

目前已在权限感知问答基线上加入 MinIO 原文存储、Docling 多格式解析、OCR 和
Redis + Celery 异步入库，同时保留关键词、语义向量、RRF 与重排序闭环：

- `GET /`：项目入口信息。
- `GET /health`：健康检查。
- `GET /docs`：FastAPI 自动生成的交互式接口文档。
- `POST /documents`：上传最大 25 MiB 的 TXT、PDF、DOCX、PPTX、XLSX 或图片，
  立即返回 `202 Accepted`，后台继续处理。
- `GET /documents`：查询文档列表。
- `GET /documents/{document_id}`：查询文档元数据。
- `DELETE /documents/{document_id}`：删除原文、切块和元数据。
- `GET /documents/{document_id}/status`：查询处理状态。
- `GET /documents/{document_id}/blocks`：查看标题、段落、表格及其来源位置。
- `GET /documents/{document_id}/chunks`：查看段落切块及原文字符位置。
- `GET /documents/{document_id}/source`：在权限检查后跳转到 10 分钟有效的 MinIO
  原文链接；PDF 引用会附带页码片段。
- `POST /query`：通过 `keyword`、`vector` 或 `hybrid` 模式检索文本证据，
  可用 `rerank=true` 精细重排前 20 个候选，并生成带 `C1`、`C2` 编号的
  去重上下文。
- `POST /answer`：先执行同样的本地检索，再调用 DeepSeek 生成回答；每条结论
  都带 `C1`、`C2` 引用，后端会拒绝模型编造的证据编号。

查询响应同时保留两层结果：`results` 是原始检索排名，方便调试算法；
`contexts` 是准备交给大模型的证据。上下文会合并同一文档的重叠或相邻切片、
过滤完全相同或高度相似的内容、限制每篇文档最多 1 个上下文，并遵守估算
Token 预算。`context_text` 是已经按 `[C1]` 格式渲染的完整上下文文本。

启用重排序后，系统不会机械地取前 5 条，而是执行置信度门控：剔除低于重排
分数下限或与 Top1 差距过大的候选，动态保留最多 3 条；当 Top1 高置信且明显
领先 Top2 时，只保留 Top1。当前 `BAAI/bge-reranker-base` 阈值根据内置企业
演示集校准，更换重排模型或业务语料后应重新评测。

问答上下文默认限制为约 1200 Token，并对跨文档向量高度相似的切片再次去重；
单条合并证据不超过约 600 Token。系统还会根据透明的文本规则标记“普通资料”、
“观点或推测”和“较权威线索”，提醒模型不要把评论或“涉嫌”等说法写成已确认事实。
这些标记只是风险提示，不能代替人工核验来源真实性。

`/docs` 中已经为接口、请求字段和返回字段增加中文说明。Swagger UI 自带的
`Curl`、`Request URL`、`Server response` 等固定按钮仍为英文。

新上传的原始文件保存在 MinIO，不再写入 `data/uploads/`。统一解析块保存在
`data/blocks/`，检索切块保存在 `data/chunks/`，文档元数据保存在
`data/documents.json`。旧演示语料仍可从本地目录读取，迁移脚本会在后续将其
转入 MinIO。`data/` 是运行数据目录，不提交到 Git。

语义向量保存在 `data/embeddings/`，FastEmbed 模型缓存在
`data/model_cache/`。首次语义查询需要下载并加载模型，后续会复用缓存。

系统根据文件内容的 SHA-256 指纹禁止重复上传；即使文件名不同，只要内容完全
相同，也会返回 `409 Conflict` 和已有文档 ID。

## 本地运行

首次进入本阶段先安装新增依赖：

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

需要先安装并启动 Docker Desktop，然后在第一个 PowerShell 中启动 PostgreSQL、
MinIO 和 Redis：

```powershell
docker compose up -d
```

PostgreSQL 容器只监听本机 `127.0.0.1:5433`，不会占用本机 PostgreSQL 常用的
`5432` 端口。首次配置执行下面的命令，它会在已被 Git 忽略的 `.env` 中生成随机
长密码，不会把密码打印到终端：

```powershell
python scripts/configure_postgres_env.py
docker compose up -d postgres
```

MinIO API 位于 `127.0.0.1:9000`，管理控制台位于
<http://127.0.0.1:9001>。本地默认账号写在 `.env.example` 中，只用于开发环境，
真实部署必须更换密码并启用 TLS。

在第二个 PowerShell 中启动 Celery。Windows 开发环境使用 `solo` 池；当前
`documents.json` 仍是过渡期文件元数据存储，所以先保持单 worker 并发：

```powershell
.\.venv\Scripts\Activate.ps1
celery -A app.celery_app.celery_app worker --loglevel=INFO --pool=solo --concurrency=1
```

在第三个 PowerShell 中启动 FastAPI：

在 PowerShell 中执行：

```powershell
.\.venv\Scripts\Activate.ps1
uvicorn app.main:app --reload
```

上传后的状态依次为：

```text
uploaded -> parsing -> indexing -> ready
                         \-> failed
```

`parsing` 阶段从 MinIO 临时读取原文，Docling 解析 PDF、DOCX、PPTX、XLSX；
PDF 和图片开启按需 OCR。`indexing` 阶段把 `DocumentBlock` 切成检索块并生成向量。
Docling 转换器和 Embedding 模型会在同一个 Celery worker 进程内复用，避免每份
文件重复加载重模型。

打开 <http://127.0.0.1:8000/docs> 查看并调用接口。

初学者可以优先打开 <http://127.0.0.1:8000/ui>。页面采用左右双栏聊天布局：
左侧保存当前浏览器的历史对话，并提供示例题和文档管理；右侧可以自由输入任意问题，
显示 DeepSeek 回答、可点击引用和折叠的原文证据。历史记录保存在浏览器
`localStorage`，不会作为服务器端账号数据保存。

页面现在必须登录。项目第一次启动时会根据 `.env` 在 PostgreSQL 中创建两个用户；每个
用户还具有 `department` 部门属性：

- `user`：普通用户，只能问答和查看自己的浏览器历史。
- `admin`：管理员，除问答外还可以上传、查看和删除文档。

用户、PBKDF2 密码哈希和登录会话保存在 PostgreSQL。旧版 `data/assistant.db`
只作为迁移备份保留，不再由应用读写。升级已有项目时执行一次幂等迁移：

```powershell
python scripts/migrate_sqlite_auth_to_postgres.py
```

检索前会先执行文档
权限过滤：管理员可访问全部文档；普通用户只能访问公开文档、授权给自己的文档、
授权给本部门的文档，或对全员开放的内部文档。已废止版本不会进入检索和大模型
上下文。修改 `.env` 中的
初始账号密码并重启服务后，配置账号的密码会同步更新。这里使用的是本地学习版
登录；正式部署还需要 HTTPS、企业单点登录、密码重置和审计策略。

问答提供两种策略：

- `知识库优先`：先检索；没有可靠证据且问题不属于企业制度等高风险内容时，
  允许 DeepSeek 使用通用知识，并在页面明确显示“本回答未使用企业知识库”。
  此时响应使用 `answer_source=model_general`，并清空检索结果、上下文和引用，
  避免无关企业资料造成误解。
- `严格知识库`：没有可靠证据就拒答，适合制度、合同、报销、法律和医疗场景。

系统会识别身份问题、实时信息和知识问题；低于语义相关度门槛的“强行最近邻”
不会进入大模型上下文。前端还会发送最近六条消息，短追问由 DeepSeek 改写为
可独立检索的问题，例如把“那上海呢”结合上一轮补全为完整问题。

关闭“DeepSeek 回答”时，`/query` 会从最高相关证据中抽取最匹配的原文句子，
直接显示“模型未启用，相关原文为……”并保留可点击引用。回答模式、模型开关和
重排开关按用户名分别保存在浏览器中；切换账号不会沿用另一个账号的设置。

## 配置 DeepSeek（只改一行）

项目根目录已经创建 `.env`，其中模型名称和 API 地址都已配置好。打开该文件，
只把这一行等号后的占位文字替换成你在 DeepSeek 控制台创建的真实密钥：

```dotenv
DEEPSEEK_API_KEY=请在这里粘贴你的新APIKey
```

例如密钥是 `sk-abc...`，就改成 `DEEPSEEK_API_KEY=sk-abc...`。不要加空格，
也不要把密钥发给别人。`.env` 已被 `.gitignore` 忽略，不会正常提交到 Git。
修改后重启 Uvicorn，再打开 <http://127.0.0.1:8000/ui>：

1. 保持“DeepSeek 回答”和“精细重排”处于勾选状态。
2. 在底部输入任意问题，按 Enter 发送；Shift + Enter 可以换行。
3. 消息区显示 DeepSeek 回答，点击 `C1`、`C2` 可以定位到引用原文。
4. 取消勾选后只运行本地检索，不消耗 DeepSeek API 调用。

默认使用 `deepseek-v4-flash` 和 `https://api.deepseek.com/chat/completions`。
发送给 DeepSeek 的内容仅包括当前问题和检索组装出的证据片段，不会发送整套知识库；
但真实企业敏感资料仍应先完成数据合规和访问权限设计，再交给外部模型服务。

## 健康检查

服务启动后可以使用以下三个接口：

```text
GET /health        兼容旧调用的基础检查
GET /health/live   只检查 FastAPI 进程是否存活
GET /health/ready  检查完整问答链路是否已经就绪
```

`/health/ready` 会实际检查 PostgreSQL、Redis、MinIO、Celery worker 和模型缓存目录。
全部正常时返回 HTTP 200 和 `status: ready`；任意关键依赖异常时返回 HTTP 503、
`status: not_ready`，并在 `components` 中标出故障项。检查结果不会返回密码、连接串或异常堆栈。

PowerShell 验证命令：

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health/live
Invoke-RestMethod http://127.0.0.1:8000/health/ready | ConvertTo-Json -Depth 5
```

## 运行测试

```powershell
python -m pytest
```

仓库包含可重复生成的五类解析样本：普通 PDF、扫描 PDF、Word 表格、双页 PPT 和
多 Sheet Excel。重新生成样本并执行真实 Docling/OCR 集成测试：

```powershell
python -m scripts.create_parsing_test_set
$env:RUN_DOCLING_INTEGRATION="1"
python -m pytest tests/test_docling_integration.py -q
```

真实 PDF 测试首次运行会准备 Docling 模型，纯 CPU 环境可能需要数分钟；普通
单元测试默认跳过它。也可用 `$env:DOCLING_FIXTURE="budget.xlsx"` 只验证一个文件。

使用真实本地模型运行 3 条演示检索对比：

```powershell
python -m scripts.evaluate_retrieval_demo
```

该脚本比较关键词、向量和混合检索的 Hit@1，只用于演示评测方法，不代表最终项目指标。

下载一个包含 120 条查询和至少 500 篇候选文档的公开 T2Retrieval 样本：

```powershell
python -m scripts.download_t2_sample
```

使用该公开样本比较关键词、向量和混合检索，并生成详细 JSON 报告：

```powershell
python -m scripts.evaluate_t2_sample
```

评测结果包含文档级 `Hit@1`、`Hit@5`、`Hit@10`、`Hit@20` 和 `MRR@5`。
脚本只在 60 条开发集查询上搜索关键词权重、向量权重与 `rrf_k`，再用另外
60 条测试集查询验收选中的参数，避免直接在测试集上调参。最后使用
`BAAI/bge-reranker-base` 重排测试集的前 20 个候选。脚本使用
`data/evaluation_cache/` 下的隔离目录保存评测原文、切片、向量和检索候选，
不会修改通过网页上传的正式数据。首次重排序需要下载约 1 GB 模型。
当前公开样本开发集选出的默认融合参数为关键词权重 `0.5`、向量权重 `0.5`、
`rrf_k=10`；更换业务资料后应重新评测，而不是永久沿用这组参数。

如果只想快速验证检索和权重选择、暂时不下载重排序模型：

```powershell
python -m scripts.evaluate_t2_sample --skip-reranker
```

## 在网页体验模拟企业知识库

仓库内置“星云科技有限公司”模拟语料，覆盖 HR、财务、研发、销售、法务和
管理层，包含公开、内部、机密、严格受限四种密级，以及新旧版本、聊天推测、
跨文档问题、无答案问题。安装命令会将原活动知识库移动到项目的 `.trash/`
备份目录，再生成原文、切块、元数据和向量：

```powershell
python -m scripts.install_enterprise_demo --yes
python -m scripts.verify_enterprise_demo
```

当前已安装 14 篇企业文档。启动服务后打开 <http://127.0.0.1:8000/ui>，左侧
“示例问题”提供 10 个可修改的问题；输入框仍支持任意自由提问。管理员可以在
文档列表中看到归属部门、密级和版本，上传时也可以配置这些字段；普通用户看不到
文档管理入口，并且无权文档在检索前就被剔除，不会发送给 DeepSeek。

公开 T2Retrieval 样本现在只作为离线检索评测集，仍保存在 `datasets/public/`
和 `data/evaluation_cache/`，不会被网页查询，也不会进入 DeepSeek 上下文。

## 自动化企业问答评测

`datasets/enterprise_demo/qa_eval.jsonl` 包含 100 道固定问题，其中开发集 60 道、
测试集 40 道。每条记录保存标准答案、正确文档、正确证据片段、允许角色、实际
评测角色、是否应该拒答，以及答案必须包含和禁止泄露的事实。开发集用于调整参数，
测试集只用于独立验收。

默认运行纯本地评测，不调用 DeepSeek，因此不会产生 API 费用：

```powershell
python -m scripts.evaluate_enterprise_qa --label hybrid-rerank-local
```

显式加入 `--with-llm` 才会评测 DeepSeek 生成答案。价格参数由运行者填写，避免把
可能变化的模型价格硬编码到项目中：

```powershell
python -m scripts.evaluate_enterprise_qa --with-llm `
  --input-price-per-million 你的输入价格 `
  --output-price-per-million 你的输出价格 `
  --label deepseek-v1
```

Token 使用本项目的统一估算器计算，因此报告会明确标记为估算值；成本根据上述
每百万 Token 单价计算。每次运行都会生成独立 JSON 报告到
`data/evaluation_runs/`，包含逐题明细、配置、数据集 SHA-256 和 dev/test 指标。
比较最近五次报告：

```powershell
python -m scripts.compare_enterprise_evaluations
```

也可以比较指定报告，或者通过 `--mode`、`--no-rerank`、`--keyword-weight`、
`--vector-weight`、`--rrf-k`、`--context-top-k` 创建消融实验。阶段验收线为：
Recall@5 不低于 85%、引用正确率不低于 95%、无答案判断准确率不低于 90%、
ACL 泄露为 0、P95 不超过 8 秒、平均证据数不超过 3。

## 后续小步迭代

1. 将当前两字切分的关键词基线升级为更完整的中文 BM25。
2. 增加用户管理、更多部门账号、文档级用户 ACL 和权限审计日志。
3. 将当前 JSON 文档元数据和本地向量逐步迁移到 PostgreSQL/pgvector。
4. 接入 EnterpriseRAG-Bench 的 5,000 文档切片做规模、跨来源和元数据评测。
