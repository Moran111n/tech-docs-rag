# Tech Docs RAG

面向中文技术文档的检索增强问答系统。使用 FastAPI、PostgreSQL / pgvector 和 Redis，支持本地检索、流式回答和原文引用。

[快速启动](#快速启动) · [系统结构](#系统结构) · [接口](#接口) · [评测报告](docs/验收报告.md) · [测试集](eval/)

## 可以用它做什么

- **文档问答**　上传 Markdown、PDF、TXT 或 HTML，提问后展开引用，核对来源文件、章节和原文。
- **检索对比**　输入「怎么让接口返回用户信息时自动去掉密码字段」，对比全文检索、中文 BM25 和向量检索各自返回的片段。默认对比无需外部模型。
- **评测报告**　查看 50 道题的分组、检索排名、延迟和失败案例。也可以用自己的语料和标注重新评测。

## 检索效果

自带语料包含 45 篇技术文档，切分后共 743 个片段。以下结果取自独立验收集的 25 道可回答题。

| 词法检索方案 | 文件 Hit@5 | 证据 Hit@5 | 证据 MRR@5 |
| --- | ---: | ---: | ---: |
| PostgreSQL 全文检索 | 12/25 | 11/25 | 0.318 |
| 中文双字 BM25 | 25/25 | 24/25 | 0.811 |

证据命中要求前五条中至少有一个片段来自目标文件且包含全部标注词。该指标衡量检索结果。生成质量另做了 [5 题真实模型抽测](docs/验收报告.md#真实模型抽测)。

## 系统结构

```mermaid
flowchart TD
    D[Markdown / PDF / TXT / HTML] --> P[解析与示例展开]
    P --> C[分块与构建配置检查]
    C --> DB[(PostgreSQL + pgvector)]
    UI[Streamlit] --> API[FastAPI]
    API -->|非流式| K{Redis 版本缓存}
    K -->|命中| UI
    K -->|未命中| S[统一检索服务]
    API -->|流式| S
    DB --> V[兼容模型的向量召回]
    DB --> B[进程内中文 BM25 倒排索引]
    S --> V
    S --> B
    V --> R[RRF 排序]
    B --> R
    R --> RR[可选精排与回退]
    RR --> L[引用编号与回答生成]
    L -->|JSON 或 SSE| UI
```

- [入库](app/ingestion/pipeline.py) 以来源、内容摘要、解析版本、分块参数及模型签名判定是否跳过。目录入库整批提交，失败回滚。默认按标题切分，目标 500 字符、重叠 50 字符。长代码按行拆开后补齐围栏。
- [中文检索](app/retrieval/bm25.py) 保留英文标识符及下划线，把连续汉字转成相邻双字。按文档版本刷新进程内倒排索引，适用于当前小型语料。每个进程单独维护一份索引。
- [混合检索](app/retrieval/hybrid.py) 顺序执行向量和关键词召回，默认每路取 20 个候选，按片段 ID 合并，累加各路的 `1 / (60 + rank)`。可选远程精排失败时保留原排序，返回 `fallback`。
- [问答](app/retrieval/service.py) 两个入口共享检索逻辑。非流式缓存固定请求开始时的版本，避免生成期间知识库变更导致旧答案写入新版本。流式请求不读写回答缓存。
- [示例资源](resources/fastapi_examples.json) 来自 [FastAPI 0.168.5](https://github.com/fastapi/fastapi/tree/0.168.5/docs_src) 的 docs_src，提交 `a2041abbd9a840b67d3e0567852ac548303bbdde`。在自带教程入库时展开 233 处引用，按篇去重，共 164 个源码文件。仅作为文本读取。自带的中文教程来自 FastAPI 文档，具体提交未记录。见 [FastAPI 许可](resources/FastAPI-LICENSE.txt)。

## 快速启动

需要 Python 3.11 或更新版本、PostgreSQL 16 加 pgvector、Redis 7。仓库提供 Docker Compose 配置。以下示例使用 Windows PowerShell，已在 Python 3.13 环境验证。

首次使用时，在项目根目录准备依赖。已存在的 .env 请保留。需要固定直接依赖版本时，可将命令中的 requirements.txt 换成 [requirements-tested.txt](requirements-tested.txt)。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
docker compose up -d
```

如果 Docker 安装在 WSL 中，在 Ubuntu 的项目根目录运行最后一条命令。Windows 下可在 PowerShell 中分别启动后端和前端。

```powershell
.\.venv\Scripts\python.exe -m app.ingestion.ingest --dir data
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

```powershell
.\.venv\Scripts\python.exe -m streamlit run frontend.py --server.address 127.0.0.1 --server.port 8501
```

打开 [问答界面](http://127.0.0.1:8501)、[接口文档](http://127.0.0.1:8000/docs) 或 [健康检查](http://127.0.0.1:8000/health)。

在 Windows 上完成首次入库后，也可以运行 `python launcher.py` 启动服务。启动器依赖项目根目录的 `.venv` 和运行 Docker 的 WSL 2 Ubuntu。

### 模型与数据

默认示例配置使用本地哈希向量和摘录，启动无需模型费用。首次建库前将 `EMBEDDING_DIM` 设为模型的实际输出维度。示例默认 1536，本次实测库为 1024。填入对应的 `LLM_*`、`EMBEDDING_*`，按需启用 `RERANK_*`。配置远程服务后，文档、问题或召回片段会发送给对应服务，可能产生费用。

- 同维度切换向量模型后重新执行入库。检查 `/health` 的 `stale_documents`，旧向量在重建前不参与向量召回。单独上传的文件需要重新上传。维度变化请先另建匹配维度的数据库或执行迁移，程序不会自动清空旧库。
- `--force` 强制重建，`--all-types` 让命令行同时读取非 Markdown 文件。文件从磁盘移除后，已有记录需通过删除接口清理。
- 仅供本机开发和演示。模型配置和文档管理接口限制为本机访问，上传限制 20 MiB。不要将本地开发服务直接公开到互联网，公开部署还需身份认证、请求限额及密钥托管。

## 接口

| 方法 | 路径 | 作用 |
|---|---|---|
| GET | /health | 文档与分块数、过期向量文档数、模型和存储状态 |
| POST | /api/v1/documents/ingest-dir | 配置的数据目录或其子目录入库 |
| POST | /api/v1/documents/upload | 上传 Markdown、TXT、PDF 或 HTML |
| GET / DELETE | /api/v1/documents · /api/v1/documents/{id} | 列表与删除 |
| POST | /api/v1/search | 检索测试，支持来源过滤和精排开关 |
| POST | /api/v1/qa | 非流式问答，可设置 use_cache |
| POST | /api/v1/qa/stream | 依次发送 citations、delta、done 事件 |
| POST | /api/chat/stream | 兼容原先的 sources 事件 |
| GET / POST | /api/v1/config/models | 检查与更新本地服务配置 |

`mode` 可选 `keyword`（原全文）、`bm25`、`vector`、`hybrid_fts`（向量 + 全文）、`hybrid`（默认，向量 + BM25）。以下请求无需外部模型。

```json
{"query":"怎样接收用户上传的文件","mode":"bm25","top_k":5,"use_rerank":false}
```

## 测试与评测

下列命令在激活虚拟环境后运行。前两条不需要数据库。第三条仅操作本机临时 PostgreSQL schema 与独立 Redis 前缀，自动关闭模型调用，要求自带的 45 篇文档保持完整。第四条对当前库运行两种纯词法检索。

```powershell
python -m unittest discover -s tests -v
python -m eval.lexical_probe
python -m tests.verify --output logs/offline.json
python -m eval.evaluate --modes keyword bm25
```

以下命令使用当前模型配置，可能产生费用。第一条比较五种检索方式和精排，需提前启用精排。后两条分别对已启动的本机服务抽测 5 题或跑全量 50 题，原始回答及引用只保存在本地 logs 目录。

```powershell
python -m eval.evaluate --modes keyword bm25 vector hybrid_fts hybrid rerank
python -m eval.answers
python -m eval.answers --all
```

界面「评测报告」读取 [已验证的静态结果](docs/results/)，与自行重跑的日志分开。