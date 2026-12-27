# FastAPI RAG 系统架构说明

本系统是一个面向技术文档的检索增强生成（RAG）问答服务，采用异步栈构建：FastAPI + SQLAlchemy 2.0 (asyncpg) + PostgreSQL (`pgvector`) + Redis。

## 核心链路

1. **Ingestion 入库流水线**：解析 Markdown / TXT / PDF / HTML，计算 SHA-256 `content_hash` 实现幂等增量更新。Markdown 切分器会记录标题层级 `heading_path`，并尽量保持代码块完整。
2. **Storage 存储层**：
   - `documents` 表保存文档元信息与内容哈希。
   - `document_chunks` 表保存分块正文、`metadata`（JSONB）与 `embedding` 向量（维度须与建库配置一致）。
   - 同时建立 `HNSW`（`vector_cosine_ops`）向量索引与 `GIN`（`to_tsvector('simple', content)`）全文索引。
3. **Hybrid Retrieval 混合检索**：默认使用 pgvector 余弦相似度检索和中文双字 BM25 依次召回，保留 PostgreSQL 全文检索作为对照，再通过 Reciprocal Rank Fusion（RRF，`1 / (k + rank)`，默认 `k = 60`）融合排序。
4. **Redis 缓存与失效机制**：QA 响应按规范化问题、`top_k`、来源、模型配置及知识库版本号 `rag:kb_version` 缓存；当有新文档入库、更新或删除时，递增版本号即可实现 O(1) 全局失效。

## 常用运维命令

在 WSL 2 Ubuntu 中管理数据库和缓存容器：

```bash
# 在项目根目录执行
docker compose up -d
docker compose ps
```

在 Windows 本地启动 FastAPI 服务：

```powershell
.\.venv\Scripts\uvicorn.exe app.main:app --reload --port 8000
```
