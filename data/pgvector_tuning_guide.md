# PostgreSQL pgvector 调优与索引指南

## HNSW 与 IVFFlat 选型

- **HNSW**（Hierarchical Navigable Small World）：无需预先训练，空表即可创建索引，召回率高且查询延迟稳定。本系统默认使用：
  - `m = 16`：每个节点的最大连接数，增大可提升召回率但会增加内存占用与构建时间。
  - `ef_construction = 64`：构建阶段候选队列大小。
- **IVFFlat**：构建速度快、内存更省，但需要在导入代表性数据后创建并定期 `ANALYZE`。

## 查询时参数调优

对于需要更高召回率的技术问答场景，可在会话级调整 `hnsw.ef_search`：

```sql
SET hnsw.ef_search = 100;
```

## 距离算子与索引匹配

pgvector 中索引算子类别必须与查询算子一致才能命中索引：

- 余弦距离：`<=>` 对应 `vector_cosine_ops`（推荐用于归一化后的文本 Embedding）
- L2 欧氏距离：`<->` 对应 `vector_l2_ops`
- 内积距离：`<#>` 对应 `vector_ip_ops`
