# Tech Docs RAG 快速上手

## 服务启动

启动 PostgreSQL（含 pgvector）与 Redis，准备 Python 虚拟环境和模型配置。在项目根目录执行以下命令。

```bash
docker compose up -d
python -m pip install -r requirements.txt
python -m app.ingestion.ingest --dir data
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

在另一终端运行 `python -m streamlit run frontend.py --server.address 127.0.0.1`，浏览器访问 8501 端口。通过后端 `GET /health` 可查看文档数、分块数及索引状态。
