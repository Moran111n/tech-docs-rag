import json
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import httpx

from app.ingestion.chunker import chunk_document
from app.ingestion.loader import load_bytes, load_file
from app.retrieval.bm25 import BM25
from app.retrieval.hybrid import RetrievedChunk
from app.retrieval.reranker import RerankerClient
from app.tokenizer import tokens
from eval.metrics import answer_checks, cases, ranks


class CoreTests(unittest.TestCase):
    def test_corpus(self):
        documents = {p.name: load_file(p) for p in Path("data").glob("*.md")}
        self.assertEqual(len(documents), 45)
        examples = set()
        for doc in documents.values():
            self.assertNotIn("docs_src/", doc.content)
            examples.update(doc.metadata.get("examples", []))
            for chunk in chunk_document(doc.content, 500, 50):
                self.assertEqual(chunk.content.count("\x60\x60\x60") % 2, 0)
        self.assertEqual(len(examples), 164)
        for source, term in [
            ("cors.md", "app.add_middleware("), ("middleware.md", "time.perf_counter()"),
            ("background-tasks.md", ".add_task("), ("response-model.md", "response_model=UserOut"),
            ("request-files.md", "file: UploadFile"),
        ]:
            self.assertIn(term, documents[source].content)
        dataset = cases()
        self.assertEqual(len({c["id"] for c in dataset}), 50)
        self.assertEqual(sum(not c["expected_sources"] for c in dataset), 5)
        for case in dataset:
            if case["expected_sources"]:
                candidates = [{"source": s, "content": chunk.content} for s in case["expected_sources"]
                              for chunk in chunk_document(documents[s].content, 500, 50)]
                self.assertIsNotNone(ranks(case, candidates)["evidence_rank"], case["id"])

    def test_upload_does_not_expand_template(self):
        raw = b"{* ../../docs_src/cors/tutorial001.py *}"
        self.assertEqual(load_bytes("a.md", "a.md", raw).content, raw.decode())

    def test_fenced_chunks(self):
        text = "# A\n## B\n\x60\x60\x60python\n" + "# not a heading\n" * 10 + "\x60\x60\x60"
        parts = chunk_document(text, 65, 10)
        self.assertGreater(len(parts), 2)
        self.assertTrue(all(c.content.count("\x60\x60\x60") % 2 == 0 for c in parts))
        self.assertEqual(parts[-1].metadata["heading_path"], "A > B")
        with self.assertRaises(ValueError):
            chunk_document("x", 80, 80)

    def test_bm25(self):
        self.assertEqual(tokens("中文查询 User_ID"), ["中文", "文查", "查询", "user_id"])
        a, b = uuid4(), uuid4()
        index = BM25([(a, "a.md", "过滤响应字段"), (b, "b.md", "后台任务")])
        self.assertEqual(index.rank("如何过滤响应", 1)[0][0], a)
        self.assertEqual(index.rank("过滤响应", 2, "b.md"), [])
        self.assertEqual(index.rank("!!!", 5), [])

    def test_evidence(self):
        case = cases()[0]
        first = {"source": case["expected_sources"][0], "content": "pgvector"}
        second = {**first, "content": "vector_cosine_ops <=>"}
        cites = [first, second]
        self.assertEqual(ranks(case, cites), {"source_rank": 1, "evidence_rank": 2})
        result = answer_checks(case, {"citations": cites, "answer": "[1] [7]"})
        self.assertFalse(result["ids_valid"])
        self.assertFalse(result["cited_evidence"])


class RerankerTests(unittest.IsolatedAsyncioTestCase):
    async def test_bad_rerank_response_preserves_original_order(self):
        rr = RerankerClient(enabled=False)
        rr.use_remote = True
        rr._client = AsyncMock()
        rows = [RetrievedChunk(str(i), "d", "a.md", "A", "", i, "content", 1) for i in range(3)]
        for indices in ([], [1, 1], [6, 0], [2, 0]):
            response = httpx.Response(200, request=httpx.Request("POST", "http://test"),
                                      json={"results": [{"index": i, "relevance_score": 1}
                                                        for i in indices]})
            rr._client.post.return_value = response
            ranked = await rr.rerank("test", rows, 2)
            expected = [2, 0] if indices == [2, 0] else [0, 1]
            self.assertEqual([c.chunk_index for c in ranked], expected)
            if expected == [0, 1]:
                self.assertTrue(all(c.rerank_score is None for c in rows))


class FrontendTests(unittest.TestCase):
    def test_stream_compare_and_report(self):
        from datetime import timedelta
        from streamlit.testing.v1 import AppTest

        source = {"source": "example.md", "content": "示例证据", "vector_rank": 1, "keyword_rank": 2}
        calls = []

        def fake_send(client, request, **kwargs):
            path = request.url.path
            calls.append(path)
            if path == "/api/v1/config/models":
                data = dict(llm_mode="mock", embedding_mode="mock", rerank_mode="disabled")
            elif path == "/health":
                data = dict(documents=45, chunks=743, rerank_mode="disabled")
            elif path == "/api/v1/qa/stream":
                events = [("citations", {"citations": [source]}),
                          ("delta", {"text": "答案 [1]"}), ("done", {"status": "ok"})]
                body = "".join(f"event: {name}\ndata: {json.dumps(obj)}\n\n" for name, obj in events)
                return httpx.Response(200, text=body, request=request)
            elif path == "/api/v1/qa":
                data = dict(answer="非流式 [1]", citations=[source], cache_hit=True)
            elif path == "/api/v1/search":
                self.assertFalse(json.loads(request.content)["use_rerank"])
                data = dict(results=[source], rerank_mode="disabled")
            else:
                raise AssertionError(path)
            response = httpx.Response(200, json=data, request=request)
            response.elapsed = timedelta(milliseconds=3)
            return response

        with patch.object(httpx.Client, "send", fake_send):
            ui = AppTest.from_file(str(Path("frontend.py").resolve()), default_timeout=15).run()
            self.assertFalse(ui.exception)
            ui.chat_input[0].set_value("测试").run()
            self.assertIn("/api/v1/qa/stream", calls)
            self.assertTrue(any("示例证据" in x.value for x in ui.text))
            self.assertTrue(any("[1]" in x.value and "example.md" in x.value for x in ui.markdown))
            ui.toggle[0].set_value(False).run()
            ui.chat_input[0].set_value("对照").run()
            self.assertIn("/api/v1/qa", calls)
            ui.sidebar.radio[0].set_value("检索对比").run()
            next(b for b in ui.button if b.label == "对比检索").click().run()
            self.assertEqual(calls.count("/api/v1/search"), 2)
            self.assertFalse(ui.exception)
            ui.sidebar.radio[0].set_value("评测报告").run()
            self.assertFalse(ui.exception)
            self.assertEqual(len(ui.dataframe), 1)


if __name__ == "__main__":
    unittest.main()
