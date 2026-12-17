from contextlib import contextmanager
from unittest.mock import Mock

import httpx
import pytest
from fastapi.testclient import TestClient

import app
import provider
import rag
import student
import evaluation
import tracing

client = TestClient(app.app)


@pytest.fixture(autouse=True)
def isolate_api(monkeypatch, tmp_path):
    monkeypatch.setattr(tracing, "client", lambda: None)
    monkeypatch.setattr(provider, "KEY", "")
    monkeypatch.setattr(provider, "CACHE", tmp_path)

    def unexpected(*args, **kwargs):
        pytest.fail("Неожиданный внешний запрос")

    monkeypatch.setattr(httpx, "post", unexpected)


def test_documents_and_questions():
    info = client.get("/api/info").json()
    assert info["documents"] == 61
    assert len({c["id"] for c in rag.CHUNKS}) == info["chunks"]
    ids = {q["id"] for q in info["questions"]}
    assert len(ids) == len(info["questions"])
    negative = [q["id"] for q in info["questions"] if q["set"] == "refusal"]
    assert negative == [f"N{i:02}" for i in range(1, 11)]
    assert ids == evaluation.QUOTES.keys() | set(negative)
    assert not set(negative).intersection(evaluation.QUOTES)
    common = [q["id"] for q in info["questions"] if q["set"] in ("control", "challenge")]
    chains = [q["id"] for q in info["questions"] if q["set"] == "agent"]
    assert common == [f"Q{i:02}" for i in range(1, 41)]
    assert chains == ["A01", "A02", "A03", "A04"]
    assert sum(len(evaluation.QUOTES[q]) for q in common) == 77
    assert sum(len(evaluation.QUOTES[q]) for q in chains) == 16
    assert info["embedding"] == provider.EMBED
    assert info["model"] is None
    assert all(set(q) == {"id", "set", "question", "group"} for q in info["questions"])
    for code in app.docs:
        assert client.get("/docs-bank/" + code).status_code == 200
    assert client.get("/docs-bank/gold").status_code == 404
    assert client.get("/.env").status_code == 404
    assert client.get("/eval/quotes.jsonl").status_code == 404
    assert client.get("/eval/refusals.jsonl").status_code == 404
    assert client.get("/").status_code == 200
    assert client.get("/static/main.js").status_code == 200


def test_document_names_preserve_citations():
    for chunk in rag.CHUNKS:
        code = chunk["id"].split(":")[0]
        assert (rag.BASE / chunk["path"]).stem.startswith(code + " — ")
        assert chunk["url"] == "/docs-bank/" + code
    assert "CARD-02" in app.docs
    assert "MCC-09" in app.docs
    assert "DEC-02" in app.docs


def test_setup_before_first_request(monkeypatch):
    q = app.info()["questions"][0]
    resp = client.post("/api/ask", json={"question": q["question"], "generate": False})
    if app.methods["vector"][1] is None:
        assert resp.status_code == 501 and "tasks/01-vector.md" in resp.text
    else:
        assert resp.status_code == 503
    monkeypatch.setitem(app.methods, "vector", ("Проверка", lambda q, k: []))
    resp = client.post("/api/ask", json={"question": "Тест", "generate": False})
    assert resp.status_code == 503 and "OPENROUTER_API_KEY" in resp.text
    with pytest.raises(provider.ProviderError, match="OPENROUTER_API_KEY"):
        rag.vectors("Тест", ["Документ"])


def test_questions_and_sources(monkeypatch):
    monkeypatch.setattr(provider, "KEY", "test-token")
    def two_sections(q, k):
        return [dict(s, score=1, metric="test") for s in rag.CHUNKS[:k]]
    monkeypatch.setitem(app.methods, "vector", ("Проверка", two_sections))
    for case in app.info()["questions"]:
        data = client.post("/api/ask", json={"question": case["question"], "qid":case["id"], "generate":False}).json()
        assert data["answer"] is None
        assert len(data["sources"]) == 2
        if case["set"] == "refusal":
            assert data["evaluation"] is None and data["refusal_reason"]
            assert "refusal_ok" not in data
        else:
            assert data["evaluation"]["total"] > 0
            assert "refusal_reason" not in data
        assert all(s["text"] and not s["cited"] for s in data["sources"])
    assert client.post("/api/ask", json={"question":"Другое","qid":"Q01"}).status_code == 422


@pytest.mark.parametrize("answer", ["Нет сведений о сроках в Самаре.", "Доставка займёт два дня."])
def test_refusal_is_reviewed_after_generation(monkeypatch, recorder, answer):
    question = app.questions["N01"]["question"]
    source = next(s for s in rag.CHUNKS if s["id"] == "DLV-16:1")
    search = Mock(return_value=[source])
    monkeypatch.setitem(app.methods, "vector", ("Тест", search))
    chat = Mock(return_value={"content": answer})
    monkeypatch.setattr(provider, "chat", chat)
    response = client.post("/api/ask", json={"qid": "N01", "question": question})
    assert response.status_code == 200
    row = response.json()
    search.assert_called_once_with(question, 2)
    assert row["answer"] == answer and row["evaluation"] is None
    assert row["refusal_reason"] == app.refusals["N01"] and "refusal_ok" not in row
    recorder["rag_request"].score_trace.assert_not_called()
    # Модель должна получить ровно те же сообщения, что и при вводе вопроса вручную.
    custom = client.post("/api/ask", json={"question": question}).json()
    assert "refusal_reason" not in custom
    assert chat.call_args_list[0] == chat.call_args_list[1]
    assert client.post("/api/ask", json={"qid":"N01", "question":"Подмена"}).status_code == 422


@pytest.mark.skipif(student.search is None, reason="После задания 1 проверим функцию search")
def test_student_vector_contract(monkeypatch):
    """Тестовые ответы API отделяют косинус от скалярного произведения и проверяют ничью."""
    monkeypatch.setattr(provider, "KEY", "test-token")
    docs = [dict(c) for c in rag.CHUNKS]
    texts = [c["text"] for c in docs]
    question = "Тест порядка"
    seen = []
    def fake(endpoint, **payload):
        assert endpoint == "embeddings" and payload["model"] == provider.EMBED
        result = []
        for i, t in enumerate(payload["input"]):
            if t == question:
                v = [1, 0]
            else:
                seen.append(t)
                v = {0: [30, 40], 1: [1, 0], 2: [3, 4]}.get(len(seen)-1, [0, 1])
            result.append({"index": i, "embedding": v})
        return {"data": result}
    monkeypatch.setattr(provider, "request", fake)
    hits = student.search(question, 2)
    assert seen == texts and docs == rag.CHUNKS
    assert [s["id"] for s in hits] == [docs[1]["id"], docs[0]["id"]]
    assert [s["score"] for s in hits] == pytest.approx([1.0, 0.6])
    for s, doc in zip(hits, [docs[1], docs[0]]):
        assert s["metric"] == "cos" and all(s[key] == value for key, value in doc.items())
    assert len(student.search(question, 1)) == 1


@pytest.mark.parametrize("body", [{"question": " "}, {"question":"q","top_k":0},
                                 {"question":"q","top_k":13}, {"question":"q","path":".env"}])
def test_bad_request(body):
    assert client.post("/api/ask", json=body).status_code == 422


def test_chat(monkeypatch):
    monkeypatch.setattr(provider, "KEY", "test-token")
    def fake(url, headers, json, timeout):
        assert url.endswith("/chat/completions")
        assert json["model"] == provider.MODEL
        assert headers["Authorization"] == "Bearer test-token"
        assert "[CARD-02:2]" in json["messages"][1]["content"]
        assert "Типичная ошибка" not in str(json)
        return httpx.Response(200, request=httpx.Request("POST", url), json={
            "choices":[{"message":{"content":"350 ₽ [CARD-02:2; BAD-00:1] [BAD-00:2]"}}]})
    monkeypatch.setattr(httpx, "post", fake)
    source = next(s for s in rag.CHUNKS if s["id"] == "CARD-02:2")
    monkeypatch.setitem(app.methods, "vector", ("Проверка", lambda q,k: [dict(source, score=1, metric="test")]))
    data = client.post("/api/ask", json={"question":app.info()["questions"][0]["question"],"top_k":1}).json()
    assert data["sources"][0]["cited"]
    assert data["answer"].startswith("350")
    assert data["unknown_citations"] == ["BAD-00:1", "BAD-00:2"]


def test_vector_cache_and_order(monkeypatch):
    monkeypatch.setattr(provider, "KEY", "test-token")
    calls = []
    def fake(endpoint, **payload):
        assert endpoint == "embeddings"
        texts = payload["input"]
        calls.append(len(texts))
        return {"data":[dict(index=i, embedding=[1, 0] if "утрате" in t else [0, 1])
                        for i,t in reversed(list(enumerate(texts)))]}
    monkeypatch.setattr(provider, "request", fake)
    texts = [c["text"] for c in rag.CHUNKS]
    query, matrix = rag.vectors("утрате", texts)
    assert query == [1, 0]
    assert matrix == [[1, 0] if "утрате" in t else [0, 1] for t in texts]
    assert sum(calls) == len(rag.CHUNKS)+1
    calls.clear()
    assert rag.vectors("утрате", texts) == (query, matrix)
    assert calls == [1]
    monkeypatch.setattr(provider,"EMBED","new")
    rag.vectors("утрате", texts)
    assert sum(calls) == len(rag.CHUNKS)+2


def test_provider_failure(monkeypatch):
    monkeypatch.setattr(provider,"KEY","test-token")
    monkeypatch.setattr(httpx,"post",lambda url, **kw: httpx.Response(429,request=httpx.Request("POST",url)))
    monkeypatch.setitem(app.methods, "vector", ("Проверка", lambda q,k: provider.embeddings([q])))
    response = client.post("/api/ask", json={"question":"Карта"})
    assert response.status_code == 502 and "429" in response.text and "test-token" not in response.text


def test_pdf_extraction():
    chart = next(s for s in rag.CHUNKS if s["id"] == "DEC-02:1")
    assert "Тёплый декабрь" in chart["text"] and "%" not in chart["text"]

def test_evidence():
    from evaluation import evaluate, QUOTES
    quote = QUOTES["Q01"][0]["quote"]
    wrong = {"id":"FAQ-07:1","text":quote}
    right = {"id":"CARD-02:2","text":quote.upper().replace(" ", "\n ")}
    assert not evaluate("Q01", [wrong])["complete"]
    assert not evaluate("Q01", [dict(right, text="350 ₽")])["complete"]
    assert evaluate("Q01", [right,right])["found"] == 1


@pytest.fixture
def recorder(monkeypatch):
    sdk = Mock()
    sdk.get_trace_url.return_value = "https://example.org/project/demo/traces/abc"
    spans = {}
    stack = []

    @contextmanager
    def observe(name, as_type, **fields):
        span = Mock(trace_id="abc", kind=as_type, fields=fields, parent_name=stack[-1] if stack else None)
        spans[name] = span
        stack.append(name)
        try:
            yield span
        finally:
            stack.pop()

    sdk.start_as_current_observation = observe
    monkeypatch.setattr(tracing, "client", lambda: sdk)
    monkeypatch.setattr(provider, "KEY", "test-token")
    return spans


def test_traced_search_and_chat(monkeypatch, recorder):
    def fake(endpoint, **payload):
        if endpoint == "embeddings":
            return {"data": [{"index": 0, "embedding": [0.2, 0.3]}]}
        return {"choices": [{"message": {"content": "Нужна проверка."}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15, "cost": 0.001}}

    def search(question, k):
        provider.embeddings([question])
        return [s for s in rag.CHUNKS if s["id"] == "CARD-01:1"]

    monkeypatch.setattr(provider, "request", fake)
    monkeypatch.setitem(app.methods, "vector", ("Тест", search))
    data = client.post("/api/ask", json={"qid": "Q37", "question": evaluation.QUESTIONS["Q37"]["question"]}).json()
    assert data["langfuse_url"].endswith("/abc")
    root = recorder["rag_request"]
    assert root.fields["metadata"] == dict(qid="Q37", method="vector", top_k=2, generate=True)
    assert recorder["retrieval"].parent_name == "rag_request"
    assert recorder["embeddings"].parent_name == "retrieval"
    assert recorder["embeddings"].update.call_args.kwargs["output"] == {"count": 1, "dimensions": 2}
    generation = recorder["chat"]
    assert generation.parent_name == "rag_request" and generation.kind == "generation"
    assert "CARD-01:1" in generation.fields["input"][1]["content"]
    generation.update.assert_called_once_with(output={"content": data["answer"]},
        usage_details={"input": 10, "output": 5, "total": 15}, cost_details={"total": 0.001})
    assert {c.kwargs["name"]: c.kwargs["value"] for c in root.score_trace.call_args_list} == {
        "hit": 1, "quote_recall": 0.5, "complete": 0}


def test_agent_tool_calls(monkeypatch, recorder):
    msg = {"tool_calls": [{"function": {"name": "search", "arguments": "{}"}}]}
    monkeypatch.setattr(provider, "request", lambda *a, **kw: {"choices": [{"message": msg}]})

    def agent(question, k):
        provider.chat([{"role": "user", "content": question}])
        return {"sources": [], "answer": "Нет данных."}

    monkeypatch.setitem(app.agents, "test-agent", ("Тест", agent))
    response = client.post("/api/ask", json={"mode": "test-agent", "question": "Тест"})
    assert response.status_code == 200
    assert recorder["agent"].parent_name == "rag_request"
    assert recorder["chat"].parent_name == "agent"
    assert recorder["chat"].update.call_args.kwargs["output"] == msg
    recorder["rag_request"].score_trace.assert_not_called()


def test_tracing_failure_does_not_repeat_generation(monkeypatch):
    monkeypatch.setattr(provider, "KEY", "test-token")
    monkeypatch.setattr(tracing, "client", Mock(side_effect=RuntimeError("offline")))
    request = Mock(return_value={"choices": [{"message": {"content": "Ответ"}}]})
    monkeypatch.setattr(provider, "request", request)
    monkeypatch.setitem(app.methods, "vector", ("Тест", lambda q, k: []))
    result = client.post("/api/ask", json={"question": "Тест"}).json()
    assert result["answer"] == "Ответ" and "langfuse_url" not in result
    request.assert_called_once()


def test_generation_error_keeps_retrieval(monkeypatch, recorder):
    monkeypatch.setattr(provider, "request", Mock(side_effect=provider.ProviderError("HTTP 429")))
    monkeypatch.setitem(app.methods, "vector", ("Тест", lambda q, k: rag.CHUNKS[:k]))
    result = client.post("/api/ask", json={"question": "Тест"}).json()
    assert result["generation_error"] == "HTTP 429" and len(result["sources"]) == 2
    assert recorder["chat"].update.call_args.kwargs["level"] == "ERROR"
    assert recorder["rag_request"].update.call_args.kwargs["level"] == "ERROR"
