"""Запуск лаборатории из корня репозитория командой uv run --locked python app.py."""
import re
from time import perf_counter

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

import evaluation
import provider
import rag
import student
import tracing

app = FastAPI(title="Горизонт · Лаборатория RAG")
static = provider.ROOT / "static"
app.mount("/static", StaticFiles(directory=static), name="static")
docs = {s["id"].split(":")[0]: s["path"] for s in rag.CHUNKS}
methods = {"vector": ("Бейзлайн · векторы", student.search)}
agents = {}
questions = evaluation.QUESTIONS.copy()
refusals = {}
for case in evaluation.rows("refusals.jsonl"):
    qid = case["id"]
    if qid in questions:
        raise ValueError(f"Повторный номер вопроса {qid}")
    questions[qid] = dict(id=qid, question=case["question"], set="refusal", group="Нет ответа в базе")
    refusals[qid] = case["reason"]

for name, fn in student.METHODS.items():
    methods["student-" + name] = (name, fn)
if getattr(student, "AGENT", None):
    agents["student-agent"] = ("Команда · MCP", student.AGENT)


class Question(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=2, ge=1, le=12)
    mode: str = "vector"
    generate: bool = True
    qid: str | None = None


@app.get("/")
def home():
    return FileResponse(static / "index.html")


@app.get("/docs-bank/{code}")
def document(code: str):
    if code not in docs:
        raise HTTPException(404, "Документ не найден")
    path = rag.BASE / docs[code]
    return FileResponse(path, media_type="application/pdf" if path.suffix == ".pdf" else "text/plain")


@app.get("/api/info")
def info():
    return dict(documents=len(docs), chunks=len(rag.CHUNKS), model=provider.MODEL if provider.KEY else None,
                embedding=provider.EMBED,
                mode="vector", questions=list(questions.values()),
                methods=[dict(id=k, label=v[0], agent=k in agents,
                              ready=callable(v[1]))
                         for k, v in {**methods, **agents}.items()])


@app.post("/api/ask")
def ask(query: Question):
    if query.qid is not None and questions.get(query.qid, {}).get("question") != query.question:
        raise HTTPException(422, "Для проверки используйте исходный вопрос без изменений.")
    if query.mode not in methods and query.mode not in agents:
        raise HTTPException(422, "Неизвестный метод.")
    if query.mode in agents and (query.top_k != 2 or not query.generate):
        raise HTTPException(422, "Агенту нужны генерация и k=2 на вызов поиска.")
    if query.mode in methods and not callable(methods[query.mode][1]):
        raise HTTPException(501, "Поручите агенту выполнить tasks/01-vector.md и перезапустите сервер.")
    if not provider.KEY:
        raise HTTPException(503, "Добавьте OPENROUTER_API_KEY в .env и перезапустите сервер.")
    metadata = dict(qid=query.qid, method=query.mode, top_k=query.top_k, generate=query.generate)
    with tracing.observe("rag_request", "chain", input=query.question, metadata=metadata) as span:
        result = run_query(query)
        tracing.finish(span, result)
        return result


def run_query(query):
    generation_error = None
    start = perf_counter()
    try:
        if query.mode in agents:
            with tracing.observe("agent", "agent", input=query.question) as agent:
                result = agents[query.mode][1](query.question, query.top_k)
                tracing.update(agent, output={"sources": result["sources"], "steps": result.get("trace")})
        else:
            with tracing.observe("retrieval", "retriever", input=query.question) as retrieval:
                raw = methods[query.mode][1](query.question, query.top_k)
                result = raw if isinstance(raw, dict) else dict(sources=raw)
                result["sources"] = result["sources"][:query.top_k]
                tracing.update(retrieval, output=result["sources"])
            found = perf_counter()
            answer = None
            if query.generate:
                try:
                    answer = provider.generate(query.question, result["sources"])
                except provider.ProviderError as exc:
                    generation_error = str(exc)
            result.update(answer=answer, search_ms=round((found-start)*1000),
                          generation_ms=round((perf_counter()-found)*1000))
    except (provider.ProviderError, NotImplementedError) as exc:
        raise HTTPException(502, str(exc)) from exc

    # Модель иногда объединяет несколько ссылок в одних скобках.
    cited = {uid for group in re.findall(r"\[([^\[\]]+)\]", result.get("answer") or "")
             for uid in re.findall(r"\b[A-Z]+-\d+:\d+\b", group)}
    sources = [dict(s, cited=s["id"] in cited) for s in result["sources"]]
    # Эталон отказа открываем только после генерации. Для него нет контрольных цитат.
    if query.qid in refusals:
        result["refusal_reason"] = refusals[query.qid]
    result.update(sources=sources, unknown_citations=sorted(set(cited) - {s["id"] for s in sources}),
                  evaluation=evaluation.evaluate(query.qid, sources) if query.qid in evaluation.QUESTIONS else None,
                  mode=query.mode, generation_error=generation_error, elapsed_ms=round((perf_counter()-start)*1000))
    return result


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
