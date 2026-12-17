"""Langfuse для учебных запросов. Без настроек лаборатория работает локально."""
import logging
import os
from contextlib import ExitStack, contextmanager
from functools import lru_cache

from langfuse import Langfuse

log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def client():
    # provider загружает .env до первого запроса. Не отправляем данные на адрес по умолчанию.
    settings = ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_BASE_URL")
    configured = [bool(os.getenv(key, "").strip()) for key in settings]
    if not all(configured):
        if any(configured):
            log.warning("Langfuse отключён. Проверьте %s в .env.", ", ".join(settings))
        return None
    return Langfuse(timeout=5)


@contextmanager
def optional_export():
    """Сбой телеметрии не должен прерывать поиск или повторять платный запрос."""
    try:
        yield
    except Exception as exc:
        log.warning("Ошибка Langfuse (%s). Проверьте подключение и ключи.", type(exc).__name__)


@contextmanager
def observe(name, as_type="span", **fields):
    span = None
    stack = ExitStack()
    with optional_export():
        sdk = client()
        if sdk is not None:
            span = stack.enter_context(sdk.start_as_current_observation(
                name=name, as_type=as_type, **fields))
    try:
        yield span
    except Exception as exc:
        # Не записываем исключения сторонних клиентов с заголовками или токенами.
        update(span, level="ERROR", status_message=type(exc).__name__)
        raise
    finally:
        with optional_export():
            stack.close()


def update(span, **fields):
    if span is not None:
        with optional_export():
            span.update(**fields)


def model_result(span, output, data):
    if span is None:
        return
    with optional_export():
        usage = data.get("usage") or {}
        keys = {"prompt_tokens": "input", "completion_tokens": "output", "total_tokens": "total"}
        tokens = {name: usage[key] for key, name in keys.items() if isinstance(usage.get(key), int)}
        cost = usage.get("cost")
        span.update(output=output, usage_details=tokens or None,
                    cost_details={"total": cost} if isinstance(cost, (int, float)) else None)


def finish(span, result):
    if span is None:
        return
    error = result["generation_error"]
    update(span, output={"answer": result.get("answer"),
                         "sources": [s["id"] for s in result["sources"]],
                         "unknown_citations": result["unknown_citations"]},
           level="ERROR" if error else "DEFAULT", status_message=error)
    ev = result["evaluation"]
    if ev and ev["total"]:
        with optional_export():
            for name, value in (("hit", ev["found"] > 0),
                                ("quote_recall", ev["found"] / ev["total"]),
                                ("complete", ev["complete"])):
                span.score_trace(name=name, value=float(value), data_type="NUMERIC")
    with optional_export():
        url = client().get_trace_url(trace_id=span.trace_id)
        if url:
            result["langfuse_url"] = url
