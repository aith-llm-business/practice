"""Проверка только после поиска. Эталонные фразы не передаются модели."""
import json
import re
from unicodedata import normalize

from provider import ROOT


def rows(name):
    return [json.loads(line) for line in (ROOT / "eval" / name).read_text(encoding="utf-8").splitlines()]


QUESTIONS = {row["id"]: row for row in rows("questions.jsonl")}
QUOTES = {row["id"]: row["evidence"] for row in rows("quotes.jsonl")}


def evaluate(qid, sources):
    checks = []
    for item in QUOTES[qid]:
        # Допускаем новую нарезку внутри документа. Чужая копия того же текста не засчитывается.
        doc = item["source"].split(":")[0]
        expr = r"\s+".join(map(re.escape, normalize("NFC", item["quote"]).split()))
        hits = [s["id"] for s in sources if s["id"].split(":")[0] == doc
                and re.search(expr, normalize("NFC", s["text"]), re.IGNORECASE)]
        checks.append(dict(item, hits=hits))
    found = sum(bool(c["hits"]) for c in checks)
    return dict(found=found, total=len(checks), complete=found == len(checks), checks=checks)
