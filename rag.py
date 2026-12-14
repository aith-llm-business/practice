"""Документы банка и вспомогательные функции для поиска."""
import math
from unicodedata import normalize

from pypdf import PdfReader

import provider

BASE = provider.ROOT / "knowledge_base"


def read_sections(path):
    if path.suffix == ".md":
        header, *parts = path.read_text(encoding="utf-8").split("\n## ")
        for n, part in enumerate(parts, 1):
            heading, _, body = part.partition("\n")
            yield n, header.strip(), heading, body.strip()
    elif path.suffix == ".csv":
        lines = path.read_text(encoding="utf-8").splitlines()
        for n, row in enumerate(lines[1:], 2):
            yield n, "", lines[0], row
    elif path.suffix == ".pdf":
        for n, page in enumerate(PdfReader(path).pages, 1):
            yield n, "", f"Страница {n}", page.extract_text().strip()


def load_chunks():
    chunks, metadata = [], {}
    for path in sorted(BASE.rglob("*")):
        if not path.is_file() or path.suffix not in {".md", ".csv", ".pdf"}:
            continue
        code, _, name = normalize("NFC", path.stem).partition(" — ")
        for n, header, heading, body in read_sections(path):
            uid = f"{code}:{n}"
            if uid in metadata:
                raise ValueError(f"Повторный код документа {uid}")
            metadata[uid] = (name, header, heading)
            chunks.append(dict(id=uid, title=code, text=body,
                               path=normalize("NFC", path.relative_to(BASE).as_posix()),
                               url=f"/docs-bank/{code}"))
    return chunks, metadata


CHUNKS, METADATA = load_chunks()


def cosine(a, b):
    if len(a) != len(b):
        raise provider.ProviderError("Размерности эмбеддингов не совпали.")
    length = math.hypot(*a) * math.hypot(*b)
    return sum(x*y for x, y in zip(a, b)) / length if length else 0


def vectors(question, texts):
    """Вектор вопроса и матрица фрагментов в том же порядке, что и texts."""
    return provider.embeddings([question])[0], provider.index_vectors(texts)


def ranked(chunks, scores, k, metric="cos"):
    order = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
    return [dict(chunks[i], score=round(scores[i], 6), metric=metric) for i in order[:k]]
