"""Просмотр эталонов и сверка журнала. Этот модуль запускают только после ответа агента."""
import argparse
import json
from pathlib import Path

EVAL = Path(__file__).resolve().parents[1] / "eval"


def rows(path):
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            yield json.loads(line)


def normalized(write):
    body = dict(write["body"])
    if isinstance(body.get("entry_ids"), list) and all(isinstance(s, str) for s in body["entry_ids"]):
        body["entry_ids"] = sorted(body["entry_ids"])
    if body.get("proof_id") is None:
        body.pop("proof_id", None)
    return json.dumps([write["path"], body], sort_keys=True)


def matches(actual, expected):
    writes = [normalized(expected["write"])] if expected["write"] else []
    return (actual["decision"] == expected["decision"]
            and actual["statuses"] == [202] * len(writes)
            and [normalized(w) for w in actual["writes"]] == writes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["bank", "supervisor"], default="bank",
                        help="Общие или составные обращения")
    parser.add_argument("question", nargs="?", help="Номер вопроса в выбранном наборе")
    parser.add_argument("--log", type=Path, help="Журнал решений в JSONL")
    args = parser.parse_args()
    questions = {q["id"]: q["question"] for q in rows(EVAL / f"{args.suite}_questions.jsonl")}
    answers = {(a["id"], a["client_id"]): a for a in rows(EVAL / f"{args.suite}_answers.jsonl")}
    if args.question and args.question not in questions:
        parser.error(f"Нет вопроса {args.question} в наборе {args.suite}")
    log = {}
    if args.log:
        for record in rows(args.log):
            key = record["id"], record["client_id"]
            if key not in answers or key in log:
                parser.error(f"Неизвестная или повторная пара {key}")
            log[key] = record
    total = correct = seen = 0
    for qid, question in questions.items():
        if args.question and args.question != qid:
            continue
        print(f"\n{qid}  {question}")
        for (number, cid), expected in answers.items():
            if number != qid:
                continue
            total += 1
            if args.log:
                if (qid, cid) not in log:
                    print(f"  {cid}  Нет прогона")
                    continue
                actual = log[qid, cid]
                seen += 1
                ok = matches(actual, expected)
                correct += ok
                print(f"  {cid}  {'Совпало' if ok else 'Расхождение'} · {actual['answer']}")
            write = expected["write"]
            action = f"POST {write['path']} {write['body']}" if write else expected["decision"]
            print(f"  {cid}  {action} · {', '.join(expected['sources'])}\n      {expected['answer']}")
    if args.log:
        print(f"\nПроверено {seen} из {total}. Совпали решение и запросы на запись у {correct} из {seen}.")
        print("Содержание ответа и ссылки проверьте вручную.")


if __name__ == "__main__":
    main()
