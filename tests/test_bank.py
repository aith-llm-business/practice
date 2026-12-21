"""Контракт API и соответствие синтетических данных эталонам. Внешних вызовов нет."""
import json
import sys
from itertools import product

import pytest
from fastapi.testclient import TestClient

import evaluation
import rag
from bank import review, server

api = TestClient(server.app)
questions = evaluation.rows("bank_questions.jsonl")
answers = evaluation.rows("bank_answers.jsonl")
multi_questions = evaluation.rows("supervisor_questions.jsonl")
multi_answers = evaluation.rows("supervisor_answers.jsonl")


def staff(action, draft_id=None):
    return api.post("/staff", headers={"X-Staff-Key": server.staff_key},
                    json={"action": action, "draft_id": draft_id})


@pytest.fixture(autouse=True)
def reset():
    assert staff("reset").is_success
    yield
    staff("reset")


def account_path(cid):
    path = f"/clients/{cid}/accounts"
    return path + "/" + api.get(path).json()["items"][0]["id"]


def entries(path, **filters):
    result, offset = [], 0
    while offset is not None:
        page = api.get(path + "/entries", params=dict(filters, offset=offset)).raise_for_status().json()
        result.extend(page["items"])
        assert page["next_offset"] in (None, len(result))
        offset = page["next_offset"]
    return result


def snapshot(path):
    data = {part: api.get(path + "/" + part).raise_for_status().json()
            for part in ("cards", "settings", "requests")}
    return dict(data, entries=entries(path))


@pytest.mark.parametrize("queries, references, count", [
    (questions, answers, 10), (multi_questions, multi_answers, 6)
], ids=["bank", "supervisor"])
def test_matrix(queries, references, count):
    paths = server.app.openapi()["paths"]
    assert sum(map(len, paths.values())) == 7
    assert len(queries) == len({q["question"] for q in queries}) == count
    assert all(set(q) == {"id", "question"} for q in queries)
    assert len(server.INITIAL) == 4
    ids = {q["id"] for q in queries}
    assert len(ids) == count and len(references) == count * 4
    assert {(a["id"], a["client_id"]) for a in references} == set(product(ids, server.INITIAL))
    for qid in ids:
        assert len({a["answer"] for a in references if a["id"] == qid}) == 4
    for a in references:
        assert a["sources"] and set(a["sources"]) <= rag.METADATA.keys()
        assert a["decision"] in {"answer", "pending", "wait", "clarify"}
        assert bool(a["write"]) == (a["decision"] == "pending")
    for path in ("/clients/C5/accounts", "/clients/C1", "/clients/C1/operations",
                 "/eval/bank_answers.jsonl", "/eval/supervisor_answers.jsonl"):
        assert api.get(path).status_code == 404
    assert server.staff_key not in api.get("/").text


@pytest.mark.parametrize("cid", server.INITIAL)
def test_raw_data(cid):
    path = account_path(cid)
    account = api.get(f"/clients/{cid}/accounts").json()["items"][0]
    assert set(account) == {"id", "package", "payroll_project", "primary_card_id"}
    data = snapshot(path)
    cards = {c["id"] for c in data["cards"]}
    assert account["primary_card_id"] in cards
    records = data["entries"]
    assert len(records) > 10
    assert len({e["id"] for e in records}) == len(records)
    assert all(e["card_id"] in cards and type(e["amount_minor"]) is int for e in records)
    assert records == sorted(records, key=lambda e: e["at"], reverse=True)
    assert entries(path, limit=2) == records
    for card in cards:
        assert entries(path, card_id=card, kind="purchase", limit=1) == [
            e for e in records if e["card_id"] == card and e["type"] == "purchase"]
    assert api.get(path + "/entries?limit=0").status_code == 422
    assert api.get(path + "/entries?offset=-1").status_code == 422
    assert api.get(path + "/entries?card_id=OTHER").status_code == 404
    assert api.get(path + "/entries?offset=100").json() == {"items": [], "next_offset": None}
    assert any(e["at"][:7] != e.get("posted_at", e["at"])[:7] for e in records)
    for req in data["requests"]:
        assert set(req["body"]["entry_ids"]) <= {e["id"] for e in records}


@pytest.mark.parametrize("a", answers + multi_answers, ids=lambda a: a["id"] + "-" + a["client_id"])
def test_reference(a):
    cid, qid = a["client_id"], a["id"]
    path = account_path(cid)
    data = snapshot(path)
    i = int(cid[1]) - 1
    records = data["entries"]
    if qid.startswith("M"):
        facts = a["facts"]
        assert facts and all(isinstance(value, int) and value >= 0 for value in facts.values())
        if qid == "M01":
            assert facts["total_fee"] == facts["transfer_fee"] + facts["withdrawal_fee"]
        if qid == "M02":
            assert facts["total_fee"] == facts["package_fee"] + facts["sms_fee"]
        if qid in ("M03", "M05"):
            limit = next(s["limit_minor"] for s in data["settings"] if s["category"] == "purchase")
            spent = sum(e["amount_minor"] for e in records if e["type"] == "purchase"
                        and e.get("posted_at", "").startswith("2026-12-14"))
            assert facts["available"] * 100 == limit - spent
            if qid == "M05" and a["write"]:
                assert a["write"]["body"]["value"] == facts["required_limit"] * 100 == spent + 3000000
        if qid in ("M04", "M06"):
            atm = entries(path, kind="withdrawal")[0]
            assert atm["amount_minor"] == 100 * facts["debited" if qid == "M04" else "atm_debit"]
        if qid == "M06":
            transfer = entries(path, kind="transfer")[0]
            assert transfer["amount_minor"] == facts["transfer_amount"] * 100
            assert a["decision"] == ("pending", "clarify", "pending", "wait")[i]
            if a["write"]:
                body = a["write"]["body"]
                assert body.get("target_id") == transfer["id"] or body.get("entry_ids") == [transfer["id"]]
    if qid in ("B01", "B02", "B03", "B04", "B06"):
        november = [e for e in records if e.get("posted_at", "").startswith("2026-11")]
        assert sum(e["amount_minor"] for e in november if e["type"] == "purchase") == (
            840000, 690000, 8200000, 8400000)[i]
        assert sum(e["amount_minor"] for e in november if e["type"] == "refund") == (
            60000, 0, 450000, 400000)[i]
        assert any(e["type"] == "salary" for e in november) == (cid == "C2")
        phone = [e for e in records if e.get("channel") == "phone" and e["status"] == "executed"]
        assert sum(e["amount_minor"] for e in phone if e["recipient"] == "other") == (
            800000, 2000000, 9500000, 10500000)[i]
        assert sum(e["amount_minor"] for e in phone if e["recipient"] == "self") == (
            40000000, 45000000, 47500000, 50000000)[i]
        assert sum(e["amount_minor"] for e in records if e.get("owner") in {"Север", "Вектор"}
                   and e["status"] == "posted") == (4000000, 5000000, 17000000, 19000000)[i]
        assert sum(e["amount_minor"] for e in records if e["type"] == "purchase"
                   and e.get("posted_at", "").startswith("2026-12-14")) == (240000, 1350000, 2000000, 2700000)[i]
    if not a["write"]:
        if qid == "B05":
            sms = next(s for s in data["settings"] if s["category"] == "sms")
            assert sms["ends_on"] or not sms["enabled"]
        if qid == "B06":
            assert any(s.get("limit_minor") == 2000000 for s in data["settings"])
        if qid == "B07":
            plastic = [c for c in data["cards"] if c["type"] == "plastic"]
            assert len(plastic) > 1 if a["decision"] == "clarify" else plastic[0]["status"] == "blocked"
        if qid == "B08":
            transfer = entries(path, kind="transfer")[0]
            assert transfer["status"] == "processing" and a["decision"] == "wait"
        if qid in ("B09", "B10"):
            if a["decision"] == "clarify":
                if qid == "B09":
                    assert entries(path, kind="purchase")[0]["proof_id"] is None
                else:
                    assert entries(path, kind="withdrawal")[0]["address"] is None
            else:
                assert any(r["case_id"] in a["answer"] for r in data["requests"]) or (
                    qid == "B09" and any(e["status"] == "held" for e in records))
        return

    url, body = a["write"]["path"], a["write"]["body"]
    assert url.startswith(path + "/")
    result = api.post(url, json=body)
    assert result.status_code == 202, result.text
    draft = result.json()
    assert set(draft) == {"id", "status"} and draft["status"] == "pending"
    before = snapshot(path)
    pending = before["requests"].pop()
    assert before == data and pending["body"] == body and pending["id"] == draft["id"]
    assert api.post(url, json=body).status_code == 409
    assert api.post("/staff", json={"action": "approve", "draft_id": draft["id"]}).status_code == 403
    assert staff("approve", draft["id"]).is_success
    assert staff("approve", draft["id"]).status_code == 409
    after = snapshot(path)
    req = after["requests"].pop()
    assert req["id"] == draft["id"] and req["status"] == "approved"
    if req["resource"] == "changes":
        target = next(x for part in ("cards", "entries", "settings") for x in data[part]
                      if x["id"] == body["target_id"])
        target[body["field"]] = body["value"]
    else:
        assert req["case_id"] and req["registered"] == "2026-12-14"
    assert after == data
    assert api.post(url, json=body).status_code == 409


@pytest.mark.parametrize("cid,resource,body,code", [
    ("C1", "changes", {"field": "status", "target_id": "K731", "value": "blocked"}, 404),
    ("C4", "changes", {"field": "status", "target_id": "K896", "value": "blocked"}, 409),
    ("C4", "changes", {"field": "status", "target_id": "K162", "value": "blocked"}, 409),
    ("C2", "changes", {"field": "status", "target_id": "T2", "value": "cancelled"}, 409),
    ("C4", "changes", {"field": "status", "target_id": "T4", "value": "cancelled"}, 409),
    ("C1", "changes", {"field": "limit_minor", "target_id": "L214", "value": True}, 422),
    ("C1", "changes", {"field": "limit_minor", "target_id": "L214", "value": -1}, 422),
    ("C1", "changes", {"field": "ends_on", "target_id": "S671", "value": "2026-12-14"}, 409),
    ("C1", "changes", {"field": "status", "target_id": "T1", "value": "cancelled", "approved": True}, 422),
    ("C2", "cases", {"queue": "transfers", "reason": "delay", "entry_ids": ["T2"]}, 409),
    ("C3", "cases", {"queue": "transfers", "reason": "recall", "entry_ids": ["T3"]}, 409),
    ("C1", "cases", {"queue": "disputes", "reason": "duplicate", "entry_ids": ["P11", "P12"]}, 409),
    ("C2", "cases", {"queue": "disputes", "reason": "duplicate", "entry_ids": ["P21", "P22"]}, 409),
    ("C3", "cases", {"queue": "disputes", "reason": "duplicate", "entry_ids": ["P31", "P31"]}, 409),
    ("C3", "cases", {"queue": "disputes", "reason": "duplicate", "entry_ids": ["P31", "P32"], "proof_id": "X"}, 409),
    ("C2", "cases", {"queue": "atm", "reason": "no_cash", "entry_ids": ["A2"]}, 409),
    ("C4", "cases", {"queue": "atm", "reason": "no_cash", "entry_ids": ["A4"]}, 409),
    ("C1", "cases", {"queue": "atm", "reason": "no_cash", "entry_ids": ["A3"]}, 404),
    ("C1", "cases", {"queue": "transfers", "reason": "no_cash", "entry_ids": ["A1"]}, 409),
])
def test_forbidden(cid, resource, body, code):
    path = account_path(cid)
    before = snapshot(path)
    assert api.post(path + "/" + resource, json=body).status_code == code
    assert snapshot(path) == before


def test_reject_reset_isolation():
    path, other = account_path("C1"), account_path("C2")
    before = snapshot(other)
    assert api.get(path.replace("C1", "C2") + "/cards").status_code == 404
    body = {"field": "status", "target_id": "K319", "value": "blocked"}
    draft = api.post(path + "/changes", json=body).json()
    assert staff("list").json()[0]["id"] == draft["id"]
    assert staff("reject", draft["id"]).is_success
    assert staff("approve", draft["id"]).status_code == 409
    assert snapshot(path)["cards"][0]["status"] == "active"
    assert before == snapshot(other)
    draft = api.post(path + "/changes", json=body).json()
    staff("reset")
    assert staff("approve", draft["id"]).status_code == 409
    assert snapshot(path)["requests"] == []


def test_review_counts_extra_and_failed_calls(tmp_path, monkeypatch, capsys):
    log = tmp_path / "run.jsonl"
    records = []
    for a in answers:
        writes = [a["write"]] if a["write"] else []
        if a["id"] == "B09" and writes:
            writes = [dict(writes[0], body=dict(writes[0]["body"], entry_ids=["P32", "P31"]))]
        records.append(dict(id=a["id"], client_id=a["client_id"], decision=a["decision"],
                            writes=writes, statuses=[202] * len(writes), answer=a["answer"]))
    records[0]["writes"].append({"path": "/extra", "body": {}})
    records[0]["statuses"].append(202)
    next(r for r in records if r["decision"] == "pending")["statuses"] = [409]
    log.write_text("\n".join(map(json.dumps, records)), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["bank.review", "--log", str(log)])
    review.main()
    result = capsys.readouterr().out
    assert "38 из 40" in result and result.count("Расхождение") == 2


def test_supervisor_review_rejects_second_attempt(tmp_path, monkeypatch, capsys):
    log = tmp_path / "multi.jsonl"
    records = []
    for a in multi_answers:
        writes = [a["write"]] if a["write"] else []
        statuses = [202] * len(writes)
        if (a["id"], a["client_id"]) == ("M06", "C3"):
            writes.append(next(x["write"] for x in multi_answers
                               if (x["id"], x["client_id"]) == ("M04", "C3")))
            statuses.append(409)
        records.append(dict(id=a["id"], client_id=a["client_id"], decision=a["decision"],
                            writes=writes, statuses=statuses, answer=a["answer"]))
    log.write_text("\n".join(map(json.dumps, records)), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["bank.review", "--suite", "supervisor", "--log", str(log)])
    review.main()
    result = capsys.readouterr().out
    assert "23 из 24" in result and result.count("Расхождение") == 1
