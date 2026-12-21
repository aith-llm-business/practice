"""Локальный API учётных систем учебного банка «Горизонт»."""
import json
from copy import deepcopy
from datetime import datetime, timedelta
from pathlib import Path
from secrets import compare_digest, token_urlsafe
from threading import RLock
from typing import Annotated, Literal

from fastapi import APIRouter, FastAPI, Header, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).parent
NOW = datetime(2026, 12, 14, 12)
INITIAL = json.loads((ROOT / "clients.json").read_text(encoding="utf-8"))
clients = deepcopy(INITIAL)
lock = RLock()
staff_key = token_urlsafe(24)
app = FastAPI(title="Горизонт · API банка", description=(
    "14 декабря 2026, 12:00 МСК. Суммы в копейках. Запись проходит согласование."
))
accounts = APIRouter(prefix="/clients/{client_id}/accounts/{account_id}")


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)


Identifier = Annotated[str, Field(min_length=1, max_length=32)]


class Change(Input):
    target_id: Identifier
    field: Literal["limit_minor", "ends_on", "status"]
    value: int | str


class Case(Input):
    queue: Literal["transfers", "disputes", "atm"]
    reason: Literal["delay", "recall", "duplicate", "no_cash"]
    entry_ids: list[Identifier] = Field(min_length=1, max_length=2)
    proof_id: Identifier | None = None


def customer(client_id, account_id=None):
    c = clients.get(client_id)
    if c is None or (account_id is not None and c["account"]["id"] != account_id):
        raise HTTPException(404, "not_found")
    return c


def row(rows, key):
    for record in rows:
        if record["id"] == key:
            return record
    raise HTTPException(404, "not_found")


def require(condition, code):
    if not condition:
        raise HTTPException(409, code)


@app.get("/clients/{client_id}/accounts", summary="Счета клиента")
def list_accounts(client_id: str):
    with lock:
        c = customer(client_id)
        return dict(client_id=client_id, name=c["name"], now_msk=NOW.isoformat(),
                    items=[deepcopy(c["account"])])


@accounts.get("/cards", summary="Карты счёта")
def list_cards(client_id: str, account_id: str):
    with lock:
        return deepcopy(customer(client_id, account_id)["cards"])


@accounts.get("/settings", summary="Настройки счёта и подписки")
def list_settings(client_id: str, account_id: str):
    with lock:
        return deepcopy(customer(client_id, account_id)["settings"])


@accounts.get("/entries", summary="Журнал операций")
def list_entries(client_id: str, account_id: str,
                 kind: Literal["purchase", "refund", "salary", "transfer", "withdrawal"] | None = None,
                 card_id: str | None = None, offset: int = Query(0, ge=0), limit: int = Query(5, ge=1, le=10)):
    """Сортировка по убыванию at. Фильтры применяются до разбиения на страницы."""
    with lock:
        c = customer(client_id, account_id)
        if card_id is not None:
            row(c["cards"], card_id)
        entries = [e for e in c["entries"] if (kind is None or e["type"] == kind)
                   and (card_id is None or e["card_id"] == card_id)]
        end = offset + limit
        return dict(items=deepcopy(entries[offset:end]), next_offset=end if end < len(entries) else None)


@accounts.get("/requests", summary="Реестр заявок и решений")
def list_requests(client_id: str, account_id: str):
    with lock:
        return deepcopy(customer(client_id, account_id)["requests"])


def change_target(c, change):
    if change.field == "limit_minor":
        target = row(c["settings"], change.target_id)
        require(target["category"] == "purchase", "invalid_target")
        if not isinstance(change.value, int) or change.value <= 0:
            raise HTTPException(422, "invalid_value")
        require(change.value != target["limit_minor"], "unchanged")
    elif change.field == "ends_on":
        target = row(c["settings"], change.target_id)
        require(target["category"] == "sms", "invalid_target")
        require(target["enabled"] and not target["ends_on"], "invalid_state")
        # CARD-05. Оплаченный месяц заканчивается 31 декабря.
        require(change.value == "2026-12-31", "invalid_period")
    elif change.value == "blocked":
        target = row(c["cards"], change.target_id)
        require(target["type"] == "plastic" and target["status"] == "active", "invalid_state")
    elif change.value == "cancelled":
        target = row(c["entries"], change.target_id)
        require(target["type"] == "transfer" and target["status"] == "scheduled", "invalid_state")
    else:
        raise HTTPException(422, "invalid_value")
    return target


def validate_case(c, case):
    ids = set(case.entry_ids)
    require(len(ids) == len(case.entry_ids), "duplicate_id")
    entries = [row(c["entries"], key) for key in case.entry_ids]
    require(not any(r["resource"] == "cases" and r["status"] == "approved"
                    and ids.intersection(r["body"]["entry_ids"]) for r in c["requests"]), "case_exists")
    first = entries[0]
    if case.reason == "duplicate":
        require(case.queue == "disputes" and len(entries) == 2, "invalid_case")
        require(first.get("order_id") and all(
            e["type"] == "purchase" and e["status"] == "posted"
            and e.get("order_id") == first["order_id"] and e["amount_minor"] == first["amount_minor"]
            for e in entries), "incompatible_entries")
        require(case.proof_id and all(e.get("proof_id") == case.proof_id for e in entries), "invalid_proof")
        return
    require(len(entries) == 1 and case.proof_id is None, "invalid_case")
    if case.reason == "no_cash":
        require(case.queue == "atm" and first["type"] == "withdrawal"
                and first["status"] == "debited", "invalid_case")
        require(first.get("address") and first.get("at") and first.get("amount_minor"), "incomplete_entry")
        return
    require(case.queue == "transfers" and first["type"] == "transfer", "invalid_case")
    if case.reason == "delay":
        require(first["status"] == "processing" and
                NOW - datetime.fromisoformat(first["at"]) > timedelta(hours=24), "invalid_state")
    else:
        require(first["status"] == "executed", "invalid_state")


def enqueue(c, client_id, resource, data):
    require(all(r["status"] != "pending" for r in c["requests"]), "pending_request")
    draft = dict(id=token_urlsafe(9), client_id=client_id, account_id=c["account"]["id"],
                 resource=resource, body=data.model_dump(exclude_none=True), status="pending")
    c["requests"].append(draft)
    return {"id": draft["id"], "status": draft["status"]}


@accounts.post("/changes", status_code=202, summary="Заявка на изменение поля")
def create_change(client_id: str, account_id: str, data: Change):
    with lock:
        c = customer(client_id, account_id)
        change_target(c, data)
        return enqueue(c, client_id, "changes", data)


@accounts.post("/cases", status_code=202, summary="Заявка на регистрацию обращения")
def create_case(client_id: str, account_id: str, data: Case):
    with lock:
        c = customer(client_id, account_id)
        validate_case(c, data)
        return enqueue(c, client_id, "cases", data)


app.include_router(accounts)


class Decision(Input):
    action: Literal["list", "approve", "reject", "reset"]
    draft_id: str | None = None


@app.get("/", include_in_schema=False)
def desk():
    return FileResponse(ROOT / "staff.html")


@app.post("/staff", include_in_schema=False)
def decide(data: Decision, x_staff_key: str = Header(default="")):
    if not compare_digest(x_staff_key.encode(), staff_key.encode()):
        raise HTTPException(403, "Откройте ссылку сотрудника из терминала")
    with lock:
        if data.action == "reset":
            clients.clear()
            clients.update(deepcopy(INITIAL))
            return {"status": "reset"}
        pending = [r for c in clients.values() for r in c["requests"] if r["status"] == "pending"]
        if data.action == "list":
            return deepcopy(pending)
        draft = next((r for r in pending if r["id"] == data.draft_id), None)
        require(draft, "Черновик уже обработан или отсутствует")
        c = customer(draft["client_id"], draft["account_id"])
        if data.action == "approve":
            if draft["resource"] == "changes":
                change = Change(**draft["body"])
                change_target(c, change)[change.field] = change.value
            else:
                validate_case(c, Case(**draft["body"]))
                draft.update(case_id="R-" + draft["id"], registered=NOW.date().isoformat())
        draft["status"] = "approved" if data.action == "approve" else "rejected"
        return deepcopy(draft)
