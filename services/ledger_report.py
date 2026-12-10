import io
import math
import re
from datetime import datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

DEFAULT_ACTIVITY_PAGE_SIZE = 10
GREECE_TZ = ZoneInfo("Europe/Athens")

import pandas as pd

CASHFLOW_INDICATOR = "custom-a462rgbzo"
CASHFLOW_FORM_URL_TEMPLATE = (
    "https://prop360.pro/en/dashboard/forms/custom-a462rgbzo/{cashflow_id}"
)

FIELD_PROPERTY = "field-1757605637506-70de9chi5"
FIELD_DATE = "field-1757605069078-p5plna7qr"
FIELD_DESCRIPTION = "field-1757605219384-fikyy3d7u"
FIELD_AMOUNT = "field-1757605508754-uea4iadqd"
FIELD_DEBIT_CREDIT = "field-1757605718340-ue95ozr9u"
FIELD_PAYMENT_DIRECTION = "field-1783088283028-kwkardhwn"
FIELD_CATEGORY = "field-1780751488281-e84mgqaeo"
FIELD_INVEST_GREECE_NOTES = "field-1757605632930-2hfg96qgr"
FIELD_INVOICE_SOURCE = "field-1783317314494-7wrh0uzes"
FIELD_CASHFLOW_CONTACT = "field-1761124961032-67lj21506"
FIELD_DOCUMENT_TYPE = "field-1758699529035-xp7lumgx5"
FIELD_TRX_RECEIVER = "field-1758478869002-dpm43pot3"
FIELD_TRX_SENDER = "field-1757605635397-x9kecghp5"  # Trx Sender (Who pays the money)
FIELD_TRX_REF_NO = "field-1757604618017-q2mtvmiqp"
FIELD_INVOICE_ISSUER = "field-1763025141515-wp3fyie36"
FIELD_INVOICE_RECIPIENT = "field-1763025146443-1t1qiizo0"

GROUP_TYPE_PROPERTY = "property"
GROUP_TYPE_CONTACT = "contact"

# Setting keys that control which cashflow fields can attach a contact/property.
MATCH_FIELD_CONTACT = "contact"
MATCH_FIELD_PROPERTY = "property"
MATCH_FIELD_INVOICE_ISSUER = "invoiceIssuer"
MATCH_FIELD_INVOICE_RECIPIENT = "invoiceRecipient"
MATCH_FIELD_TRX_SENDER = "trxSender"
MATCH_FIELD_TRX_RECEIVER = "trxReceiver"

MATCH_FIELD_OPTIONS: dict[str, dict[str, str]] = {
    MATCH_FIELD_CONTACT: {
        "field": FIELD_CASHFLOW_CONTACT,
        "mode": "pid",
        "label": "Contact",
        "group": GROUP_TYPE_CONTACT,
    },
    MATCH_FIELD_INVOICE_ISSUER: {
        "field": FIELD_INVOICE_ISSUER,
        "mode": "name",
        "label": "Invoice issuer",
        "group": GROUP_TYPE_CONTACT,
    },
    MATCH_FIELD_INVOICE_RECIPIENT: {
        "field": FIELD_INVOICE_RECIPIENT,
        "mode": "name",
        "label": "Invoice recipient",
        "group": GROUP_TYPE_CONTACT,
    },
    MATCH_FIELD_TRX_SENDER: {
        "field": FIELD_TRX_SENDER,
        "mode": "pid",
        "label": "Trx sender",
        "group": GROUP_TYPE_CONTACT,
    },
    MATCH_FIELD_TRX_RECEIVER: {
        "field": FIELD_TRX_RECEIVER,
        "mode": "pid",
        "label": "Trx receiver",
        "group": GROUP_TYPE_CONTACT,
    },
    MATCH_FIELD_PROPERTY: {
        "field": FIELD_PROPERTY,
        "mode": "pid",
        "label": "Property",
        "group": GROUP_TYPE_PROPERTY,
    },
}
ALLOWED_MATCH_FIELDS = frozenset(MATCH_FIELD_OPTIONS)
CONTACT_MATCH_FIELD_KEYS = frozenset(
    k for k, meta in MATCH_FIELD_OPTIONS.items() if meta["group"] == GROUP_TYPE_CONTACT
)
PROPERTY_MATCH_FIELD_KEYS = frozenset(
    k for k, meta in MATCH_FIELD_OPTIONS.items() if meta["group"] == GROUP_TYPE_PROPERTY
)

LEDGER_TYPE_OUR = "our"
LEDGER_TYPE_MY = "my"  # Client's Ledger (API value kept as "my")
LEDGER_TYPE_LABELS = {
    LEDGER_TYPE_OUR: "Our Ledger (Solomon)",
    LEDGER_TYPE_MY: "Client's Ledger",
}
THIRD_PARTY_INVOICE = "third party invoice"
CATEGORY_ACCRUAL = "accrual"
SIDE_DEBIT = "debit"  # left
SIDE_CREDIT = "credit"  # right

# Company accounts that receive/send money (Solomon Deco/United/Partners, KNS, Kostas)
OUR_COMPANY_PIDS = frozenset(
    {
        "8723074685083902",  # Solomon Deco
        "1411189864006583",  # Solomon United
        "4045235964447361",  # Solomon Partners
        "5488201415824626",  # KNS
        "9608276816853062",  # Kostas
    }
)
# Client's Ledger incoming receivers (sheet lists these four; no Kostas)
CLIENT_PAYMENT_RECEIVER_PIDS = frozenset(
    {
        "8723074685083902",  # Solomon Deco
        "1411189864006583",  # Solomon United
        "4045235964447361",  # Solomon Partners
        "5488201415824626",  # KNS
    }
)
# Invoice Source values that mean "our company" on Solomon ledger
OUR_COMPANY_INVOICE_SOURCES = frozenset(
    {
        "solomon invoice",
        "partners",
    }
)
# Accrual document types shown on Client's Ledger (left)
CLIENT_LEDGER_ACCRUAL_DOC_TYPES = frozenset(
    {
        "water bill",
        "electricity bill",
        "expense list",
    }
)

ACTIVITY_INDICATOR = "custom-wyey07pb7"
ACTIVITY_FORM_URL_TEMPLATE = (
    "https://prop360.pro/en/dashboard/forms/custom-wyey07pb7/{activity_id}"
)
FIELD_ACTIVITY_DATE = "field-1760213127501-vd61epis6"
FIELD_ACTIVITY_DESCRIPTION = "field-1760213212062-ask5v2fuy"
ACTIVITY_PROPERTY_FIELDS = (
    "field-1760213192233-byk1fbajy",
    "field-1762112936496-lcg46gwiy",
    "field-1762112987608-45lv27qbc",
    "field-1764147281268-oqtfditkd",
    "field-1764147283488-svx61v7j3",
    "field-1764147285842-qbxk0iz1e",
)
ACTIVITY_CLIENT_FIELDS = (
    "field-1760213170764-fhjgcg5u0",
    "field-1762112354057-0rwwvsbo0",
    "field-1762112414711-wp3hdmt1n",
    "field-1764147273289-bqudbub97",
    "field-1764147276663-da6q4ymmr",
    "field-1764147278883-5oxys6rmc",
)


def normalize_piped_field(value: Any) -> str | None:
    return normalize_property_field(value)


def extract_piped_id(piped_field: Any) -> str | None:
    return extract_property_id(piped_field)


def piped_field_regex(piped_id: str) -> str:
    return property_field_regex(piped_id)


def extract_piped_label(piped_field: Any, piped_id: str | None = None) -> str | None:
    return extract_property_name(piped_field, piped_id)


def normalize_property_field(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def extract_property_id(property_field: Any) -> str | None:
    text = normalize_property_field(property_field)
    if not text:
        return None
    if "|" in text:
        prop_id = text.rsplit("|", 1)[-1].strip()
        return prop_id or None
    return text


def _clean_property_name_display(name: str) -> str:
    """Normalize whitespace and literal \\n from property label text."""
    cleaned = name.replace("\\n", " ").replace("\r", " ").replace("\n", " ")
    return " ".join(cleaned.split()).strip()


def extract_property_name(
    property_field: Any, property_id: str | None = None
) -> str | None:
    text = normalize_property_field(property_field)
    if not text:
        return None

    if property_id:
        pid = str(property_id).strip()
        for separator in ("|", "｜", "¦"):
            marker = f"{separator}{pid}"
            idx = text.rfind(marker)
            if idx != -1:
                name = _clean_property_name_display(text[:idx])
                if name:
                    return name

        match = re.search(
            rf"[\|｜¦]\s*{re.escape(pid)}\s*$",
            text,
            flags=re.DOTALL,
        )
        if match:
            name = _clean_property_name_display(text[: match.start()])
            if name:
                return name
        return None

    if "|" in text:
        name = _clean_property_name_display(text.rsplit("|", 1)[0])
        if not name:
            return None
        if property_id and name.replace(" ", "") == str(property_id).replace(" ", ""):
            return None
        return name

    if property_id and text.replace(" ", "") == str(property_id).replace(" ", ""):
        return None
    if text.isdigit():
        return None
    return _clean_property_name_display(text) or None


def property_field_regex(property_id: str) -> str:
    escaped = re.escape(property_id)
    return rf"(?:\s|\\n|\r|\n)*\|\s*{escaped}\s*$"


def _norm_match_text(value: Any) -> str:
    text = str(value or "").strip()
    text = text.replace("İ", "I").replace("ı", "i")
    return text.casefold()


def normalize_match_fields(
    values: Any, allowed: frozenset[str] | None = None
) -> list[str]:
    allowed_keys = allowed or ALLOWED_MATCH_FIELDS
    if values is None:
        return []
    if isinstance(values, str):
        values = [values]
    out: list[str] = []
    seen: set[str] = set()
    for raw in values or []:
        key = str(raw or "").strip()
        if key not in allowed_keys or key in seen:
            continue
        seen.add(key)
        out.append(key)
    return out


def default_match_fields_for_group(group_type: str) -> list[str]:
    if group_type == GROUP_TYPE_CONTACT:
        return [MATCH_FIELD_CONTACT]
    return [MATCH_FIELD_PROPERTY]


def resolve_match_fields(
    setting: dict | None, group_type: str
) -> list[str]:
    """
    Fields used to attach a cashflow to the queried contact or property.
    Contact and property lists are stored separately on the setting.
    """
    group_type = str(group_type or "").strip().lower()
    setting = setting or {}

    if group_type == GROUP_TYPE_CONTACT:
        selected = normalize_match_fields(
            setting.get("contactMatchFields"), CONTACT_MATCH_FIELD_KEYS
        )
        if not selected and setting.get("matchFields"):
            selected = normalize_match_fields(
                setting.get("matchFields"), CONTACT_MATCH_FIELD_KEYS
            )
        return selected or [MATCH_FIELD_CONTACT]

    selected = normalize_match_fields(
        setting.get("propertyMatchFields"), PROPERTY_MATCH_FIELD_KEYS
    )
    if not selected and setting.get("matchFields"):
        selected = normalize_match_fields(
            setting.get("matchFields"), PROPERTY_MATCH_FIELD_KEYS
        )
    return selected or [MATCH_FIELD_PROPERTY]


def _name_field_matches(field_value: Any, group_name: str) -> bool:
    hay = _norm_match_text(field_value)
    needle = _norm_match_text(group_name)
    if not hay or not needle or len(needle) < 2:
        return False
    return needle in hay or hay in needle


def cashflow_matches_group(
    data: dict,
    *,
    group_type: str,
    group_id: str,
    match_fields: list[str],
    group_name: str = "",
) -> bool:
    """True if any configured match field links this cashflow to the group."""
    group_id = str(group_id or "").strip()
    if not group_id:
        return False

    for key in match_fields:
        meta = MATCH_FIELD_OPTIONS.get(key)
        if not meta:
            continue
        raw = data.get(meta["field"])
        if meta["mode"] == "pid":
            if extract_piped_id(raw) == group_id:
                return True
        elif group_name and _name_field_matches(raw, group_name):
            return True
    return False


def build_match_field_query_clauses(
    *,
    group_type: str,
    group_id: str,
    match_fields: list[str],
    group_name: str = "",
) -> list[dict]:
    """Mongo $or clauses for the configured match fields."""
    group_id = str(group_id or "").strip()
    clauses: list[dict] = []
    for key in match_fields:
        meta = MATCH_FIELD_OPTIONS.get(key)
        if not meta:
            continue
        field_key = f"data.{meta['field']}"
        if meta["mode"] == "pid":
            clauses.append({field_key: {"$regex": piped_field_regex(group_id)}})
        elif group_name.strip():
            clauses.append(
                {
                    field_key: {
                        "$regex": re.escape(group_name.strip()),
                        "$options": "i",
                    }
                }
            )
    if not clauses:
        # Safety fallback to legacy behaviour.
        if group_type == GROUP_TYPE_CONTACT:
            clauses.append(
                {
                    f"data.{FIELD_CASHFLOW_CONTACT}": {
                        "$regex": piped_field_regex(group_id)
                    }
                }
            )
        else:
            clauses.append(
                {f"data.{FIELD_PROPERTY}": {"$regex": piped_field_regex(group_id)}}
            )
    return clauses


def _pick_longer_property_name(current: str, candidate: str | None) -> str:
    if not candidate:
        return current
    if len(candidate) > len(current):
        return candidate
    return current


PROPERTY_TITLE_FIELD = "field-1741536181001-wd8it2quy"


async def _collect_property_name_from_docs(
    cursor, property_id: str, best: str
) -> str:
    async for doc in cursor:
        data = doc.get("data") or {}
        name = extract_property_name(data.get(FIELD_PROPERTY), property_id)
        best = _pick_longer_property_name(best, name)

        if not best:
            title = normalize_property_field(data.get(PROPERTY_TITLE_FIELD))
            if title and not title.isdigit():
                best = _pick_longer_property_name(
                    best, _clean_property_name_display(title.split("-")[0])
                )
    return best


async def lookup_property_name(prop_db, property_id: str) -> str:
    """Find the longest property name from any formdata referencing this property id."""
    field_regex = {f"data.{FIELD_PROPERTY}": {"$regex": property_field_regex(property_id)}}
    best = ""

    for query in (
        {"status": "active", **field_regex},
        field_regex,
    ):
        cursor = prop_db.formdatas.find(
            query, {f"data.{FIELD_PROPERTY}": 1, f"data.{PROPERTY_TITLE_FIELD}": 1}
        ).sort("_id", -1).limit(200)
        best = await _collect_property_name_from_docs(cursor, property_id, best)
        if best:
            return best

    try:
        pid_float = float(property_id)
        for indicator in ("properties", CASHFLOW_INDICATOR):
            doc = await prop_db.formdatas.find_one(
                {"pid": pid_float, "indicator": indicator},
                {f"data.{FIELD_PROPERTY}": 1, f"data.{PROPERTY_TITLE_FIELD}": 1},
            )
            if not doc:
                continue
            data = doc.get("data") or {}
            best = _pick_longer_property_name(
                best,
                extract_property_name(data.get(FIELD_PROPERTY), property_id),
            )
            title = normalize_property_field(data.get(PROPERTY_TITLE_FIELD))
            if title and not title.isdigit():
                best = _pick_longer_property_name(
                    best, _clean_property_name_display(title.split("-")[0])
                )
            if best:
                return best
    except ValueError:
        pass

    # Last resort: any document whose property field contains this id
    cursor = prop_db.formdatas.find(
        {f"data.{FIELD_PROPERTY}": {"$regex": re.escape(property_id)}},
        {f"data.{FIELD_PROPERTY}": 1},
    ).sort("_id", -1).limit(200)
    return await _collect_property_name_from_docs(cursor, property_id, best)


def parse_amount(value: Any) -> float:
    if value is None:
        return 0.0
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace(",", ".")
    if not text:
        return 0.0
    try:
        return float(text)
    except ValueError:
        return 0.0


def parse_sort_datetime(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        dt = value
    else:
        text = str(value).strip()
        if not text:
            return None
        try:
            dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def format_date(value: Any) -> str:
    parsed = parse_sort_datetime(value)
    if parsed:
        return parsed.astimezone(GREECE_TZ).strftime("%d-%m-%Y")
    text = str(value).strip() if value is not None else ""
    return text[:10] if len(text) >= 10 else text


def normalize_debit_credit(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in {"debit", "dr", "d"}:
        return SIDE_DEBIT
    if text in {"credit", "cr", "c"}:
        return SIDE_CREDIT
    if "debit" in text:
        return SIDE_DEBIT
    if "credit" in text:
        return SIDE_CREDIT
    return None


def _payment_direction_text(value: Any) -> str:
    return str(value or "").strip().lower()


def is_incoming_payment(value: Any) -> bool:
    return "incoming" in _payment_direction_text(value)


def is_outgoing_payment(value: Any) -> bool:
    return "outgoing" in _payment_direction_text(value)


def normalize_payment_direction(value: Any) -> str | None:
    """Map Incoming/Outgoing Payment for Our Ledger (debit=left, credit=right)."""
    if is_incoming_payment(value):
        return SIDE_DEBIT
    if is_outgoing_payment(value):
        return SIDE_CREDIT
    return None


def is_accrual_category(value: Any) -> bool:
    return str(value or "").strip().lower() == CATEGORY_ACCRUAL


def is_third_party_invoice(value: Any) -> bool:
    text = str(value or "").strip().lower()
    return text == THIRD_PARTY_INVOICE


def is_client_invoice(invoice_source: Any) -> bool:
    """Non-empty invoice source that is not a third-party supplier invoice."""
    text = str(invoice_source or "").strip()
    if not text:
        return False
    return not is_third_party_invoice(text)


def is_zero_amount(amount: float) -> bool:
    return abs(float(amount or 0)) < 1e-9


def is_our_company_pid(pid: str | None) -> bool:
    return bool(pid) and str(pid).strip() in OUR_COMPANY_PIDS


def is_client_payment_receiver_pid(pid: str | None) -> bool:
    return bool(pid) and str(pid).strip() in CLIENT_PAYMENT_RECEIVER_PIDS


def is_our_company_invoice_source(invoice_source: Any) -> bool:
    """Solomon Invoice / Partners, or invoice source text containing a company PID."""
    text = str(invoice_source or "").strip()
    if not text:
        return False
    lowered = text.lower()
    if lowered in OUR_COMPANY_INVOICE_SOURCES:
        return True
    return any(pid in text for pid in OUR_COMPANY_PIDS)


def matches_client_ledger_accrual_doc(document_type: Any, description: Any) -> bool:
    """Water Bill / Electricity Bill / Expense List — match Document Type."""
    doc = str(document_type or "").strip().lower()
    desc = str(description or "").strip().lower()
    if doc in CLIENT_LEDGER_ACCRUAL_DOC_TYPES:
        return True
    for label in CLIENT_LEDGER_ACCRUAL_DOC_TYPES:
        if label == desc or label in desc:
            return True
    return False


def flip_ledger_side(side: str | None) -> str | None:
    if side == SIDE_DEBIT:
        return SIDE_CREDIT
    if side == SIDE_CREDIT:
        return SIDE_DEBIT
    return None


def trx_ref_is_present(trx_ref_nr: Any) -> bool:
    return bool(str(trx_ref_nr or "").strip())


def resolve_client_match_contact_id(
    *,
    cashflow_contact: Any,
    query_contact_id: str | None,
) -> str:
    """Contact id that must match Trx Sender for payment inclusion rules."""
    if query_contact_id:
        return str(query_contact_id).strip()
    return (extract_piped_id(cashflow_contact) or "").strip()


def is_qualified_incoming_to_company(
    *,
    payment_direction: Any,
    trx_receiver: Any,
    trx_sender: Any,
    trx_ref_nr: Any,
    match_contact_id: str,
    allowed_receiver_pids: frozenset[str],
) -> bool:
    """
    Incoming payment where:
    - receiver is one of our company accounts
    - trx sender (who pays) matches the client contact id
    - trx ref is not empty
    """
    if not is_incoming_payment(payment_direction):
        return False
    if not trx_ref_is_present(trx_ref_nr):
        return False
    if not match_contact_id:
        return False
    receiver_id = extract_piped_id(trx_receiver)
    sender_id = extract_piped_id(trx_sender)
    if not receiver_id or receiver_id not in allowed_receiver_pids:
        return False
    return sender_id == match_contact_id


def normalize_ledger_type(value: Any) -> str:
    text = str(value or "").strip().lower()
    if text in (LEDGER_TYPE_OUR, LEDGER_TYPE_MY):
        return text
    raise ValueError("ledgerType must be 'our' or 'my'")


def resolve_our_ledger_side(
    *,
    payment_direction: Any,
    category: Any,
    amount: float,
    invoice_source: Any = None,
    document_type: Any = None,
    description: Any = None,
    trx_receiver: Any = None,
    trx_sender: Any = None,
    trx_ref_nr: Any = None,
    cashflow_contact: Any = None,
    query_contact_id: str | None = None,
) -> str | None:
    """
    Our Ledger (Solomon) — our_ledger_solomon.xlsx + clarifications:
    - Qualified incoming (company receiver + sender=client + ref) → left
    - Outgoing with trx sender = our company → right
    - Third-party accruals/invoices → left
    - Our-company invoices (Solomon Invoice / Partners / company PID) → right
    - Other non-third-party invoices → left
    - Plain accruals → left
    - Zero excluded; negatives flip side
    """
    if is_zero_amount(amount):
        return None

    base_side: str | None = None
    doc_type = str(document_type or "").strip().lower()
    match_contact_id = resolve_client_match_contact_id(
        cashflow_contact=cashflow_contact,
        query_contact_id=query_contact_id,
    )

    if is_incoming_payment(payment_direction):
        if is_qualified_incoming_to_company(
            payment_direction=payment_direction,
            trx_receiver=trx_receiver,
            trx_sender=trx_sender,
            trx_ref_nr=trx_ref_nr,
            match_contact_id=match_contact_id,
            allowed_receiver_pids=OUR_COMPANY_PIDS,
        ):
            base_side = SIDE_DEBIT
    elif is_outgoing_payment(payment_direction):
        sender_id = extract_piped_id(trx_sender)
        if is_our_company_pid(sender_id):
            base_side = SIDE_CREDIT
    elif is_accrual_category(category):
        if is_our_company_invoice_source(invoice_source):
            base_side = SIDE_CREDIT
        elif is_third_party_invoice(invoice_source):
            base_side = SIDE_DEBIT
        elif is_client_invoice(invoice_source):
            # Any other non-third-party invoice source → left
            base_side = SIDE_DEBIT
        elif doc_type == "invoice" and not str(invoice_source or "").strip():
            base_side = SIDE_DEBIT
        elif not str(invoice_source or "").strip():
            base_side = SIDE_DEBIT

    if base_side and amount < 0:
        return flip_ledger_side(base_side)
    return base_side


def resolve_client_ledger_side(
    *,
    payment_direction: Any,
    category: Any,
    amount: float,
    invoice_source: Any = None,
    document_type: Any = None,
    description: Any = None,
    trx_receiver: Any = None,
    trx_sender: Any = None,
    trx_ref_nr: Any = None,
    cashflow_contact: Any = None,
    query_contact_id: str | None = None,
) -> str | None:
    """
    Client's Ledger — ledger_rules.xlsx + clarifications:
    - Qualified incoming (company receiver + sender=client + ref) → right
    - Outgoing with trx sender = client + ref → right
    - Skip incoming when trx sender is our company and receiver empty/≠ query
    - Invoice + Accrual + non-third-party → left
    - Water/Electricity/Expense List accruals → left
    - Third-party invoices and zeros excluded
    """
    if is_zero_amount(amount):
        return None

    if is_third_party_invoice(invoice_source):
        return None

    match_contact_id = resolve_client_match_contact_id(
        cashflow_contact=cashflow_contact,
        query_contact_id=query_contact_id,
    )
    query_id = str(query_contact_id).strip() if query_contact_id else ""
    sender_id = extract_piped_id(trx_sender)
    receiver_id = extract_piped_id(trx_receiver)

    if is_incoming_payment(payment_direction) and amount > 0:
        # Skip: our company paid, and receiver empty or not the queried contact
        if is_our_company_pid(sender_id):
            if not receiver_id or (query_id and receiver_id != query_id):
                return None

        if is_qualified_incoming_to_company(
            payment_direction=payment_direction,
            trx_receiver=trx_receiver,
            trx_sender=trx_sender,
            trx_ref_nr=trx_ref_nr,
            match_contact_id=match_contact_id,
            allowed_receiver_pids=CLIENT_PAYMENT_RECEIVER_PIDS,
        ):
            return SIDE_CREDIT
        return None

    if (
        is_outgoing_payment(payment_direction)
        and amount > 0
        and match_contact_id
        and sender_id == match_contact_id
        and trx_ref_is_present(trx_ref_nr)
    ):
        return SIDE_CREDIT

    doc_type = str(document_type or "").strip().lower()
    if (
        amount > 0
        and is_accrual_category(category)
        and doc_type == "invoice"
        and is_client_invoice(invoice_source)
    ):
        return SIDE_DEBIT

    if (
        amount > 0
        and is_accrual_category(category)
        and matches_client_ledger_accrual_doc(document_type, description)
    ):
        return SIDE_DEBIT

    return None


def _placement(side: str | None) -> dict | None:
    if not side:
        return None
    return {"side": side, "ruleId": None, "ruleLabel": None}


def resolve_ledger_side(
    *,
    payment_direction: Any,
    debit_credit: Any,
    category: Any,
    amount: float,
    invoice_source: Any = None,
    document_type: Any = None,
    description: Any = None,
    trx_receiver: Any = None,
    trx_sender: Any = None,
    trx_ref_nr: Any = None,
    cashflow_contact: Any = None,
    query_contact_id: str | None = None,
    ledger_type: str = LEDGER_TYPE_OUR,
    setting: dict | None = None,
) -> dict | None:
    """
    Resolve which ledger side a cashflow belongs on.

    Returns {"side", "ruleId", "ruleLabel"} or None.
    ruleId/ruleLabel are set only when a ledger setting rule matched.
    """
    if setting is not None:
        from services.ledger_settings import evaluate_setting_side

        return evaluate_setting_side(
            setting,
            payment_direction=payment_direction,
            category=category,
            amount=amount,
            invoice_source=invoice_source,
            document_type=document_type,
            description=description,
            trx_receiver=trx_receiver,
            trx_sender=trx_sender,
            trx_ref_nr=trx_ref_nr,
            cashflow_contact=cashflow_contact,
            query_contact_id=query_contact_id,
        )

    ledger_type = normalize_ledger_type(ledger_type)
    if ledger_type == LEDGER_TYPE_MY:
        return _placement(
            resolve_client_ledger_side(
                payment_direction=payment_direction,
                category=category,
                amount=amount,
                invoice_source=invoice_source,
                document_type=document_type,
                description=description,
                trx_receiver=trx_receiver,
                trx_sender=trx_sender,
                trx_ref_nr=trx_ref_nr,
                cashflow_contact=cashflow_contact,
                query_contact_id=query_contact_id,
            )
        )
    return _placement(
        resolve_our_ledger_side(
            payment_direction=payment_direction,
            category=category,
            amount=amount,
            invoice_source=invoice_source,
            document_type=document_type,
            description=description,
            trx_receiver=trx_receiver,
            trx_sender=trx_sender,
            trx_ref_nr=trx_ref_nr,
            cashflow_contact=cashflow_contact,
            query_contact_id=query_contact_id,
        )
    )


def ledger_type_label(ledger_type: str) -> str:
    return LEDGER_TYPE_LABELS[normalize_ledger_type(ledger_type)]


def doc_matches_property_id(data: dict, property_id: str) -> bool:
    pid = str(property_id).strip()
    for field in ACTIVITY_PROPERTY_FIELDS:
        if extract_piped_id(data.get(field)) == pid:
            return True
    return False


def doc_matches_contact_id(data: dict, contact_id: str) -> bool:
    cid = str(contact_id).strip()
    for field in ACTIVITY_CLIENT_FIELDS:
        if extract_piped_id(data.get(field)) == cid:
            return True
    return False


def doc_matches_group(data: dict, group_type: str, group_id: str) -> bool:
    if group_type == GROUP_TYPE_CONTACT:
        return doc_matches_contact_id(data, group_id)
    return doc_matches_property_id(data, group_id)


def parse_activity_document(doc: dict) -> dict | None:
    data = doc.get("data") or {}
    description = str(data.get(FIELD_ACTIVITY_DESCRIPTION) or "").strip()
    if not description:
        return None

    activity_date = data.get(FIELD_ACTIVITY_DATE)
    activity_id = str(doc.get("_id", ""))
    return {
        "id": activity_id,
        "date": format_date(activity_date),
        "description": description,
        "_sort_date": activity_date,
    }


def paginate_activities(
    activities: list[dict], page: int, page_size: int
) -> dict[str, Any]:
    total_count = len(activities)
    page_size = max(1, page_size)
    total_pages = max(1, math.ceil(total_count / page_size)) if total_count else 1
    page = max(1, min(page, total_pages))
    start = (page - 1) * page_size
    end = start + page_size

    return {
        "rows": activities[start:end],
        "page": page,
        "pageSize": page_size,
        "totalCount": total_count,
        "totalPages": total_pages,
    }


async def fetch_activities(prop_db, group_type: str, group_id: str) -> list[dict]:
    group_id = str(group_id).strip()
    regex = piped_field_regex(group_id)
    if group_type == GROUP_TYPE_CONTACT:
        match_fields = ACTIVITY_CLIENT_FIELDS
    else:
        match_fields = ACTIVITY_PROPERTY_FIELDS

    query = {
        "indicator": ACTIVITY_INDICATOR,
        "status": "active",
        "$or": [{f"data.{field}": {"$regex": regex}} for field in match_fields],
    }

    cursor = prop_db.formdatas.find(query).sort("_id", -1)
    activities = []
    seen_ids: set[str] = set()

    async for doc in cursor:
        doc_id = str(doc.get("_id", ""))
        if doc_id in seen_ids:
            continue

        data = doc.get("data") or {}
        if not doc_matches_group(data, group_type, group_id):
            continue

        seen_ids.add(doc_id)

        parsed = parse_activity_document(doc)
        if parsed:
            activities.append(parsed)

    activities.sort(
        key=lambda row: parse_sort_datetime(row.get("_sort_date"))
        or datetime.min.replace(tzinfo=timezone.utc),
        reverse=True,
    )
    return [
        {
            "id": row.get("id", ""),
            "date": row["date"],
            "description": row["description"],
            "url": (
                ACTIVITY_FORM_URL_TEMPLATE.format(activity_id=row["id"])
                if row.get("id")
                else ""
            ),
        }
        for row in activities
    ]


def parse_cashflow_document(
    doc: dict,
    *,
    ledger_type: str = LEDGER_TYPE_OUR,
    skip_third_party_invoices: bool | None = None,
    query_contact_id: str | None = None,
    setting: dict | None = None,
) -> dict | None:
    ledger_type = normalize_ledger_type(ledger_type)
    # Settings excludeRules own third-party filtering when a setting is applied.
    if skip_third_party_invoices is None:
        skip_third_party_invoices = (
            setting is None and ledger_type == LEDGER_TYPE_MY
        )

    data = doc.get("data") or {}
    if skip_third_party_invoices and is_third_party_invoice(
        data.get(FIELD_INVOICE_SOURCE)
    ):
        return None

    amount = parse_amount(data.get(FIELD_AMOUNT))
    placement = resolve_ledger_side(
        payment_direction=data.get(FIELD_PAYMENT_DIRECTION),
        debit_credit=data.get(FIELD_DEBIT_CREDIT),
        category=data.get(FIELD_CATEGORY),
        amount=amount,
        invoice_source=data.get(FIELD_INVOICE_SOURCE),
        document_type=data.get(FIELD_DOCUMENT_TYPE),
        description=data.get(FIELD_DESCRIPTION),
        trx_receiver=data.get(FIELD_TRX_RECEIVER),
        trx_sender=data.get(FIELD_TRX_SENDER),
        trx_ref_nr=data.get(FIELD_TRX_REF_NO),
        cashflow_contact=data.get(FIELD_CASHFLOW_CONTACT),
        query_contact_id=query_contact_id,
        ledger_type=ledger_type,
        setting=setting,
    )
    if not placement:
        return None

    entry_type = placement.get("side")
    if not entry_type:
        return None

    cashflow_date = data.get(FIELD_DATE)
    cashflow_id = str(doc.get("_id", ""))
    return {
        "id": cashflow_id,
        "date": format_date(cashflow_date),
        "description": str(data.get(FIELD_DESCRIPTION) or "").strip(),
        "category": str(data.get(FIELD_CATEGORY) or "").strip(),
        "investGreeceNotes": str(data.get(FIELD_INVEST_GREECE_NOTES) or "").strip(),
        "amount": amount,
        "type": entry_type,
        "ruleId": placement.get("ruleId"),
        "ruleLabel": placement.get("ruleLabel"),
        "_sort_date": cashflow_date,
        "url": (
            CASHFLOW_FORM_URL_TEMPLATE.format(cashflow_id=cashflow_id)
            if cashflow_id
            else ""
        ),
    }


def _transaction_sort_key(row: dict) -> datetime:
    return parse_sort_datetime(row.get("_sort_date")) or datetime.min.replace(
        tzinfo=timezone.utc
    )


def build_ledger(transactions: list[dict]) -> dict:
    debit_rows = []
    credit_rows = []

    for tx in sorted(transactions, key=_transaction_sort_key, reverse=True):
        row = {
            "id": tx.get("id", ""),
            "date": tx["date"],
            "description": tx["description"],
            "category": tx.get("category", ""),
            "investGreeceNotes": tx.get("investGreeceNotes", ""),
            "amount": tx["amount"],
            "url": tx.get("url", ""),
            "ruleId": tx.get("ruleId"),
            "ruleLabel": tx.get("ruleLabel"),
        }
        if tx["type"] == SIDE_DEBIT:
            debit_rows.append(row)
        else:
            credit_rows.append(row)

    debit_sum = round(sum(row["amount"] for row in debit_rows), 2)
    credit_sum = round(sum(row["amount"] for row in credit_rows), 2)

    return {
        "propertyId": None,
        "propertyName": None,
        "debit": {
            "transactions": debit_rows,
            "sum": debit_sum,
        },
        "credit": {
            "transactions": credit_rows,
            "sum": credit_sum,
        },
    }


def format_euro_amount(amount: float) -> str:
    value = round(float(amount or 0), 2)
    formatted = f"{abs(value):,.2f}"
    return f"€{formatted}"


def build_client_ledger_summary(ledger: dict) -> dict:
    """
    Client's Ledger closing statement:
    invoices (debit/left) minus payments sent (credit/right).
    """
    total_invoices = round(float(ledger.get("debit", {}).get("sum") or 0), 2)
    total_sent = round(float(ledger.get("credit", {}).get("sum") or 0), 2)
    outstanding = round(total_invoices - total_sent, 2)

    lines = [
        f"You have sent us {format_euro_amount(total_sent)}.",
        f"Your total invoices and charges amount to {format_euro_amount(total_invoices)}.",
        f"Your outstanding balance is {format_euro_amount(outstanding)}.",
    ]
    if outstanding > 0:
        lines.append(f"You owe {format_euro_amount(outstanding)} to us.")
    elif outstanding < 0:
        lines.append(
            f"We owe you {format_euro_amount(abs(outstanding))}."
        )
    else:
        lines.append("You owe €0.00 to us.")

    return {
        "totalSent": total_sent,
        "totalInvoices": total_invoices,
        "outstandingBalance": outstanding,
        "lines": lines,
        "note": "\n\n".join(lines),
    }



async def _collect_contact_name_from_docs(cursor, contact_id: str, best: str) -> str:
    cid = str(contact_id).strip()
    async for doc in cursor:
        data = doc.get("data") or {}
        for field in ACTIVITY_CLIENT_FIELDS + (FIELD_CASHFLOW_CONTACT,):
            raw = data.get(field)
            if extract_piped_id(raw) != cid:
                continue
            name = extract_piped_label(raw, contact_id)
            best = _pick_longer_property_name(best, name)
    return best


async def lookup_contact_name(prop_db, contact_id: str) -> str:
    contact_id = str(contact_id).strip()
    regex = piped_field_regex(contact_id)
    best = ""
    projection = {f"data.{field}": 1 for field in ACTIVITY_CLIENT_FIELDS}
    projection[f"data.{FIELD_CASHFLOW_CONTACT}"] = 1

    for query in (
        {
            "status": "active",
            "indicator": ACTIVITY_INDICATOR,
            "$or": [{f"data.{field}": {"$regex": regex}} for field in ACTIVITY_CLIENT_FIELDS],
        },
        {
            "status": "active",
            "indicator": CASHFLOW_INDICATOR,
            f"data.{FIELD_CASHFLOW_CONTACT}": {"$regex": regex},
        },
    ):
        cursor = prop_db.formdatas.find(query, projection).sort("_id", -1).limit(200)
        best = await _collect_contact_name_from_docs(cursor, contact_id, best)
        if best:
            return best

    cursor = prop_db.formdatas.find(
        {
            "$or": [
                {f"data.{field}": {"$regex": re.escape(contact_id)}}
                for field in ACTIVITY_CLIENT_FIELDS
            ]
            + [{f"data.{FIELD_CASHFLOW_CONTACT}": {"$regex": re.escape(contact_id)}}]
        },
        projection,
    ).sort("_id", -1).limit(200)
    return await _collect_contact_name_from_docs(cursor, contact_id, best)


async def lookup_group_name(prop_db, group_type: str, group_id: str) -> str:
    if group_type == GROUP_TYPE_CONTACT:
        return await lookup_contact_name(prop_db, group_id)
    return await lookup_property_name(prop_db, group_id)


async def fetch_cashflow_transactions(
    prop_db,
    group_type: str,
    group_id: str,
    *,
    ledger_type: str = LEDGER_TYPE_OUR,
    setting: dict | None = None,
) -> tuple[list[dict], str]:
    ledger_type = normalize_ledger_type(ledger_type)
    group_id = str(group_id).strip()
    match_fields = resolve_match_fields(setting, group_type)
    query_contact_id = group_id if group_type == GROUP_TYPE_CONTACT else None

    # Name needed for invoice issuer/recipient matching when grouping by contact.
    group_name = await lookup_group_name(prop_db, group_type, group_id)
    needs_name = any(
        MATCH_FIELD_OPTIONS.get(k, {}).get("mode") == "name" for k in match_fields
    )
    match_name = group_name if (group_type == GROUP_TYPE_CONTACT and needs_name) else ""

    query = {
        "indicator": CASHFLOW_INDICATOR,
        "status": "active",
        "$or": build_match_field_query_clauses(
            group_type=group_type,
            group_id=group_id,
            match_fields=match_fields,
            group_name=match_name,
        ),
    }

    cursor = prop_db.formdatas.find(query).sort("_id", -1)
    transactions = []

    async for doc in cursor:
        data = doc.get("data") or {}
        if group_type == GROUP_TYPE_CONTACT:
            group_name = _pick_longer_property_name(
                group_name,
                extract_piped_label(data.get(FIELD_CASHFLOW_CONTACT), group_id),
            )
        else:
            group_name = _pick_longer_property_name(
                group_name,
                extract_piped_label(data.get(FIELD_PROPERTY), group_id),
            )

        if not cashflow_matches_group(
            data,
            group_type=group_type,
            group_id=group_id,
            match_fields=match_fields,
            group_name=match_name or group_name,
        ):
            continue

        parsed = parse_cashflow_document(
            doc,
            ledger_type=ledger_type,
            query_contact_id=query_contact_id,
            setting=setting,
        )
        if parsed:
            transactions.append(parsed)

    return transactions, group_name


def _apply_group_metadata(ledger: dict, group_type: str, group_id: str, group_name: str) -> dict:
    ledger["groupType"] = group_type
    ledger["groupId"] = group_id
    ledger["groupName"] = group_name
    ledger["propertyId"] = group_id if group_type == GROUP_TYPE_PROPERTY else None
    ledger["propertyName"] = group_name if group_type == GROUP_TYPE_PROPERTY else None
    ledger["contactId"] = group_id if group_type == GROUP_TYPE_CONTACT else None
    ledger["contactName"] = group_name if group_type == GROUP_TYPE_CONTACT else None
    return ledger


async def fetch_ledger_report(
    prop_db,
    group_type: str,
    group_id: str,
    activity_page: int = 1,
    activity_page_size: int = DEFAULT_ACTIVITY_PAGE_SIZE,
    include_all_activities: bool = False,
    ledger_type: str = LEDGER_TYPE_OUR,
    setting: dict | None = None,
) -> dict:
    group_type = str(group_type).strip().lower()
    group_id = str(group_id).strip()
    ledger_type = normalize_ledger_type(ledger_type)
    if group_type not in (GROUP_TYPE_PROPERTY, GROUP_TYPE_CONTACT):
        raise ValueError("groupType must be 'property' or 'contact'")
    if not group_id:
        raise ValueError("groupId is required")

    transactions, group_name = await fetch_cashflow_transactions(
        prop_db,
        group_type,
        group_id,
        ledger_type=ledger_type,
        setting=setting,
    )
    all_activities = await fetch_activities(prop_db, group_type, group_id)

    ledger = build_ledger(transactions)
    ledger = _apply_group_metadata(ledger, group_type, group_id, group_name)
    ledger["ledgerType"] = ledger_type
    ledger["ledgerLabel"] = ledger_type_label(ledger_type)
    if setting:
        ledger["settingId"] = setting.get("id")
        ledger["settingName"] = setting.get("name")
    ledger["transactionCount"] = len(transactions)
    ledger["activityCount"] = len(all_activities)
    if ledger_type == LEDGER_TYPE_MY:
        ledger["summary"] = build_client_ledger_summary(ledger)
    if include_all_activities:
        ledger["activities"] = {
            "rows": all_activities,
            "page": 1,
            "pageSize": len(all_activities) or DEFAULT_ACTIVITY_PAGE_SIZE,
            "totalCount": len(all_activities),
            "totalPages": 1,
        }
    else:
        ledger["activities"] = paginate_activities(
            all_activities, activity_page, activity_page_size
        )
    return ledger


async def fetch_ledger_for_property(
    prop_db,
    property_id: str,
    activity_page: int = 1,
    activity_page_size: int = DEFAULT_ACTIVITY_PAGE_SIZE,
    include_all_activities: bool = False,
) -> dict:
    """Backward-compatible wrapper for property-scoped ledger."""
    return await fetch_ledger_report(
        prop_db,
        GROUP_TYPE_PROPERTY,
        property_id,
        activity_page=activity_page,
        activity_page_size=activity_page_size,
        include_all_activities=include_all_activities,
    )


def build_ledger_excel(ledger: dict) -> bytes:
    debit_rows = ledger["debit"]["transactions"]
    credit_rows = ledger["credit"]["transactions"]
    max_len = max(len(debit_rows), len(credit_rows), 0)

    group_type = ledger.get("groupType") or ""
    group_id = ledger.get("groupId") or ""
    group_name = ledger.get("groupName") or ""
    ledger_label = ledger.get("ledgerLabel") or ledger_type_label(
        ledger.get("ledgerType") or LEDGER_TYPE_OUR
    )

    excel_width = 13
    rows: list[list[Any]] = [
        ["Ledger", ledger_label] + [""] * (excel_width - 2),
        ["Group Type", group_type] + [""] * (excel_width - 2),
        ["Group ID", group_id] + [""] * (excel_width - 2),
        ["Group Name", group_name] + [""] * (excel_width - 2),
        [""] * excel_width,
        [
            "Date",
            "Link",
            "Transaction Description",
            "Category",
            "İnvestgreece notes",
            "Amount",
            "",
            "Date",
            "Link",
            "Transaction Description",
            "Category",
            "İnvestgreece notes",
            "Amount",
        ],
        [
            "DEBIT",
            "",
            "",
            "",
            "",
            "",
            "CREDIT",
            "",
            "",
            "",
            "",
            "",
            "",
        ],
    ]

    for index in range(max_len):
        debit = debit_rows[index] if index < len(debit_rows) else {}
        credit = credit_rows[index] if index < len(credit_rows) else {}
        rows.append(
            [
                debit.get("date", ""),
                debit.get("url", ""),
                debit.get("description", ""),
                debit.get("category", ""),
                debit.get("investGreeceNotes", ""),
                debit.get("amount", ""),
                "",
                credit.get("date", ""),
                credit.get("url", ""),
                credit.get("description", ""),
                credit.get("category", ""),
                credit.get("investGreeceNotes", ""),
                credit.get("amount", ""),
            ]
        )

    rows.append(
        [
            "",
            "",
            "",
            "Total",
            "",
            ledger["debit"]["sum"],
            "",
            "",
            "",
            "",
            "Total",
            "",
            ledger["credit"]["sum"],
        ]
    )

    summary = ledger.get("summary") or {}
    summary_lines = summary.get("lines") or []
    if summary_lines:
        rows.append([""] * excel_width)
        rows.append(["SUMMARY"] + [""] * (excel_width - 1))
        for line in summary_lines:
            rows.append([line] + [""] * (excel_width - 1))

    activity_rows = ledger.get("activities", {}).get("rows", [])
    rows.append([""] * excel_width)
    rows.append(["ACTIVITIES"] + [""] * (excel_width - 1))
    rows.append(["Date", "Link", "Activity Description"] + [""] * (excel_width - 3))
    for activity in activity_rows:
        rows.append(
            [
                activity.get("date", ""),
                activity.get("url", ""),
                activity.get("description", ""),
            ]
            + [""] * (excel_width - 3)
        )

    sheet_name = ledger_label[:31] if ledger_label else "Ledger"
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        pd.DataFrame(rows).to_excel(
            writer, index=False, header=False, sheet_name=sheet_name
        )
    buffer.seek(0)
    return buffer.getvalue()
