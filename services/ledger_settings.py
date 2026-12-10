"""Ledger settings: named rule presets for Solomon / Client ledgers."""

from __future__ import annotations

import re
import secrets
import unicodedata
from datetime import datetime, timezone
from typing import Any

from bson import ObjectId

from services.ledger_report import (
    CLIENT_PAYMENT_RECEIVER_PIDS,
    CONTACT_MATCH_FIELD_KEYS,
    LEDGER_TYPE_MY,
    LEDGER_TYPE_OUR,
    MATCH_FIELD_CONTACT,
    MATCH_FIELD_OPTIONS,
    MATCH_FIELD_PROPERTY,
    OUR_COMPANY_PIDS,
    PROPERTY_MATCH_FIELD_KEYS,
    SIDE_CREDIT,
    SIDE_DEBIT,
    extract_piped_id,
    flip_ledger_side,
    is_zero_amount,
    normalize_ledger_type,
    normalize_match_fields,
    resolve_client_match_contact_id,
)

SETTINGS_COLLECTION = "ledger_settings"
# Bump when sheet-derived default rules change so existing DBs refresh.
DEFAULT_SEED_VERSION = 10

CATEGORY_CONDITION_VALUES = ("accrual", "payment")
PAYMENT_DIRECTION_CONDITION_VALUES = (
    "Incoming Payment",
    "Outgoing Payment",
)

DEFAULT_CONTACT_MATCH_FIELDS = [MATCH_FIELD_CONTACT]
DEFAULT_PROPERTY_MATCH_FIELDS = [MATCH_FIELD_PROPERTY]

# Keys that seed refresh may update only when the setting was never edited by a user.
_SEED_RULE_KEYS = (
    "description",
    "flipOnNegative",
    "excludeZeroAmounts",
    "companyPids",
    "companyAccounts",
    "paymentReceiverPids",
    "paymentReceiverAccounts",
    "excludeRules",
    "leftRules",
    "rightRules",
)

# Labels match our_ledger_solomon.xlsx / ledger_rules.xlsx wording.
KNOWN_COMPANY_LABELS: dict[str, str] = {
    "8723074685083902": "solomon deco",
    "1411189864006583": "solomon united",
    "4045235964447361": "solomon partners",
    "5488201415824626": "kns",
    "9608276816853062": "kostas",
}


def _accounts_from_pids(pids: list[str]) -> list[dict[str, str]]:
    return [
        {"pid": pid, "label": KNOWN_COMPANY_LABELS.get(pid, pid)} for pid in pids
    ]


CONDITION_FIELDS = (
    "paymentDirection",
    "category",
    "documentType",
    "description",
    "invoiceSource",
    "amount",
    "trxReceiver",
    "trxSender",
    "trxRefNr",
)

CONDITION_OPERATORS = (
    "equals",
    "not_equals",
    "contains",
    "not_contains",
    "in",
    "not_in",
    "is_empty",
    "is_present",
    "gt",
    "lt",
    "is_positive",
    "is_negative",
    "pid_in_company",
    "pid_not_in_company",
    "pid_in_payment_receivers",
    "matches_query_contact",
    "not_matches_query_contact",
    "contains_any_company_pid",
    "not_contains_any_company_pid",
)


def _cond(field: str, op: str, value: Any = None) -> dict[str, Any]:
    return {"field": field, "op": op, "value": value}


def _slugify_rule_id(label: str) -> str:
    text = unicodedata.normalize("NFKD", str(label or ""))
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9]+", "-", text).strip("-")
    return text[:48] or "rule"


def _new_rule_id(label: str = "") -> str:
    return f"{_slugify_rule_id(label)}-{secrets.token_hex(3)}"


def _rule(
    label: str,
    conditions: list[dict[str, Any]],
    *,
    rule_id: str | None = None,
) -> dict[str, Any]:
    return {
        "id": str(rule_id or "").strip() or _new_rule_id(label),
        "label": label,
        "conditions": conditions,
    }


def _positive(conditions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [*conditions, _cond("amount", "is_positive")]


def _negative(conditions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [*conditions, _cond("amount", "is_negative")]


def _mirror_opposite_side_rules(
    *,
    left_rules: list[dict[str, Any]],
    right_rules: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Sheet note: negative amounts are depicted on the opposite side.
    For each positive left rule, add a negative right mirror (and vice versa).
    """
    mirrored_left = list(left_rules)
    mirrored_right = list(right_rules)

    for rule in left_rules:
        base_id = str(rule.get("id") or "").strip() or _slugify_rule_id(rule["label"])
        mirrored_right.append(
            _rule(
                f"{rule['label']} with negative amount",
                _negative(
                    [
                        c
                        for c in rule["conditions"]
                        if not (c.get("field") == "amount")
                    ]
                ),
                rule_id=f"{base_id}-negative",
            )
        )
    for rule in right_rules:
        base_id = str(rule.get("id") or "").strip() or _slugify_rule_id(rule["label"])
        mirrored_left.append(
            _rule(
                f"{rule['label']} with negative amount",
                _negative(
                    [
                        c
                        for c in rule["conditions"]
                        if not (c.get("field") == "amount")
                    ]
                ),
                rule_id=f"{base_id}-negative",
            )
        )
    return mirrored_left, mirrored_right


def _default_solomon_setting() -> dict[str, Any]:
    """Defaults from our_ledger_solomon.xlsx (rule-wise, amount sign in rules)."""
    company = sorted(OUR_COMPANY_PIDS)
    company_accounts = _accounts_from_pids(company)

    incoming_left = _rule(
        "Incoming payment",
        _positive(
            [
                _cond("paymentDirection", "contains", "Incoming Payment"),
                _cond("trxReceiver", "pid_in_payment_receivers"),
                _cond("trxSender", "matches_query_contact"),
                _cond("trxRefNr", "is_present"),
            ]
        ),
        rule_id="incoming-payment",
    )
    outgoing_right = _rule(
        "Outgoing payment",
        _positive(
            [
                _cond("paymentDirection", "contains", "Outgoing Payment"),
                _cond("trxSender", "pid_in_company"),
            ]
        ),
        rule_id="outgoing-payment",
    )
    accrual_third_left = _rule(
        "Accrual third party",
        _positive(
            [
                _cond("category", "equals", "accrual"),
                _cond("invoiceSource", "contains", "third party"),
            ]
        ),
        rule_id="accrual-third-party",
    )
    accrual_company_right = _rule(
        "Accrual company invoice source",
        _positive(
            [
                _cond("category", "equals", "accrual"),
                _cond("invoiceSource", "contains_any_company_pid"),
            ]
        ),
        rule_id="accrual-company-invoice-source",
    )
    invoice_other_left = _rule(
        "Invoice accrual all except third party",
        _positive(
            [
                _cond("documentType", "equals", "invoice"),
                _cond("category", "equals", "accrual"),
                _cond("invoiceSource", "not_contains", "third party"),
                _cond("invoiceSource", "not_contains_any_company_pid"),
            ]
        ),
        rule_id="invoice-accrual-except-third-party",
    )
    water_third_left = _rule(
        "Invoice water bill third party",
        _positive(
            [
                _cond("documentType", "equals", "invoice"),
                _cond("category", "equals", "accrual"),
                _cond("description", "contains", "water bill"),
                _cond("invoiceSource", "contains", "third party"),
            ]
        ),
        rule_id="invoice-water-bill-third-party",
    )
    elec_third_left = _rule(
        "Invoice electricity bill third party",
        _positive(
            [
                _cond("documentType", "equals", "invoice"),
                _cond("category", "equals", "accrual"),
                _cond("description", "contains", "electricity bill"),
                _cond("invoiceSource", "contains", "third party"),
            ]
        ),
        rule_id="invoice-electricity-bill-third-party",
    )

    left_rules = [
        incoming_left,
        accrual_third_left,
        invoice_other_left,
        water_third_left,
        elec_third_left,
    ]
    right_rules = [
        outgoing_right,
        accrual_company_right,
    ]
    left_rules, right_rules = _mirror_opposite_side_rules(
        left_rules=left_rules,
        right_rules=right_rules,
    )

    return {
        "name": "Default Solomon Ledger",
        "ledgerType": LEDGER_TYPE_OUR,
        "seedVersion": DEFAULT_SEED_VERSION,
        "description": "Default rules for Our Ledger (Solomon).",
        "flipOnNegative": False,
        "excludeZeroAmounts": True,
        "contactMatchFields": list(DEFAULT_CONTACT_MATCH_FIELDS),
        "propertyMatchFields": list(DEFAULT_PROPERTY_MATCH_FIELDS),
        "companyPids": company,
        "companyAccounts": company_accounts,
        "paymentReceiverPids": company,
        "paymentReceiverAccounts": company_accounts,
        "excludeRules": [],
        "leftRules": left_rules,
        "rightRules": right_rules,
    }


def _default_client_setting() -> dict[str, Any]:
    """Defaults from ledger_rules.xlsx (Client / my ledger)."""
    company = sorted(OUR_COMPANY_PIDS)
    receivers = sorted(CLIENT_PAYMENT_RECEIVER_PIDS)

    return {
        "name": "Default Client Ledger",
        "ledgerType": LEDGER_TYPE_MY,
        "seedVersion": DEFAULT_SEED_VERSION,
        "description": "Default rules for Client's Ledger.",
        "flipOnNegative": False,
        "excludeZeroAmounts": True,
        "contactMatchFields": list(DEFAULT_CONTACT_MATCH_FIELDS),
        "propertyMatchFields": list(DEFAULT_PROPERTY_MATCH_FIELDS),
        "companyPids": company,
        "companyAccounts": _accounts_from_pids(company),
        "paymentReceiverPids": receivers,
        "paymentReceiverAccounts": _accounts_from_pids(receivers),
        "excludeRules": [
            _rule(
                "Third party invoice",
                [
                    _cond("documentType", "equals", "invoice"),
                    _cond("category", "equals", "accrual"),
                    _cond("amount", "is_positive"),
                    _cond("invoiceSource", "contains", "third party"),
                ],
                rule_id="exclude-third-party-invoice",
            ),
            _rule(
                "Incoming from our companies with empty receiver",
                [
                    _cond("paymentDirection", "contains", "Incoming Payment"),
                    _cond("amount", "is_positive"),
                    _cond("trxSender", "pid_in_company"),
                    _cond("trxReceiver", "is_empty"),
                ],
                rule_id="exclude-incoming-company-empty-receiver",
            ),
            _rule(
                "Incoming from our companies when receiver is not the query contact",
                [
                    _cond("paymentDirection", "contains", "Incoming Payment"),
                    _cond("amount", "is_positive"),
                    _cond("trxSender", "pid_in_company"),
                    _cond("trxReceiver", "is_present"),
                    _cond("trxReceiver", "not_matches_query_contact"),
                ],
                rule_id="exclude-incoming-company-other-receiver",
            ),
        ],
        "leftRules": [
            _rule(
                "Invoice accrual all except third party",
                _positive(
                    [
                        _cond("documentType", "equals", "invoice"),
                        _cond("category", "equals", "accrual"),
                        _cond("invoiceSource", "not_contains", "third party"),
                        _cond("invoiceSource", "is_present"),
                    ]
                ),
                rule_id="client-invoice-accrual-except-third-party",
            ),
            _rule(
                "Water bill",
                _positive(
                    [
                        _cond("category", "equals", "accrual"),
                        _cond("documentType", "equals", "water bill"),
                    ]
                ),
                rule_id="client-water-bill",
            ),
            _rule(
                "Electricity bill",
                _positive(
                    [
                        _cond("category", "equals", "accrual"),
                        _cond("documentType", "equals", "electricity bill"),
                    ]
                ),
                rule_id="client-electricity-bill",
            ),
            _rule(
                "Expense list",
                _positive(
                    [
                        _cond("category", "equals", "accrual"),
                        _cond("documentType", "equals", "expense list"),
                    ]
                ),
                rule_id="client-expense-list",
            ),
            _rule(
                "Water bill in description",
                _positive(
                    [
                        _cond("category", "equals", "accrual"),
                        _cond("description", "contains", "water bill"),
                    ]
                ),
                rule_id="client-water-bill-description",
            ),
            _rule(
                "Electricity bill in description",
                _positive(
                    [
                        _cond("category", "equals", "accrual"),
                        _cond("description", "contains", "electricity bill"),
                    ]
                ),
                rule_id="client-electricity-bill-description",
            ),
            _rule(
                "Expense list in description",
                _positive(
                    [
                        _cond("category", "equals", "accrual"),
                        _cond("description", "contains", "expense list"),
                    ]
                ),
                rule_id="client-expense-list-description",
            ),
        ],
        "rightRules": [
            _rule(
                "Incoming payment",
                _positive(
                    [
                        _cond("paymentDirection", "contains", "Incoming Payment"),
                        _cond("trxReceiver", "pid_in_payment_receivers"),
                        _cond("trxSender", "matches_query_contact"),
                        _cond("trxRefNr", "is_present"),
                    ]
                ),
                rule_id="client-incoming-payment",
            ),
            _rule(
                "Outgoing payment by client",
                _positive(
                    [
                        _cond("paymentDirection", "contains", "Outgoing Payment"),
                        _cond("trxSender", "matches_query_contact"),
                        _cond("trxRefNr", "is_present"),
                    ]
                ),
                rule_id="client-outgoing-payment-by-client",
            ),
        ],
    }


DEFAULT_SETTINGS: list[dict[str, Any]] = [
    _default_solomon_setting(),
    _default_client_setting(),
]


def _normalize_pid_list(values: Any) -> list[str]:
    if values is None:
        return []
    if isinstance(values, str):
        values = [v.strip() for v in values.replace(",", "\n").splitlines()]
    out: list[str] = []
    seen: set[str] = set()
    for raw in values:
        if isinstance(raw, dict):
            pid = str(raw.get("pid") or "").strip()
        else:
            pid = str(raw or "").strip()
            if "|" in pid:
                pid = pid.rsplit("|", 1)[-1].strip()
        if not pid or pid in seen:
            continue
        seen.add(pid)
        out.append(pid)
    return out


def _normalize_accounts(
    accounts: Any = None, pids: Any = None
) -> list[dict[str, str]]:
    """Build [{pid, label}] from account objects and/or bare PID lists."""
    out: list[dict[str, str]] = []
    seen: set[str] = set()

    def add(pid: str, label: str | None = None) -> None:
        pid = str(pid or "").strip()
        if not pid or pid in seen:
            return
        seen.add(pid)
        cleaned_label = str(label or "").strip()
        if not cleaned_label or cleaned_label == pid:
            cleaned_label = KNOWN_COMPANY_LABELS.get(pid, pid)
        out.append({"pid": pid, "label": cleaned_label})

    if isinstance(accounts, list):
        for item in accounts:
            if isinstance(item, dict):
                add(item.get("pid"), item.get("label"))
            else:
                add(item)

    for pid in _normalize_pid_list(pids):
        add(pid)

    return out


def _normalize_condition(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError("Each condition must be an object.")
    field = str(raw.get("field") or "").strip()
    op = str(raw.get("op") or "").strip()
    if field not in CONDITION_FIELDS:
        raise ValueError(f"Unsupported condition field: {field}")
    if op not in CONDITION_OPERATORS:
        raise ValueError(f"Unsupported condition operator: {op}")
    value = raw.get("value")
    if op in ("in", "not_in"):
        if isinstance(value, str):
            value = [v.strip() for v in value.split(",") if v.strip()]
        elif value is None:
            value = []
        elif not isinstance(value, list):
            value = [value]
        value = [str(v).strip() for v in value if str(v).strip()]
    return {"field": field, "op": op, "value": value}


def _normalize_rules(raw_rules: Any, *, label: str) -> list[dict[str, Any]]:
    if raw_rules is None:
        return []
    if not isinstance(raw_rules, list):
        raise ValueError(f"{label} must be a list.")
    rules: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for item in raw_rules:
        if not isinstance(item, dict):
            raise ValueError(f"Each {label} entry must be an object.")
        conditions_raw = item.get("conditions") or []
        if not isinstance(conditions_raw, list) or not conditions_raw:
            raise ValueError(f"Each {label} rule needs at least one condition.")
        rule_label = str(item.get("label") or "").strip()
        rule_id = str(item.get("id") or "").strip()
        if not rule_id or rule_id in seen_ids:
            rule_id = _new_rule_id(rule_label)
        seen_ids.add(rule_id)
        rules.append(
            {
                "id": rule_id,
                "label": rule_label,
                "conditions": [_normalize_condition(c) for c in conditions_raw],
            }
        )
    return rules


def _backfill_rule_ids(rules: Any) -> tuple[list[dict[str, Any]], bool]:
    """Ensure every rule has a stable id. Returns (rules, changed)."""
    if not isinstance(rules, list):
        return [], False
    out: list[dict[str, Any]] = []
    changed = False
    seen_ids: set[str] = set()
    for item in rules:
        if not isinstance(item, dict):
            changed = True
            continue
        rule = dict(item)
        rule_id = str(rule.get("id") or "").strip()
        if not rule_id or rule_id in seen_ids:
            rule["id"] = _new_rule_id(str(rule.get("label") or ""))
            changed = True
        seen_ids.add(str(rule["id"]))
        out.append(rule)
    return out, changed


def normalize_setting_payload(
    payload: dict[str, Any], *, partial: bool = False
) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("Payload must be an object.")

    fields: dict[str, Any] = {}

    if "name" in payload or not partial:
        name = str(payload.get("name") or "").strip()
        if not name:
            raise ValueError("name is required.")
        fields["name"] = name

    if "ledgerType" in payload or not partial:
        fields["ledgerType"] = normalize_ledger_type(payload.get("ledgerType"))

    if "description" in payload or not partial:
        fields["description"] = str(payload.get("description") or "").strip()

    if "flipOnNegative" in payload or not partial:
        fields["flipOnNegative"] = bool(payload.get("flipOnNegative", False))

    if "excludeZeroAmounts" in payload or not partial:
        fields["excludeZeroAmounts"] = bool(
            payload.get("excludeZeroAmounts", True)
        )

    if (
        "contactMatchFields" in payload
        or "matchFields" in payload
        or not partial
    ):
        contact_fields = normalize_match_fields(
            payload.get("contactMatchFields"), CONTACT_MATCH_FIELD_KEYS
        )
        if not contact_fields:
            contact_fields = normalize_match_fields(
                payload.get("matchFields"), CONTACT_MATCH_FIELD_KEYS
            )
        fields["contactMatchFields"] = (
            contact_fields or list(DEFAULT_CONTACT_MATCH_FIELDS)
        )

    if "propertyMatchFields" in payload or not partial:
        property_fields = normalize_match_fields(
            payload.get("propertyMatchFields"), PROPERTY_MATCH_FIELD_KEYS
        )
        fields["propertyMatchFields"] = (
            property_fields or list(DEFAULT_PROPERTY_MATCH_FIELDS)
        )

    if (
        "companyAccounts" in payload
        or "companyPids" in payload
        or not partial
    ):
        company_accounts = _normalize_accounts(
            payload.get("companyAccounts"),
            payload.get("companyPids"),
        )
        fields["companyAccounts"] = company_accounts
        fields["companyPids"] = [a["pid"] for a in company_accounts]

    if (
        "paymentReceiverAccounts" in payload
        or "paymentReceiverPids" in payload
        or not partial
    ):
        receiver_accounts = _normalize_accounts(
            payload.get("paymentReceiverAccounts"),
            payload.get("paymentReceiverPids"),
        )
        fields["paymentReceiverAccounts"] = receiver_accounts
        fields["paymentReceiverPids"] = [a["pid"] for a in receiver_accounts]

    if "excludeRules" in payload or not partial:
        fields["excludeRules"] = _normalize_rules(
            payload.get("excludeRules"), label="excludeRules"
        )

    if "leftRules" in payload or not partial:
        fields["leftRules"] = _normalize_rules(
            payload.get("leftRules"), label="leftRules"
        )

    if "rightRules" in payload or not partial:
        fields["rightRules"] = _normalize_rules(
            payload.get("rightRules"), label="rightRules"
        )

    return fields


def serialize_setting(doc: dict[str, Any]) -> dict[str, Any]:
    company_accounts = _normalize_accounts(
        doc.get("companyAccounts"),
        doc.get("companyPids"),
    )
    receiver_accounts = _normalize_accounts(
        doc.get("paymentReceiverAccounts"),
        doc.get("paymentReceiverPids"),
    )
    contact_match_fields = normalize_match_fields(
        doc.get("contactMatchFields"), CONTACT_MATCH_FIELD_KEYS
    )
    if not contact_match_fields:
        contact_match_fields = normalize_match_fields(
            doc.get("matchFields"), CONTACT_MATCH_FIELD_KEYS
        )
    if not contact_match_fields:
        contact_match_fields = list(DEFAULT_CONTACT_MATCH_FIELDS)

    property_match_fields = normalize_match_fields(
        doc.get("propertyMatchFields"), PROPERTY_MATCH_FIELD_KEYS
    )
    if not property_match_fields:
        property_match_fields = list(DEFAULT_PROPERTY_MATCH_FIELDS)

    return {
        "id": str(doc["_id"]),
        "name": doc.get("name") or "",
        "ledgerType": doc.get("ledgerType") or LEDGER_TYPE_OUR,
        "description": doc.get("description") or "",
        "flipOnNegative": bool(doc.get("flipOnNegative", False)),
        "excludeZeroAmounts": bool(doc.get("excludeZeroAmounts", True)),
        "contactMatchFields": contact_match_fields,
        "propertyMatchFields": property_match_fields,
        "matchFieldOptions": [
            {
                "value": key,
                "label": meta["label"],
                "mode": meta["mode"],
                "group": meta["group"],
            }
            for key, meta in MATCH_FIELD_OPTIONS.items()
        ],
        "companyPids": [a["pid"] for a in company_accounts],
        "companyAccounts": company_accounts,
        "paymentReceiverPids": [a["pid"] for a in receiver_accounts],
        "paymentReceiverAccounts": receiver_accounts,
        "excludeRules": list(doc.get("excludeRules") or []),
        "leftRules": list(doc.get("leftRules") or []),
        "rightRules": list(doc.get("rightRules") or []),
        "createdAt": doc.get("createdAt"),
        "updatedAt": doc.get("updatedAt"),
    }


def _company_pids(setting: dict[str, Any]) -> set[str]:
    return {str(p).strip() for p in (setting.get("companyPids") or []) if str(p).strip()}


def _payment_receiver_pids(setting: dict[str, Any]) -> set[str]:
    receivers = {
        str(p).strip()
        for p in (setting.get("paymentReceiverPids") or [])
        if str(p).strip()
    }
    return receivers or _company_pids(setting)


def _field_raw(fields: dict[str, Any], field: str) -> Any:
    return fields.get(field)


def _field_text(fields: dict[str, Any], field: str) -> str:
    return str(_field_raw(fields, field) or "").strip()


def _field_text_lower(fields: dict[str, Any], field: str) -> str:
    return _field_text(fields, field).lower()


def _as_float(value: Any) -> float:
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


def _norm_text(value: Any) -> str:
    """Case-insensitive compare helper (ASCII + Turkish İ/ı)."""
    text = unicodedata.normalize("NFKC", str(value or "").strip())
    # Prop360 labels often use Turkish dotted capital I (İ).
    text = text.replace("İ", "I").replace("ı", "i")
    return text.casefold()


def _compare_value(op: str, actual: str, expected: Any) -> bool:
    # equals / contains / in / not_* are always case-insensitive.
    actual_n = _norm_text(actual)
    if op == "equals":
        return actual_n == _norm_text(expected)
    if op == "not_equals":
        return actual_n != _norm_text(expected)
    if op == "contains":
        needle = _norm_text(expected)
        return bool(needle) and needle in actual_n
    if op == "not_contains":
        needle = _norm_text(expected)
        return not needle or needle not in actual_n
    if op == "in":
        options = {_norm_text(v) for v in (expected or []) if str(v).strip()}
        return actual_n in options
    if op == "not_in":
        options = {_norm_text(v) for v in (expected or []) if str(v).strip()}
        return actual_n not in options
    return False


def evaluate_condition(
    condition: dict[str, Any],
    *,
    fields: dict[str, Any],
    setting: dict[str, Any],
    match_contact_id: str,
    query_contact_id: str | None,
) -> bool:
    field = condition.get("field")
    op = condition.get("op")
    value = condition.get("value")
    raw = _field_raw(fields, field)
    text = _field_text(fields, field)

    if op == "is_empty":
        return not bool(text)
    if op == "is_present":
        return bool(text)

    if op in ("gt", "lt", "is_positive", "is_negative"):
        left = _as_float(raw if field == "amount" else text)
        if op == "is_positive":
            return left > 0
        if op == "is_negative":
            return left < 0
        right = _as_float(value)
        return left > right if op == "gt" else left < right

    if op in (
        "equals",
        "not_equals",
        "contains",
        "not_contains",
        "in",
        "not_in",
    ):
        return _compare_value(op, text, value)

    company = _company_pids(setting)
    receivers = _payment_receiver_pids(setting)
    pid = extract_piped_id(raw) or ""

    if op == "pid_in_company":
        return bool(pid) and pid in company
    if op == "pid_not_in_company":
        return not pid or pid not in company
    if op == "pid_in_payment_receivers":
        return bool(pid) and pid in receivers

    if op == "matches_query_contact":
        # Trx sender must match query contactId, else cashflow contact.
        target = (match_contact_id or "").strip()
        return bool(target) and pid == target
    if op == "not_matches_query_contact":
        # Only the explicit query contactId (property-scoped ledgers have none).
        target = (query_contact_id or "").strip()
        if not target:
            return False
        return pid != target

    if op == "contains_any_company_pid":
        return any(pid_val in text for pid_val in company)
    if op == "not_contains_any_company_pid":
        return not any(pid_val in text for pid_val in company)

    return False


def rule_matches(
    rule: dict[str, Any],
    *,
    fields: dict[str, Any],
    setting: dict[str, Any],
    match_contact_id: str,
    query_contact_id: str | None,
) -> bool:
    conditions = rule.get("conditions") or []
    if not conditions:
        return False
    return all(
        evaluate_condition(
            cond,
            fields=fields,
            setting=setting,
            match_contact_id=match_contact_id,
            query_contact_id=query_contact_id,
        )
        for cond in conditions
    )


def any_rule_matches(
    rules: list[dict[str, Any]] | None,
    *,
    fields: dict[str, Any],
    setting: dict[str, Any],
    match_contact_id: str,
    query_contact_id: str | None,
) -> bool:
    return (
        first_matching_rule(
            rules,
            fields=fields,
            setting=setting,
            match_contact_id=match_contact_id,
            query_contact_id=query_contact_id,
        )
        is not None
    )


def first_matching_rule(
    rules: list[dict[str, Any]] | None,
    *,
    fields: dict[str, Any],
    setting: dict[str, Any],
    match_contact_id: str,
    query_contact_id: str | None,
) -> dict[str, Any] | None:
    for rule in rules or []:
        if rule_matches(
            rule,
            fields=fields,
            setting=setting,
            match_contact_id=match_contact_id,
            query_contact_id=query_contact_id,
        ):
            return rule
    return None


def _placement_from_rule(side: str, rule: dict[str, Any] | None) -> dict[str, Any]:
    return {
        "side": side,
        "ruleId": str((rule or {}).get("id") or "").strip() or None,
        "ruleLabel": str((rule or {}).get("label") or "").strip() or None,
    }


def evaluate_setting_side(
    setting: dict[str, Any],
    *,
    payment_direction: Any = None,
    category: Any = None,
    amount: float = 0.0,
    invoice_source: Any = None,
    document_type: Any = None,
    description: Any = None,
    trx_receiver: Any = None,
    trx_sender: Any = None,
    trx_ref_nr: Any = None,
    cashflow_contact: Any = None,
    query_contact_id: str | None = None,
) -> dict[str, Any] | None:
    """
    Apply a ledger setting to one cashflow.
    Order: zero exclude → excludeRules → leftRules → rightRules → flipOnNegative.

    Returns {"side", "ruleId", "ruleLabel"} or None when excluded / unmatched.
    """
    amount_value = float(amount or 0)
    if setting.get("excludeZeroAmounts", True) and is_zero_amount(amount_value):
        return None

    fields = {
        "paymentDirection": payment_direction,
        "category": category,
        "documentType": document_type,
        "description": description,
        "invoiceSource": invoice_source,
        "amount": amount_value,
        "trxReceiver": trx_receiver,
        "trxSender": trx_sender,
        "trxRefNr": trx_ref_nr,
    }
    match_contact_id = resolve_client_match_contact_id(
        cashflow_contact=cashflow_contact,
        query_contact_id=query_contact_id,
    )

    if any_rule_matches(
        setting.get("excludeRules"),
        fields=fields,
        setting=setting,
        match_contact_id=match_contact_id,
        query_contact_id=query_contact_id,
    ):
        return None

    matched = first_matching_rule(
        setting.get("leftRules"),
        fields=fields,
        setting=setting,
        match_contact_id=match_contact_id,
        query_contact_id=query_contact_id,
    )
    base_side: str | None = SIDE_DEBIT if matched else None
    if matched is None:
        matched = first_matching_rule(
            setting.get("rightRules"),
            fields=fields,
            setting=setting,
            match_contact_id=match_contact_id,
            query_contact_id=query_contact_id,
        )
        if matched is not None:
            base_side = SIDE_CREDIT

    if base_side is None:
        return None

    if setting.get("flipOnNegative") and amount_value < 0:
        base_side = flip_ledger_side(base_side)
    return _placement_from_rule(base_side, matched)


async def ensure_default_ledger_settings(console_db) -> list[dict[str, Any]]:
    col = console_db[SETTINGS_COLLECTION]
    now = datetime.now(timezone.utc)
    for default in DEFAULT_SETTINGS:
        existing = await col.find_one(
            {
                "ledgerType": default["ledgerType"],
                "name": default["name"],
            }
        )
        if not existing:
            doc = {
                **default,
                "userModified": False,
                "createdAt": now,
                "updatedAt": now,
            }
            await col.insert_one(doc)
            continue

        updates: dict[str, Any] = {}
        # Soft-migrate new fields without wiping user edits.
        if "contactMatchFields" not in existing:
            updates["contactMatchFields"] = list(DEFAULT_CONTACT_MATCH_FIELDS)
        if "propertyMatchFields" not in existing:
            updates["propertyMatchFields"] = list(DEFAULT_PROPERTY_MATCH_FIELDS)

        if existing.get("seedVersion") != DEFAULT_SEED_VERSION:
            updates["seedVersion"] = DEFAULT_SEED_VERSION
            # Refresh canned rules only for untouched defaults.
            if not existing.get("userModified"):
                for key in _SEED_RULE_KEYS:
                    if key in default:
                        updates[key] = default[key]

        # Always backfill missing rule ids (including user-edited settings).
        for key in ("excludeRules", "leftRules", "rightRules"):
            current = updates.get(key, existing.get(key))
            filled, changed = _backfill_rule_ids(current)
            if changed:
                updates[key] = filled

        if updates:
            updates["updatedAt"] = now
            await col.update_one({"_id": existing["_id"]}, {"$set": updates})

    # Also backfill rule ids on any non-default settings.
    cursor = col.find({})
    async for existing in cursor:
        updates: dict[str, Any] = {}
        for key in ("excludeRules", "leftRules", "rightRules"):
            filled, changed = _backfill_rule_ids(existing.get(key))
            if changed:
                updates[key] = filled
        if updates:
            updates["updatedAt"] = now
            await col.update_one({"_id": existing["_id"]}, {"$set": updates})

    return await list_ledger_settings(console_db)


async def list_ledger_settings(
    console_db, ledger_type: str | None = None
) -> list[dict[str, Any]]:
    query: dict[str, Any] = {}
    if ledger_type is not None:
        query["ledgerType"] = normalize_ledger_type(ledger_type)
    cursor = console_db[SETTINGS_COLLECTION].find(query).sort(
        [("ledgerType", 1), ("name", 1)]
    )
    out = []
    async for doc in cursor:
        out.append(serialize_setting(doc))
    return out


async def get_ledger_setting(console_db, setting_id: str) -> dict[str, Any]:
    doc = await console_db[SETTINGS_COLLECTION].find_one(
        {"_id": ObjectId(setting_id)}
    )
    if not doc:
        raise ValueError("Ledger setting not found.")
    return serialize_setting(doc)


async def get_default_ledger_setting(
    console_db, ledger_type: str
) -> dict[str, Any] | None:
    ledger_type = normalize_ledger_type(ledger_type)
    await ensure_default_ledger_settings(console_db)
    preferred_name = (
        "Default Client Ledger"
        if ledger_type == LEDGER_TYPE_MY
        else "Default Solomon Ledger"
    )
    col = console_db[SETTINGS_COLLECTION]
    doc = await col.find_one({"ledgerType": ledger_type, "name": preferred_name})
    if not doc:
        doc = await col.find_one({"ledgerType": ledger_type})
    if not doc:
        return None
    return serialize_setting(doc)


async def create_ledger_setting(
    console_db, payload: dict[str, Any]
) -> dict[str, Any]:
    fields = normalize_setting_payload(payload, partial=False)
    now = datetime.now(timezone.utc)
    fields["userModified"] = True
    fields["seedVersion"] = DEFAULT_SEED_VERSION
    fields["createdAt"] = now
    fields["updatedAt"] = now
    result = await console_db[SETTINGS_COLLECTION].insert_one(fields)
    doc = await console_db[SETTINGS_COLLECTION].find_one(
        {"_id": result.inserted_id}
    )
    return serialize_setting(doc)


async def update_ledger_setting(
    console_db, setting_id: str, payload: dict[str, Any]
) -> dict[str, Any]:
    fields = normalize_setting_payload(payload, partial=True)
    if not fields:
        raise ValueError("No fields to update.")
    fields["userModified"] = True
    fields["updatedAt"] = datetime.now(timezone.utc)
    col = console_db[SETTINGS_COLLECTION]
    result = await col.update_one({"_id": ObjectId(setting_id)}, {"$set": fields})
    if result.matched_count == 0:
        raise ValueError("Ledger setting not found.")
    doc = await col.find_one({"_id": ObjectId(setting_id)})
    return serialize_setting(doc)


async def delete_ledger_setting(console_db, setting_id: str) -> None:
    result = await console_db[SETTINGS_COLLECTION].delete_one(
        {"_id": ObjectId(setting_id)}
    )
    if result.deleted_count == 0:
        raise ValueError("Ledger setting not found.")


async def resolve_ledger_setting(
    console_db,
    *,
    ledger_type: str,
    setting_id: str | None = None,
) -> dict[str, Any] | None:
    """Load a setting by id, or the default for the ledger type."""
    await ensure_default_ledger_settings(console_db)
    if setting_id:
        setting = await get_ledger_setting(console_db, setting_id)
        expected = normalize_ledger_type(ledger_type)
        if setting["ledgerType"] != expected:
            raise ValueError(
                f"Setting '{setting['name']}' is for ledger type "
                f"'{setting['ledgerType']}', not '{expected}'."
            )
        return setting
    return await get_default_ledger_setting(console_db, ledger_type)
