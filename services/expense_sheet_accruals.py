"""Extract multi-line expense settlement sheets into Accrual/Other Prop360 cashflows."""

from __future__ import annotations

import json
import logging
import mimetypes
import os
import re
from datetime import date, datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

import httpx

from services.cashflow_document_extractor import (
    _parse_amount_two_decimals,
    _strip_json_fences,
    generate_text_from_document,
)
from services.ledger_report import CASHFLOW_FORM_URL_TEMPLATE
from services.recurrent_accruals import (
    TRX_DESCRIPTIONS,
    search_contacts,
    search_properties,
)

logger = logging.getLogger(__name__)

GREECE_TZ = ZoneInfo("Europe/Athens")

PROP360_INTEGRATION_BASE_URL = os.getenv(
    "PROP360_INTEGRATION_BASE_URL", "https://prop360.pro/api/integration"
)
# From GET /api/integration/cashflows/fields
CASHFLOW_FILE_FIELD = "CashFlow Images"

DOCUMENT_TYPE_OTHER = "Other"
CATEGORY_ACCRUAL = "Accrual"

SKIP_DESCRIPTION_PATTERNS = (
    re.compile(r"^total\s+expenses?\b", re.I),
    re.compile(r"^total\s+payment\b", re.I),
    re.compile(r"^grand\s+total\b", re.I),
    re.compile(r"^net\s+total\b", re.I),
    re.compile(r"^sub\s*total\b", re.I),
    re.compile(r"^solomon\s+credits?\b", re.I),
    re.compile(r"^credits?\b", re.I),
    re.compile(r"^total\b$", re.I),
)


def _today_greece() -> date:
    return datetime.now(GREECE_TZ).date()


def _build_piped(label: str, pid: str | int) -> str:
    return f"{label}|{pid}"


def _format_amount(amount: float | str | None) -> str | None:
    if amount is None:
        return None
    if isinstance(amount, str) and not amount.strip():
        return None
    try:
        return f"{float(amount):.2f}"
    except (TypeError, ValueError):
        parsed = _parse_amount_two_decimals(amount)
        return parsed


def _parse_optional_amount(value: Any) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    parsed = _parse_amount_two_decimals(text)
    if parsed is None:
        return None
    try:
        return float(parsed)
    except ValueError:
        return None


def _normalize_desc(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").casefold()).strip()


def _is_skip_description(raw: str) -> bool:
    text = (raw or "").strip()
    if not text:
        return False
    return any(pat.search(text) for pat in SKIP_DESCRIPTION_PATTERNS)


def _amounts_all_empty(
    price: float | None, vat: float | None, total: float | None
) -> bool:
    return price is None and vat is None and total is None


def match_trx_description(raw: str) -> str | None:
    """Return a clear TRX_DESCRIPTIONS match, else None."""
    text = (raw or "").strip()
    if not text:
        return None

    by_casefold = {d.casefold(): d for d in TRX_DESCRIPTIONS}
    if text.casefold() in by_casefold:
        return by_casefold[text.casefold()]

    norm = _normalize_desc(text)
    if not norm:
        return None

    exact_norm = {_normalize_desc(d): d for d in TRX_DESCRIPTIONS}
    if norm in exact_norm:
        return exact_norm[norm]

    # Clear containment: document text contains a known description (or vice versa)
    # only when the shorter side is substantial and unique enough.
    candidates: list[tuple[int, str]] = []
    for desc in TRX_DESCRIPTIONS:
        dnorm = _normalize_desc(desc)
        if len(dnorm) < 3:
            continue
        if dnorm == norm:
            return desc
        if dnorm in norm or norm in dnorm:
            # Prefer longer overlap / longer description as clearer match
            score = min(len(dnorm), len(norm))
            # Require meaningful overlap relative to shorter string
            shorter = min(len(dnorm), len(norm))
            if shorter >= 5 and score >= shorter:
                candidates.append((score, desc))

    if not candidates:
        return None

    candidates.sort(key=lambda x: (-x[0], x[1]))
    # Only accept if top score clearly wins or is alone
    top_score, top_desc = candidates[0]
    ties = [c for c in candidates if c[0] == top_score]
    if len(ties) == 1:
        return top_desc
    return None


def _parse_document_date(value: Any) -> str:
    """Return YYYY-MM-DD; fall back to today (Greece)."""
    today = _today_greece().isoformat()
    if value is None:
        return today
    text = str(value).strip()
    if not text:
        return today
    text = re.split(r"\s+", text, maxsplit=1)[0].strip("()")
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%d/%m/%y", "%d-%m-%y"):
        try:
            parsed = datetime.strptime(text, fmt)
            # 2-digit years: treat 00-69 as 2000+, 70-99 as 1900+
            if fmt.endswith("%y") and parsed.year < 100:
                year = parsed.year
                parsed = parsed.replace(year=2000 + year if year < 70 else 1900 + year)
            return parsed.date().isoformat()
        except ValueError:
            continue
    return today


def _build_notes(ref_no: str, property_text: str, contact_text: str) -> str:
    return f"CONSOLE_ENTRY|{ref_no or ''}|{property_text or ''}|{contact_text or ''}"


def _extraction_prompt() -> str:
    descriptions = "\n".join(f"- {d}" for d in TRX_DESCRIPTIONS)
    return f"""You are extracting line items from a property expense settlement / expense list document.

Return ONLY valid JSON (no markdown) with this shape:
{{
  "property_text": "property name/address from header",
  "contact_text": "person/contact name from header",
  "ref_no": "reference number near the header (digits like 191126)",
  "date": "document date as YYYY-MM-DD or DD/MM/YYYY if present, else empty",
  "lines": [
    {{
      "raw_description": "first column text exactly as on the document",
      "matched_description": "best match from ALLOWED_DESCRIPTIONS or empty string if no clear match",
      "price": "Price column amount or empty",
      "vat": "VAT column amount or empty",
      "total": "TOTAL column amount or empty"
    }}
  ]
}}

Rules:
- Extract every real expense / purchase / service / meter / appliance line, including add-ons near the bottom such as Kotsovolos expenses or Refrigerator.
- Do NOT include summary or netting rows such as: TOTAL EXPENSES, SOLOMON CREDITS, TOTAL, TOTAL PAYMENT, subtotals, credits, grand totals.
- Skip blank rows.
- Amounts: use dot decimal, no currency symbol (e.g. 186.53). Empty string if the cell is blank.
- matched_description must be exactly one of ALLOWED_DESCRIPTIONS, or empty if unclear.
- property_text and contact_text come from the document header (e.g. EKFANTIDOU 26 and CANSU TOKTAMIS).

ALLOWED_DESCRIPTIONS:
{descriptions}
"""


def _apply_matched_description(raw: str, suggested: str | None) -> str | None:
    suggested_clean = (suggested or "").strip()
    if suggested_clean:
        by_casefold = {d.casefold(): d for d in TRX_DESCRIPTIONS}
        if suggested_clean.casefold() in by_casefold:
            return by_casefold[suggested_clean.casefold()]
    return match_trx_description(raw)


async def _resolve_best_match(
    search_fn, query_text: str
) -> dict[str, str] | None:
    q = (query_text or "").strip()
    if len(q) < 2:
        return None
    results = await search_fn(q, limit=10)
    if not results:
        # Try first meaningful token chunk (e.g. street name)
        tokens = re.split(r"\s+", q)
        if len(tokens) > 1:
            results = await search_fn(tokens[0], limit=10)
    if not results:
        return None

    q_norm = _normalize_desc(q)
    best = None
    best_score = -1
    for item in results:
        label = (item.get("label") or "").strip()
        label_norm = _normalize_desc(label)
        if not label_norm:
            continue
        score = 0
        if label_norm == q_norm:
            score = 1000
        elif q_norm in label_norm or label_norm in q_norm:
            score = 500 + min(len(label_norm), len(q_norm))
        else:
            # token overlap
            qt = set(q_norm.split())
            lt = set(label_norm.split())
            overlap = len(qt & lt)
            if overlap:
                score = 100 + overlap * 20
        if score > best_score:
            best_score = score
            best = item
    if best is None or best_score < 100:
        # Fall back to first search hit if any
        first = results[0]
        return {
            "pid": str(first.get("pid") or ""),
            "label": (first.get("label") or "").strip(),
        }
    return {
        "pid": str(best.get("pid") or ""),
        "label": (best.get("label") or "").strip(),
    }


def extract_expense_sheet_raw(
    file_bytes: bytes, *, filename: str | None = None
) -> dict[str, Any]:
    raw_text = generate_text_from_document(
        _extraction_prompt(),
        file_bytes,
        filename=filename,
        temperature=0.0,
    )
    try:
        parsed = json.loads(_strip_json_fences(raw_text))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Failed to parse expense sheet extraction JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("Expense sheet extraction did not return a JSON object.")
    return parsed


async def build_preview_from_extraction(
    prop_db,
    extracted: dict[str, Any],
) -> dict[str, Any]:
    property_text = str(extracted.get("property_text") or "").strip()
    contact_text = str(extracted.get("contact_text") or "").strip()
    ref_no = str(extracted.get("ref_no") or "").strip()
    trx_date = _parse_document_date(extracted.get("date"))
    notes = _build_notes(ref_no, property_text, contact_text)

    property_match = await _resolve_best_match(
        lambda q, limit=10: search_properties(prop_db, q, limit=limit),
        property_text,
    )
    contact_match = await _resolve_best_match(
        lambda q, limit=10: search_contacts(prop_db, q, limit=limit),
        contact_text,
    )

    warnings: list[str] = []
    if property_text and not (property_match and property_match.get("pid")):
        warnings.append(f"Property not found for '{property_text}'.")
    if contact_text and not (contact_match and contact_match.get("pid")):
        warnings.append(f"Contact not found for '{contact_text}'.")

    lines_out: list[dict[str, Any]] = []
    raw_lines = extracted.get("lines") or []
    if not isinstance(raw_lines, list):
        raise ValueError("Extraction 'lines' must be a list.")

    for idx, line in enumerate(raw_lines):
        if not isinstance(line, dict):
            continue
        raw_description = str(line.get("raw_description") or "").strip()
        price = _parse_optional_amount(line.get("price"))
        vat = _parse_optional_amount(line.get("vat"))
        total = _parse_optional_amount(line.get("total"))

        if _amounts_all_empty(price, vat, total):
            continue
        if _is_skip_description(raw_description):
            continue

        matched = _apply_matched_description(
            raw_description, line.get("matched_description")
        )

        # Prefer total; if missing, derive from price+vat when possible
        total_amount = total
        if total_amount is None and price is not None:
            total_amount = round(price + (vat or 0.0), 2)

        lines_out.append(
            {
                "id": f"row-{idx}",
                "rawDescription": raw_description,
                "description": matched or "",
                "price": _format_amount(price),
                "vat": _format_amount(vat),
                "total": _format_amount(total_amount),
                "trxRefNo": ref_no,
                "trxDate": trx_date,
                "propertyText": property_text,
                "contactText": contact_text,
                "propertyPid": (property_match or {}).get("pid") or "",
                "propertyLabel": (property_match or {}).get("label") or property_text,
                "contactPid": (contact_match or {}).get("pid") or "",
                "contactLabel": (contact_match or {}).get("label") or contact_text,
                "notes": notes,
                "approved": True,
            }
        )

    return {
        "propertyText": property_text,
        "contactText": contact_text,
        "refNo": ref_no,
        "trxDate": trx_date,
        "notes": notes,
        "property": property_match,
        "contact": contact_match,
        "warnings": warnings,
        "lines": lines_out,
    }


async def extract_expense_sheet_preview(
    prop_db,
    file_bytes: bytes,
    *,
    filename: str | None = None,
) -> dict[str, Any]:
    extracted = extract_expense_sheet_raw(file_bytes, filename=filename)
    return await build_preview_from_extraction(prop_db, extracted)


def _amount_as_number(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def build_cashflow_api_data_from_line(line: dict[str, Any]) -> dict[str, Any]:
    """
    Build Integration API `data` using userFriendlyName keys from
    GET /api/integration/cashflows/fields.
    """
    property_pid = str(line.get("propertyPid") or "").strip()
    property_label = str(line.get("propertyLabel") or line.get("propertyText") or "").strip()
    contact_pid = str(line.get("contactPid") or "").strip()
    contact_label = str(line.get("contactLabel") or line.get("contactText") or "").strip()
    description = str(line.get("description") or "").strip()
    notes = str(line.get("notes") or "").strip()
    trx_ref = str(line.get("trxRefNo") or "").strip()
    trx_date = _parse_document_date(line.get("trxDate"))

    price = _format_amount(line.get("price"))
    vat = _format_amount(line.get("vat"))
    total = _format_amount(line.get("total"))
    if total is None and price is not None:
        try:
            total = f"{float(price) + float(vat or 0):.2f}"
        except ValueError:
            total = price

    data: dict[str, Any] = {
        "Document Type": DOCUMENT_TYPE_OTHER,
        "Accrual/Payment": CATEGORY_ACCRUAL,
        "Trx Date": trx_date,
    }
    total_num = _amount_as_number(total)
    if total_num is not None:
        data["Total Amount"] = total_num
    price_num = _amount_as_number(price)
    if price_num is not None:
        data["Amount Excluding VAT"] = price_num
    vat_num = _amount_as_number(vat)
    if vat_num is not None:
        data["VAT Amount"] = vat_num
    if trx_ref:
        data["Trx Ref. No"] = trx_ref
    if description:
        data["Trx Description"] = description
    if notes:
        data["Invest Greece Notes"] = notes
    if property_pid and property_label:
        data["Property Id"] = _build_piped(property_label, property_pid)
    if contact_pid and contact_label:
        data["Property Owner"] = _build_piped(contact_label, contact_pid)
    return data


async def create_expense_sheet_cashflow(
    api_data: dict[str, Any],
    *,
    file_bytes: bytes,
    filename: str | None = None,
) -> dict[str, Any]:
    """
    Create cashflow via Prop360 Integration API (multipart) so the original
    expense sheet can be attached to CashFlow Images.
    """
    token = os.getenv("PROP_AUTH_TOKEN")
    if not token:
        raise RuntimeError("PROP_AUTH_TOKEN is not configured")

    safe_name = (filename or "expense-sheet.pdf").strip() or "expense-sheet.pdf"
    content_type = mimetypes.guess_type(safe_name)[0] or "application/octet-stream"

    headers = {"Authorization": f"Bearer {token}"}
    form_data = {
        "data": json.dumps(api_data),
        "fileField": CASHFLOW_FILE_FIELD,
    }
    files = {"file": (safe_name, file_bytes, content_type)}

    async with httpx.AsyncClient(timeout=120.0) as client:
        resp = await client.post(
            f"{PROP360_INTEGRATION_BASE_URL.rstrip('/')}/cashflows",
            headers=headers,
            data=form_data,
            files=files,
        )

    if resp.status_code not in (200, 201):
        raise RuntimeError(
            f"Prop360 cashflow create failed: {resp.status_code} {resp.text[:500]}"
        )

    try:
        body = resp.json()
    except Exception as exc:
        raise RuntimeError(
            f"Prop360 cashflow create returned non-JSON: {resp.text[:500]}"
        ) from exc

    cashflow = body.get("cashflow") if isinstance(body, dict) else None
    if not isinstance(cashflow, dict) or not cashflow.get("id"):
        raise RuntimeError(
            f"Prop360 cashflow create missing cashflow.id: {body}"
        )

    cashflow_id = str(cashflow["id"])
    pid = cashflow.get("pid")
    pid_str = (
        str(int(pid))
        if isinstance(pid, float) and pid == int(pid)
        else str(pid)
        if pid is not None
        else ""
    )

    return {
        "cashflowId": cashflow_id,
        "pid": pid_str,
        "url": CASHFLOW_FORM_URL_TEMPLATE.format(cashflow_id=cashflow_id),
    }


async def create_approved_expense_sheet_cashflows(
    lines: list[dict[str, Any]],
    *,
    file_bytes: bytes,
    filename: str | None = None,
) -> dict[str, Any]:
    if not file_bytes:
        raise ValueError("Original expense sheet file is required to create cashflows.")

    created: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []

    for line in lines:
        if not isinstance(line, dict):
            continue
        if line.get("approved") is False:
            continue
        row_id = line.get("id") or line.get("rawDescription") or ""
        try:
            price = _parse_optional_amount(line.get("price"))
            vat = _parse_optional_amount(line.get("vat"))
            total = _parse_optional_amount(line.get("total"))
            if _amounts_all_empty(price, vat, total):
                errors.append(
                    {
                        "id": row_id,
                        "rawDescription": line.get("rawDescription") or "",
                        "error": "Skipped: no price, VAT, or total.",
                    }
                )
                continue
            if _is_skip_description(str(line.get("rawDescription") or "")):
                errors.append(
                    {
                        "id": row_id,
                        "rawDescription": line.get("rawDescription") or "",
                        "error": "Skipped: summary/credit row.",
                    }
                )
                continue

            api_data = build_cashflow_api_data_from_line(line)
            if "Total Amount" not in api_data:
                errors.append(
                    {
                        "id": row_id,
                        "rawDescription": line.get("rawDescription") or "",
                        "error": "Missing total amount.",
                    }
                )
                continue

            result = await create_expense_sheet_cashflow(
                api_data,
                file_bytes=file_bytes,
                filename=filename,
            )
            created.append(
                {
                    "id": row_id,
                    "rawDescription": line.get("rawDescription") or "",
                    "description": line.get("description") or "",
                    "total": api_data.get("Total Amount"),
                    **result,
                }
            )
        except Exception as exc:
            logger.exception("Failed creating expense-sheet cashflow for %s", row_id)
            errors.append(
                {
                    "id": row_id,
                    "rawDescription": line.get("rawDescription") or "",
                    "error": str(exc),
                }
            )

    return {"created": created, "errors": errors, "createdCount": len(created)}
