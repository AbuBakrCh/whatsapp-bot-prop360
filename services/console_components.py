"""UI component catalog and API path → component mapping for console RBAC."""

from __future__ import annotations

from typing import Any

# Special marker: authenticated user only (no specific component grant required).
AUTH_ONLY = "__auth_only__"

COMPONENT_CATALOG: list[dict[str, Any]] = [
    {
        "group": "Sections",
        "items": [
            {"id": "utilities", "label": "Utilities"},
            {"id": "important-links", "label": "Important links"},
            {"id": "spitogatos", "label": "Spitogatos"},
            {"id": "ledger", "label": "Our Ledger (Solomon)"},
            {"id": "my-ledger", "label": "Client's Ledger"},
            {"id": "cashflow-matching", "label": "Accrual–Payment Matching"},
            {"id": "groups", "label": "Groups"},
            {"id": "messenger", "label": "WhatsApp Messenger"},
            {"id": "access-control", "label": "Access Control (superadmin)"},
        ],
    },
    {
        "group": "Utilities — Messaging",
        "items": [
            {"id": "bulk-email", "label": "Send Bulk Email"},
            {"id": "client-messages", "label": "Client Messages"},
            {"id": "activity-summaries", "label": "Activity Summaries"},
            {"id": "property-summaries", "label": "Property Summaries"},
            {"id": "incomplete-timetables", "label": "Incomplete Timetables"},
            {"id": "incomplete-cashflows", "label": "Incomplete Cashflows"},
        ],
    },
    {
        "group": "Utilities — Analytics",
        "items": [
            {"id": "operator-activity", "label": "Operator Activity"},
        ],
    },
    {
        "group": "Utilities — Data",
        "items": [
            {"id": "process-docs", "label": "Process Documents"},
            {"id": "duplicates", "label": "Duplicate Contacts"},
            {"id": "properties", "label": "Manage Properties"},
            {"id": "contacts", "label": "Manage Contacts"},
            {"id": "contact-from-invoice", "label": "Contact from Invoice"},
            {"id": "merge-contacts", "label": "Merge Contacts"},
            {"id": "unshare-entity", "label": "Unshare Entity"},
        ],
    },
    {
        "group": "Utilities — Finance",
        "items": [
            {"id": "timetables", "label": "Manage Timetables"},
            {"id": "cashflows", "label": "Manage Cashflows"},
            {"id": "recurrent-accruals", "label": "Recurrent Accruals"},
            {"id": "expense-sheet-accruals", "label": "Expense Sheet Accruals"},
            {"id": "bank-statement-import", "label": "Bank Statement Import"},
            {"id": "generate-invoice", "label": "Generate Invoice"},
        ],
    },
    {
        "group": "Utilities — Jobs",
        "items": [
            {"id": "daily-activity", "label": "Daily Activity Jobs"},
            {"id": "incomplete-timetables-email", "label": "Incomplete Timetables Email"},
            {"id": "incomplete-cashflows-email", "label": "Incomplete Cashflows Email"},
            {"id": "operator-activity-email", "label": "Operator Activity Email"},
            {"id": "sync-cashflow-refs", "label": "Sync Cashflow Refs"},
            {"id": "recurrent-accruals-job", "label": "Recurrent Accruals Job"},
            {"id": "sync-timetable-refs", "label": "Sync Timetable Refs"},
            {"id": "expiry-jobs", "label": "Expiry Jobs"},
            {"id": "job-email-recipients", "label": "Job Email Recipients"},
        ],
    },
    {
        "group": "Spitogatos tools",
        "items": [
            {"id": "filters", "label": "Store Client Filters"},
            {"id": "crawler", "label": "Spitogatos Crawler"},
            {"id": "share-job", "label": "Share Property Job"},
            {"id": "saved-filters", "label": "Saved Filters"},
        ],
    },
    {
        "group": "Groups tools",
        "items": [
            {"id": "form", "label": "Create / Edit Group"},
            {"id": "list", "label": "Groups List"},
            {"id": "share", "label": "Share with Groups"},
        ],
    },
]

ALL_COMPONENT_IDS: list[str] = [
    item["id"] for group in COMPONENT_CATALOG for item in group["items"]
]

# Longest-prefix-first path rules.
# Value is:
#   - AUTH_ONLY: any authenticated console user
#   - str: single component id
#   - tuple[str, ...]: user needs ANY of these components
#
# More specific paths must appear before shorter prefixes.
ROUTE_COMPONENT_RULES: list[tuple[str, Any]] = [
    # Auth / access APIs handled separately (auth only / superadmin)
    ("/auth/", AUTH_ONLY),
    ("/access/", "access-control"),
    # Messenger
    ("/send", "messenger"),
    ("/conversations", "messenger"),
    ("/chats/", "messenger"),
    ("/client-bot-toggle", "messenger"),
    ("/get-client-config", "messenger"),
    ("/profile-photo/", "messenger"),
    ("/details", "messenger"),
    # Utilities messaging / analytics / data
    ("/send-bulk-email", "bulk-email"),
    ("/utilities/incomplete-timetables", "incomplete-timetables"),
    ("/utilities/incomplete-cashflows", "incomplete-cashflows"),
    ("/utilities/operator-activity", "operator-activity"),
    ("/utilities/duplicates", "duplicates"),
    ("/utilities/activity/client-messages", "client-messages"),
    ("/utilities/activity/send-emails", "activity-summaries"),
    ("/utilities/prompts/", ("activity-summaries", "client-messages")),
    ("/utilities/entities/", "unshare-entity"),
    ("/forms/group-by-client-property", "activity-summaries"),
    ("/forms/activity-summary-progress/", "activity-summaries"),
    ("/property-activity-summaries", "property-summaries"),
    ("/activity-summary/", "property-summaries"),
    # Data tools
    ("/properties/add", "properties"),
    ("/properties/delete", "properties"),
    ("/contacts/add", "contacts"),
    ("/contacts/delete", "contacts"),
    ("/contacts/from-invoice", "contact-from-invoice"),
    ("/contacts/merge", "merge-contacts"),
    (
        "/contacts/search",
        (
            "contacts",
            "merge-contacts",
            "contact-from-invoice",
            "timetables",
            "cashflows",
            "recurrent-accruals",
            "bank-statement-import",
            "groups",
            "form",
            "share",
            "ledger",
            "my-ledger",
            "cashflow-matching",
            "unshare-entity",
        ),
    ),
    (
        "/properties/search",
        (
            "properties",
            "timetables",
            "cashflows",
            "recurrent-accruals",
            "ledger",
            "my-ledger",
            "cashflow-matching",
            "unshare-entity",
            "share",
        ),
    ),
    # Finance
    ("/timetables/", "timetables"),
    ("/bank-imports", "bank-statement-import"),
    ("/bank-statements/", "process-docs"),
    ("/cashflows/extract-from-document", "cashflows"),
    ("/cashflows/accrual-payment-matches", "cashflow-matching"),
    ("/cashflows/ledger", ("ledger", "my-ledger")),
    ("/cashflows/add", "cashflows"),
    ("/cashflows/delete", "cashflows"),
    ("/expense-sheet-accruals/", "expense-sheet-accruals"),
    ("/recurrent-accruals", "recurrent-accruals"),
    ("/ledger-settings", ("ledger", "my-ledger")),
    # Jobs
    ("/jobs/daily-activity", "daily-activity"),
    ("/jobs/incomplete-timetables-email", "incomplete-timetables-email"),
    ("/jobs/incomplete-cashflows-email", "incomplete-cashflows-email"),
    ("/jobs/operator-activity-email", "operator-activity-email"),
    ("/jobs/sync-cashflow-refs", "sync-cashflow-refs"),
    ("/jobs/sync-timetable-refs", "sync-timetable-refs"),
    ("/jobs/recurrent-accruals", "recurrent-accruals-job"),
    ("/jobs/share-property", "share-job"),
    ("/job-control/expiry", "expiry-jobs"),
    ("/job-control/email-recipients", "job-email-recipients"),
    # Spitogatos
    ("/crawler/spitogatos", "crawler"),
    ("/property-filters/add", "filters"),
    ("/property-filters/", "saved-filters"),
    ("/property-filters", "saved-filters"),
    # Groups
    ("/groups/users/search", ("form", "list", "share", "groups")),
    ("/groups/search", ("form", "list", "share", "groups")),
    ("/groups/share", "share"),
    ("/groups", ("form", "list", "share", "groups")),
]


def resolve_route_requirement(path: str) -> Any:
    """Return AUTH_ONLY, a component id, a tuple of ids, or None if no rule matches."""
    normalized = path if path.startswith("/") else f"/{path}"
    if len(normalized) > 1 and normalized.endswith("/"):
        normalized = normalized.rstrip("/")

    for prefix, requirement in ROUTE_COMPONENT_RULES:
        base = prefix.rstrip("/") if len(prefix) > 1 else prefix
        if normalized == base or normalized.startswith(base + "/"):
            return requirement
    return None


def user_has_requirement(
    *,
    is_superadmin: bool,
    granted: set[str],
    requirement: Any,
) -> bool:
    if is_superadmin:
        return True
    if requirement is None:
        return False
    if requirement == AUTH_ONLY:
        return True
    if isinstance(requirement, tuple):
        return any(comp in granted for comp in requirement)
    return requirement in granted
