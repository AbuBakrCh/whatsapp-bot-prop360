import React, { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import PageShell, { PageIntro, ToolPanel } from "../components/PageShell";
import ContactMultiSearchCombobox from "../components/ContactMultiSearchCombobox";
import {
  createLedgerSetting,
  deleteLedgerSetting,
  listLedgerSettings,
  updateLedgerSetting,
} from "../api";

const CONDITION_FIELDS = [
  { value: "paymentDirection", label: "Payment direction" },
  { value: "category", label: "Category" },
  { value: "documentType", label: "Document type" },
  { value: "description", label: "Description" },
  { value: "invoiceSource", label: "Invoice source" },
  { value: "amount", label: "Amount" },
  { value: "trxReceiver", label: "Trx receiver" },
  { value: "trxSender", label: "Trx sender" },
  { value: "trxRefNr", label: "Trx ref nr" },
];

const CONDITION_OPERATORS = [
  { value: "equals", label: "equals", needsValue: true },
  { value: "not_equals", label: "not equals", needsValue: true },
  { value: "contains", label: "contains", needsValue: true },
  { value: "not_contains", label: "does not contain", needsValue: true },
  { value: "in", label: "in (comma-separated)", needsValue: true },
  { value: "not_in", label: "not in (comma-separated)", needsValue: true },
  { value: "is_empty", label: "is empty", needsValue: false },
  { value: "is_present", label: "is present", needsValue: false },
  { value: "gt", label: "greater than", needsValue: true },
  { value: "lt", label: "less than", needsValue: true },
  { value: "is_positive", label: "is positive (> 0)", needsValue: false },
  { value: "is_negative", label: "is negative (< 0)", needsValue: false },
  { value: "pid_in_company", label: "PID in company list", needsValue: false },
  {
    value: "pid_not_in_company",
    label: "PID not in company list",
    needsValue: false,
  },
  {
    value: "pid_in_payment_receivers",
    label: "PID in trx receivers",
    needsValue: false,
  },
  {
    value: "matches_query_contact",
    label: "matches query/client contact",
    needsValue: false,
  },
  {
    value: "not_matches_query_contact",
    label: "≠ query contact",
    needsValue: false,
  },
  {
    value: "contains_any_company_pid",
    label: "text contains company PID",
    needsValue: false,
  },
  {
    value: "not_contains_any_company_pid",
    label: "text does not contain company PID",
    needsValue: false,
  },
];

const CATEGORY_VALUES = [
  { value: "accrual", label: "accrual" },
  { value: "payment", label: "payment" },
];

const PAYMENT_DIRECTION_VALUES = [
  { value: "Incoming Payment", label: "Incoming Payment" },
  { value: "Outgoing Payment", label: "Outgoing Payment" },
];

const EMPTY_CONDITION = { field: "category", op: "equals", value: "accrual" };
const EMPTY_RULE = { id: "", label: "", conditions: [{ ...EMPTY_CONDITION }] };

function normalizePaymentDirectionValue(value) {
  const text = String(value || "").trim().toLowerCase();
  if (text.includes("outgoing")) return "Outgoing Payment";
  if (text.includes("incoming")) return "Incoming Payment";
  return "Incoming Payment";
}

const CONTACT_MATCH_OPTIONS = [
  { value: "contact", label: "Contact" },
  { value: "invoiceIssuer", label: "Invoice issuer" },
  { value: "invoiceRecipient", label: "Invoice recipient" },
  { value: "trxSender", label: "Trx sender" },
  { value: "trxReceiver", label: "Trx receiver" },
];

const PROPERTY_MATCH_OPTIONS = [{ value: "property", label: "Property" }];

function emptyForm(ledgerType) {
  return {
    name: "",
    ledgerType,
    description: "",
    flipOnNegative: false,
    excludeZeroAmounts: true,
    contactMatchFields: ["contact"],
    propertyMatchFields: ["property"],
    companyAccounts: [],
    paymentReceiverAccounts: [],
    excludeRules: [],
    leftRules: [],
    rightRules: [],
  };
}

function normalizeAccounts(accounts, pids) {
  const fromAccounts = (accounts || [])
    .map((item) => ({
      pid: String(item?.pid || "").trim(),
      label: String(item?.label || item?.pid || "").trim(),
    }))
    .filter((item) => item.pid);
  if (fromAccounts.length > 0) return fromAccounts;
  return (pids || [])
    .map((pid) => String(pid || "").trim())
    .filter(Boolean)
    .map((pid) => ({ pid, label: pid }));
}

function formatConditionValue(value) {
  if (Array.isArray(value)) return value.join(", ");
  if (value == null) return "";
  return String(value);
}

function formatConditionForForm(condition) {
  const field = condition.field || "category";
  const op = condition.op || "equals";
  let value = formatConditionValue(condition.value);
  if (
    field === "paymentDirection" &&
    op !== "in" &&
    op !== "not_in"
  ) {
    value = normalizePaymentDirectionValue(value);
  }
  return { field, op, value };
}

function settingToForm(setting) {
  return {
    name: setting.name || "",
    ledgerType: setting.ledgerType,
    description: setting.description || "",
    flipOnNegative: Boolean(setting.flipOnNegative),
    excludeZeroAmounts: setting.excludeZeroAmounts !== false,
    contactMatchFields:
      Array.isArray(setting.contactMatchFields) &&
      setting.contactMatchFields.length > 0
        ? setting.contactMatchFields
        : ["contact"],
    propertyMatchFields:
      Array.isArray(setting.propertyMatchFields) &&
      setting.propertyMatchFields.length > 0
        ? setting.propertyMatchFields
        : ["property"],
    companyAccounts: normalizeAccounts(
      setting.companyAccounts,
      setting.companyPids
    ),
    paymentReceiverAccounts: normalizeAccounts(
      setting.paymentReceiverAccounts,
      setting.paymentReceiverPids
    ),
    excludeRules: (setting.excludeRules || []).map((rule) => ({
      id: rule.id || "",
      label: rule.label || "",
      conditions: (rule.conditions || []).map(formatConditionForForm),
    })),
    leftRules: (setting.leftRules || []).map((rule) => ({
      id: rule.id || "",
      label: rule.label || "",
      conditions: (rule.conditions || []).map(formatConditionForForm),
    })),
    rightRules: (setting.rightRules || []).map((rule) => ({
      id: rule.id || "",
      label: rule.label || "",
      conditions: (rule.conditions || []).map(formatConditionForForm),
    })),
  };
}

function formToPayload(form) {
  const mapRules = (rules) =>
    (rules || []).map((rule) => {
      const payload = {
        label: rule.label || "",
        conditions: (rule.conditions || []).map((c) => {
          const opMeta = CONDITION_OPERATORS.find((o) => o.value === c.op);
          const needsValue = opMeta?.needsValue !== false;
          let value = c.value;
          if (!needsValue) {
            value = null;
          } else if (c.op === "in" || c.op === "not_in") {
            value = String(c.value || "")
              .split(",")
              .map((s) => s.trim())
              .filter(Boolean);
          } else if (c.op === "gt" || c.op === "lt") {
            const num = Number(String(c.value).replace(",", "."));
            value = Number.isFinite(num) ? num : c.value;
          }
          return { field: c.field, op: c.op, value };
        }),
      };
      if (rule.id) payload.id = rule.id;
      return payload;
    });

  return {
    name: form.name.trim(),
    ledgerType: form.ledgerType,
    description: form.description.trim(),
    flipOnNegative: Boolean(form.flipOnNegative),
    excludeZeroAmounts: Boolean(form.excludeZeroAmounts),
    contactMatchFields:
      Array.isArray(form.contactMatchFields) && form.contactMatchFields.length > 0
        ? form.contactMatchFields
        : ["contact"],
    propertyMatchFields:
      Array.isArray(form.propertyMatchFields) && form.propertyMatchFields.length > 0
        ? form.propertyMatchFields
        : ["property"],
    companyAccounts: normalizeAccounts(form.companyAccounts),
    paymentReceiverAccounts: normalizeAccounts(form.paymentReceiverAccounts),
    companyPids: normalizeAccounts(form.companyAccounts).map((a) => a.pid),
    paymentReceiverPids: normalizeAccounts(form.paymentReceiverAccounts).map(
      (a) => a.pid
    ),
    excludeRules: mapRules(form.excludeRules),
    leftRules: mapRules(form.leftRules),
    rightRules: mapRules(form.rightRules),
  };
}

function ConditionEditor({ condition, onChange, onRemove }) {
  const opMeta = CONDITION_OPERATORS.find((o) => o.value === condition.op);
  const needsValue = opMeta?.needsValue !== false;
  const isCategoryField = condition.field === "category";
  const isPaymentDirectionField = condition.field === "paymentDirection";
  const useFixedSelect =
    needsValue &&
    condition.op !== "in" &&
    condition.op !== "not_in" &&
    (isCategoryField || isPaymentDirectionField);

  const fixedOptions = isPaymentDirectionField
    ? PAYMENT_DIRECTION_VALUES
    : CATEGORY_VALUES;
  const fixedFallback = isPaymentDirectionField
    ? "Incoming Payment"
    : "accrual";
  const fixedSelectValue = isPaymentDirectionField
    ? normalizePaymentDirectionValue(condition.value)
    : CATEGORY_VALUES.some((v) => v.value === condition.value)
      ? condition.value
      : "accrual";

  const handleFieldChange = (field) => {
    const next = { ...condition, field };
    if (field === "category" && !CATEGORY_VALUES.some((v) => v.value === next.value)) {
      next.value = "accrual";
    }
    if (field === "paymentDirection") {
      next.value = normalizePaymentDirectionValue(next.value);
    }
    onChange(next);
  };

  const listPlaceholder = isCategoryField
    ? "accrual, payment"
    : isPaymentDirectionField
      ? "Incoming Payment, Outgoing Payment"
      : "Value";

  return (
    <div className="flex flex-col gap-2 rounded-md border border-slate-200 bg-white p-3 sm:flex-row sm:items-start">
      <select
        value={condition.field}
        onChange={(e) => handleFieldChange(e.target.value)}
        className="border border-slate-300 rounded-md px-2 py-1.5 text-sm bg-white sm:w-44"
      >
        {CONDITION_FIELDS.map((f) => (
          <option key={f.value} value={f.value}>
            {f.label}
          </option>
        ))}
      </select>
      <select
        value={condition.op}
        onChange={(e) => onChange({ ...condition, op: e.target.value })}
        className="border border-slate-300 rounded-md px-2 py-1.5 text-sm bg-white sm:w-56"
      >
        {CONDITION_OPERATORS.map((o) => (
          <option key={o.value} value={o.value}>
            {o.label}
          </option>
        ))}
      </select>
      {needsValue ? (
        useFixedSelect ? (
          <select
            value={fixedSelectValue || fixedFallback}
            onChange={(e) => onChange({ ...condition, value: e.target.value })}
            className="flex-1 border border-slate-300 rounded-md px-2 py-1.5 text-sm bg-white"
          >
            {fixedOptions.map((v) => (
              <option key={v.value} value={v.value}>
                {v.label}
              </option>
            ))}
          </select>
        ) : (
          <input
            type="text"
            value={condition.value ?? ""}
            onChange={(e) => onChange({ ...condition, value: e.target.value })}
            placeholder={listPlaceholder}
            className="flex-1 border border-slate-300 rounded-md px-2 py-1.5 text-sm"
          />
        )
      ) : (
        <span className="flex-1 text-sm text-slate-400 py-1.5">—</span>
      )}
      <button
        type="button"
        onClick={onRemove}
        className="text-sm text-red-600 hover:text-red-800 px-2 py-1.5"
      >
        Remove
      </button>
    </div>
  );
}

function RuleListEditor({ title, description, rules, onChange }) {
  const updateRule = (index, next) => {
    const copy = rules.map((r, i) => (i === index ? next : r));
    onChange(copy);
  };

  const removeRule = (index) => {
    onChange(rules.filter((_, i) => i !== index));
  };

  const addRule = () => {
    onChange([...rules, { ...EMPTY_RULE, conditions: [{ ...EMPTY_CONDITION }] }]);
  };

  return (
    <div className="rounded-xl border border-slate-200 bg-slate-50/60 p-4">
      <div className="flex items-start justify-between gap-3 mb-3">
        <div>
          <h3 className="text-sm font-semibold text-emerald-950">{title}</h3>
          {description && (
            <p className="text-sm text-slate-600 mt-1">{description}</p>
          )}
        </div>
        <button
          type="button"
          onClick={addRule}
          className="shrink-0 px-3 py-1.5 text-sm rounded-md bg-emerald-700 text-white hover:bg-emerald-800"
        >
          Add rule
        </button>
      </div>

      {rules.length === 0 ? (
        <p className="text-sm text-slate-500">No rules yet.</p>
      ) : (
        <div className="space-y-2">
          {rules.map((rule, ruleIndex) => (
            <div key={ruleIndex}>
              {ruleIndex > 0 && (
                <div className="flex items-center gap-3 py-2">
                  <div className="h-px flex-1 bg-slate-200" />
                  <span className="text-xs font-bold tracking-wide text-emerald-800">
                    OR
                  </span>
                  <div className="h-px flex-1 bg-slate-200" />
                </div>
              )}
              <div className="rounded-lg border border-slate-200 bg-white p-4">
                <div className="flex flex-col sm:flex-row sm:items-center gap-2 mb-1">
                  <label className="text-sm font-medium text-slate-700 shrink-0">
                    Name
                  </label>
                  <input
                    type="text"
                    value={rule.label}
                    onChange={(e) =>
                      updateRule(ruleIndex, { ...rule, label: e.target.value })
                    }
                    placeholder={`Rule ${ruleIndex + 1} name`}
                    className="flex-1 border border-slate-300 rounded-md px-3 py-2 text-sm"
                  />
                  <button
                    type="button"
                    onClick={() => removeRule(ruleIndex)}
                    className="text-sm text-red-600 hover:text-red-800 px-2"
                  >
                    Delete rule
                  </button>
                </div>
                {rule.id ? (
                  <p className="text-xs text-slate-500 mb-2 font-mono">
                    Rule id: {rule.id}
                  </p>
                ) : (
                  <p className="text-xs text-slate-400 mb-2">
                    Rule id assigned on save.
                  </p>
                )}
                <p className="text-xs text-slate-500 mb-2">
                  Conditions in this rule are AND.
                </p>
                <div className="space-y-2">
                  {(rule.conditions || []).map((condition, condIndex) => (
                    <ConditionEditor
                      key={condIndex}
                      condition={condition}
                      onChange={(next) => {
                        const conditions = rule.conditions.map((c, i) =>
                          i === condIndex ? next : c
                        );
                        updateRule(ruleIndex, { ...rule, conditions });
                      }}
                      onRemove={() => {
                        const conditions = rule.conditions.filter(
                          (_, i) => i !== condIndex
                        );
                        updateRule(ruleIndex, {
                          ...rule,
                          conditions:
                            conditions.length > 0
                              ? conditions
                              : [{ ...EMPTY_CONDITION }],
                        });
                      }}
                    />
                  ))}
                </div>
                <button
                  type="button"
                  onClick={() =>
                    updateRule(ruleIndex, {
                      ...rule,
                      conditions: [
                        ...(rule.conditions || []),
                        { ...EMPTY_CONDITION },
                      ],
                    })
                  }
                  className="mt-3 text-sm text-emerald-700 hover:text-emerald-900"
                >
                  + Add condition
                </button>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

export default function LedgerSettings({ ledgerType = "our" }) {
  const isClient = ledgerType === "my";
  const ledgerLabel = isClient ? "Client's Ledger" : "Our Ledger (Solomon)";
  const backTo = isClient ? "/my-ledger" : "/ledger";

  const [settings, setSettings] = useState([]);
  const [selectedId, setSelectedId] = useState(null);
  const [form, setForm] = useState(() => emptyForm(ledgerType));
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [statusMessage, setStatusMessage] = useState("");

  const selected = useMemo(
    () => settings.find((s) => s.id === selectedId) || null,
    [settings, selectedId]
  );

  const loadSettings = async ({ preferId } = {}) => {
    setLoading(true);
    setStatusMessage("");
    try {
      const rows = await listLedgerSettings(ledgerType);
      setSettings(rows);
      const nextId =
        preferId && rows.some((r) => r.id === preferId)
          ? preferId
          : rows[0]?.id || null;
      setSelectedId(nextId);
      const row = rows.find((r) => r.id === nextId);
      setForm(row ? settingToForm(row) : emptyForm(ledgerType));
    } catch (err) {
      setStatusMessage(
        err.response?.data?.detail || err.message || "Failed to load settings."
      );
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadSettings();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ledgerType]);

  const handleSelect = (id) => {
    const row = settings.find((s) => s.id === id);
    setSelectedId(id);
    setForm(row ? settingToForm(row) : emptyForm(ledgerType));
    setStatusMessage("");
  };

  const handleNew = () => {
    setSelectedId(null);
    setForm(emptyForm(ledgerType));
    setStatusMessage("Creating a new setting.");
  };

  const handleDuplicate = () => {
    if (!selected) return;
    setSelectedId(null);
    setForm({
      ...settingToForm(selected),
      name: `${selected.name} (copy)`,
    });
    setStatusMessage("Duplicated setting — save to create a copy.");
  };

  const handleSave = async () => {
    const payload = formToPayload(form);
    if (!payload.name) {
      setStatusMessage("Name is required.");
      return;
    }
    setSaving(true);
    setStatusMessage("");
    try {
      const saved = selectedId
        ? await updateLedgerSetting(selectedId, payload)
        : await createLedgerSetting(payload);
      await loadSettings({ preferId: saved.id });
      setStatusMessage(selectedId ? "Setting updated." : "Setting created.");
    } catch (err) {
      setStatusMessage(
        err.response?.data?.detail || err.message || "Failed to save setting."
      );
    } finally {
      setSaving(false);
    }
  };

  const handleDelete = async () => {
    if (!selectedId) return;
    if (!window.confirm(`Delete setting "${selected?.name}"?`)) return;
    setSaving(true);
    setStatusMessage("");
    try {
      await deleteLedgerSetting(selectedId);
      await loadSettings();
      setStatusMessage("Setting deleted.");
    } catch (err) {
      setStatusMessage(
        err.response?.data?.detail || err.message || "Failed to delete setting."
      );
    } finally {
      setSaving(false);
    }
  };

  return (
    <PageShell
      title={`${ledgerLabel} settings`}
      eyebrow={ledgerLabel}
      backTo={backTo}
      backLabel="Back to ledger"
      maxWidthClass="max-w-screen-2xl"
    >
      <PageIntro
        eyebrow="Ledger settings"
        title={`Configure ${ledgerLabel}`}
        description="Define named presets: which cashflows go left (debit) or right (credit). Apply a setting when loading the ledger."
      />

      <ToolPanel className="animate-welcome-rise">
        <div className="flex flex-col lg:flex-row gap-6">
          <aside className="lg:w-72 shrink-0">
            <div className="flex items-center justify-between mb-3">
              <h3 className="text-sm font-semibold text-emerald-950">
                Saved settings
              </h3>
              <button
                type="button"
                onClick={handleNew}
                className="text-sm text-emerald-700 hover:text-emerald-900"
              >
                + New
              </button>
            </div>
            {loading ? (
              <p className="text-sm text-slate-500">Loading…</p>
            ) : settings.length === 0 ? (
              <p className="text-sm text-slate-500">No settings yet.</p>
            ) : (
              <ul className="space-y-1">
                {settings.map((row) => (
                  <li key={row.id}>
                    <button
                      type="button"
                      onClick={() => handleSelect(row.id)}
                      className={`w-full text-left rounded-md px-3 py-2 text-sm transition ${
                        selectedId === row.id
                          ? "bg-emerald-700 text-white"
                          : "bg-white border border-slate-200 text-slate-800 hover:border-emerald-400"
                      }`}
                    >
                      <span className="font-medium block truncate">
                        {row.name}
                      </span>
                      <span
                        className={`text-xs ${
                          selectedId === row.id
                            ? "text-emerald-100"
                            : "text-slate-500"
                        }`}
                      >
                        {(row.leftRules || []).length} left ·{" "}
                        {(row.rightRules || []).length} right ·{" "}
                        {(row.excludeRules || []).length} exclude
                      </span>
                    </button>
                  </li>
                ))}
              </ul>
            )}
            <Link
              to={backTo}
              className="inline-block mt-4 text-sm text-emerald-700 hover:text-emerald-900"
            >
              ← Apply on ledger page
            </Link>
          </aside>

          <div className="flex-1 min-w-0 space-y-5">
            {statusMessage && (
              <p
                className={`text-sm ${
                  statusMessage.toLowerCase().includes("fail") ||
                  statusMessage.toLowerCase().includes("required")
                    ? "text-red-600"
                    : "text-gray-700"
                }`}
              >
                {statusMessage}
              </p>
            )}

            <div className="grid gap-4 sm:grid-cols-2">
              <label className="flex flex-col gap-1 text-sm text-slate-700 sm:col-span-2">
                Name
                <input
                  type="text"
                  value={form.name}
                  onChange={(e) =>
                    setForm((f) => ({ ...f, name: e.target.value }))
                  }
                  className="border border-slate-300 rounded-md px-3 py-2"
                />
              </label>
              <label className="flex flex-col gap-1 text-sm text-slate-700 sm:col-span-2">
                Description
                <textarea
                  value={form.description}
                  onChange={(e) =>
                    setForm((f) => ({ ...f, description: e.target.value }))
                  }
                  rows={2}
                  className="border border-slate-300 rounded-md px-3 py-2"
                />
              </label>
              <label className="flex items-center gap-2 text-sm text-slate-700 sm:col-span-2">
                <input
                  type="checkbox"
                  checked={form.excludeZeroAmounts}
                  onChange={(e) =>
                    setForm((f) => ({
                      ...f,
                      excludeZeroAmounts: e.target.checked,
                    }))
                  }
                />
                Exclude zero amounts
              </label>
              <div className="sm:col-span-2 rounded-lg border border-slate-200 bg-white px-4 py-3 space-y-4">
                <p className="text-sm font-medium text-slate-700">
                  Find cashflows using
                </p>
                <div>
                  <p className="text-sm text-slate-700 mb-1">When searching by contact</p>
                  <p className="text-xs text-slate-500 mb-2">
                    Include a cashflow if any selected field matches the contact.
                    Contact, trx sender, and trx receiver match by ID. Invoice
                    issuer and recipient match by contact name.
                  </p>
                  <div className="flex flex-wrap gap-x-4 gap-y-2">
                    {CONTACT_MATCH_OPTIONS.map((opt) => {
                      const checked = (form.contactMatchFields || []).includes(
                        opt.value
                      );
                      return (
                        <label
                          key={opt.value}
                          className="inline-flex items-center gap-2 text-sm text-slate-700"
                        >
                          <input
                            type="checkbox"
                            checked={checked}
                            onChange={(e) => {
                              setForm((f) => {
                                const current = new Set(f.contactMatchFields || []);
                                if (e.target.checked) current.add(opt.value);
                                else current.delete(opt.value);
                                const next = CONTACT_MATCH_OPTIONS.map(
                                  (o) => o.value
                                ).filter((v) => current.has(v));
                                return {
                                  ...f,
                                  contactMatchFields:
                                    next.length > 0 ? next : ["contact"],
                                };
                              });
                            }}
                          />
                          {opt.label}
                        </label>
                      );
                    })}
                  </div>
                </div>
                <div>
                  <p className="text-sm text-slate-700 mb-1">When searching by property</p>
                  <p className="text-xs text-slate-500 mb-2">
                    Include a cashflow if any selected field matches the property.
                  </p>
                  <div className="flex flex-wrap gap-x-4 gap-y-2">
                    {PROPERTY_MATCH_OPTIONS.map((opt) => {
                      const checked = (form.propertyMatchFields || []).includes(
                        opt.value
                      );
                      return (
                        <label
                          key={opt.value}
                          className="inline-flex items-center gap-2 text-sm text-slate-700"
                        >
                          <input
                            type="checkbox"
                            checked={checked}
                            onChange={(e) => {
                              setForm((f) => {
                                const current = new Set(f.propertyMatchFields || []);
                                if (e.target.checked) current.add(opt.value);
                                else current.delete(opt.value);
                                const next = PROPERTY_MATCH_OPTIONS.map(
                                  (o) => o.value
                                ).filter((v) => current.has(v));
                                return {
                                  ...f,
                                  propertyMatchFields:
                                    next.length > 0 ? next : ["property"],
                                };
                              });
                            }}
                          />
                          {opt.label}
                        </label>
                      );
                    })}
                  </div>
                </div>
              </div>
              <div className="sm:col-span-1">
                <ContactMultiSearchCombobox
                  label="Company accounts"
                  help="Contacts treated as “our company” for rules like PID in company list / invoice source contains company PID."
                  selected={form.companyAccounts}
                  onChange={(companyAccounts) =>
                    setForm((f) => ({ ...f, companyAccounts }))
                  }
                />
              </div>
              <div className="sm:col-span-1">
                <ContactMultiSearchCombobox
                  label="Trx receiver"
                  help="Allowed trx receivers for qualified incoming payments. If empty, company accounts are used."
                  selected={form.paymentReceiverAccounts}
                  onChange={(paymentReceiverAccounts) =>
                    setForm((f) => ({ ...f, paymentReceiverAccounts }))
                  }
                />
              </div>
            </div>

            <RuleListEditor
              title="Exclude rules"
              description="If any exclude rule matches (OR), the cashflow is skipped."
              rules={form.excludeRules}
              onChange={(excludeRules) =>
                setForm((f) => ({ ...f, excludeRules }))
              }
            />
            <RuleListEditor
              title="Left (Debit) rules"
              description="If any left rule matches (OR), the cashflow goes left."
              rules={form.leftRules}
              onChange={(leftRules) => setForm((f) => ({ ...f, leftRules }))}
            />
            <RuleListEditor
              title="Right (Credit) rules"
              description="If any right rule matches (OR), the cashflow goes right. Left wins if both match."
              rules={form.rightRules}
              onChange={(rightRules) => setForm((f) => ({ ...f, rightRules }))}
            />

            <div className="flex flex-wrap gap-3 pt-2">
              <button
                type="button"
                onClick={handleSave}
                disabled={saving}
                className={`px-5 py-2 rounded-md text-white font-medium ${
                  saving
                    ? "bg-green-300 cursor-not-allowed"
                    : "bg-green-600 hover:bg-green-700"
                }`}
              >
                {saving ? "Saving…" : selectedId ? "Save changes" : "Create setting"}
              </button>
              {selectedId && (
                <>
                  <button
                    type="button"
                    onClick={handleDuplicate}
                    disabled={saving}
                    className="px-4 py-2 rounded-md border border-slate-300 bg-white text-slate-800 hover:bg-slate-50"
                  >
                    Duplicate
                  </button>
                  <button
                    type="button"
                    onClick={handleDelete}
                    disabled={saving}
                    className="px-4 py-2 rounded-md border border-red-200 text-red-700 hover:bg-red-50"
                  >
                    Delete
                  </button>
                </>
              )}
            </div>
          </div>
        </div>
      </ToolPanel>
    </PageShell>
  );
}
