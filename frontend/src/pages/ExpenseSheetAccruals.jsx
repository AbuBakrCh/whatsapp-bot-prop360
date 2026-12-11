import React, { useEffect, useMemo, useState } from "react";
import ContactSearchCombobox from "../components/ContactSearchCombobox";
import PropertySearchCombobox from "../components/PropertySearchCombobox";
import {
  createExpenseSheetAccruals,
  extractExpenseSheetAccruals,
  getRecurrentAccrualDocumentTypes,
} from "../api";

function formatEuro(value) {
  if (value === null || value === undefined || value === "") return "—";
  const n = Number(value);
  if (Number.isNaN(n)) return String(value);
  return `€${n.toFixed(2)}`;
}

function buildNotes(refNo, propertyLabel, contactLabel) {
  return `CONSOLE_ENTRY|${refNo || ""}|${propertyLabel || ""}|${contactLabel || ""}`;
}

function applyEntityToLines(lines, { property, contact, notes, propertyText, contactText }) {
  return lines.map((line) => ({
    ...line,
    propertyPid: property?.pid || "",
    propertyLabel: property?.label || propertyText || "",
    propertyText: propertyText || property?.label || line.propertyText || "",
    contactPid: contact?.pid || "",
    contactLabel: contact?.label || contactText || "",
    contactText: contactText || contact?.label || line.contactText || "",
    notes,
  }));
}

export default function ExpenseSheetAccruals() {
  const [file, setFile] = useState(null);
  const [loading, setLoading] = useState(false);
  const [creating, setCreating] = useState(false);
  const [error, setError] = useState("");
  const [preview, setPreview] = useState(null);
  const [lines, setLines] = useState([]);
  const [result, setResult] = useState(null);
  const [property, setProperty] = useState(null);
  const [contact, setContact] = useState(null);
  const [notes, setNotes] = useState("");
  const [trxDescriptions, setTrxDescriptions] = useState([]);

  useEffect(() => {
    getRecurrentAccrualDocumentTypes().then((res) => {
      if (res?.error) return;
      if (res?.trxDescriptions?.length) {
        setTrxDescriptions(res.trxDescriptions);
      }
    });
  }, []);

  const approvedCount = useMemo(
    () => lines.filter((line) => line.approved !== false).length,
    [lines]
  );

  const setLineDescription = (lineId, description) => {
    setLines((prev) =>
      prev.map((l) => (l.id === lineId ? { ...l, description } : l))
    );
  };

  const documentPropertyText = preview?.propertyText || "";
  const documentContactText = preview?.contactText || "";
  const refNo = preview?.refNo || "";

  const syncEntities = (nextProperty, nextContact) => {
    // Notes always use document header text, not the selected Prop labels.
    const nextNotes = buildNotes(
      refNo,
      documentPropertyText,
      documentContactText
    );
    setProperty(nextProperty);
    setContact(nextContact);
    setNotes(nextNotes);
    setLines((prev) =>
      applyEntityToLines(prev, {
        property: nextProperty,
        contact: nextContact,
        notes: nextNotes,
        propertyText: documentPropertyText,
        contactText: documentContactText,
      })
    );
  };

  const handleExtract = async (e) => {
    e.preventDefault();
    if (!file) {
      setError("Please select a PDF or image expense sheet.");
      return;
    }

    setLoading(true);
    setError("");
    setPreview(null);
    setLines([]);
    setResult(null);
    setProperty(null);
    setContact(null);
    setNotes("");

    try {
      const data = await extractExpenseSheetAccruals(file);
      if (data?.error) {
        setError(data.error);
        return;
      }
      const nextProperty = data.property?.pid
        ? { pid: data.property.pid, label: data.property.label }
        : null;
      const nextContact = data.contact?.pid
        ? { pid: data.contact.pid, label: data.contact.label }
        : null;
      const nextNotes =
        data.notes ||
        buildNotes(
          data.refNo || "",
          data.propertyText || "",
          data.contactText || ""
        );

      setPreview(data);
      setProperty(nextProperty);
      setContact(nextContact);
      setNotes(nextNotes);
      setLines(
        applyEntityToLines(
          (data.lines || []).map((line) => ({
            ...line,
            approved: line.approved !== false,
          })),
          {
            property: nextProperty,
            contact: nextContact,
            notes: nextNotes,
            propertyText: data.propertyText || "",
            contactText: data.contactText || "",
          }
        )
      );
    } catch (err) {
      const detail =
        err.response?.data?.detail ||
        err.response?.data?.error ||
        err.message ||
        "Failed to extract expense sheet.";
      setError(typeof detail === "string" ? detail : JSON.stringify(detail));
    } finally {
      setLoading(false);
    }
  };

  const setAllApproved = (approved) => {
    setLines((prev) => prev.map((line) => ({ ...line, approved })));
  };

  const handleCreate = async () => {
    const approved = lines.filter((line) => line.approved !== false);
    if (!approved.length) {
      setError("Approve at least one row to create cashflows.");
      return;
    }
    if (!file) {
      setError("Original expense sheet file is required to attach documents.");
      return;
    }

    setCreating(true);
    setError("");
    setResult(null);

    try {
      const data = await createExpenseSheetAccruals(file, { lines: approved });
      if (data?.error) {
        setError(data.error);
        return;
      }
      setResult(data);
    } catch (err) {
      const detail =
        err.response?.data?.detail ||
        err.response?.data?.error ||
        err.message ||
        "Failed to create cashflows.";
      setError(typeof detail === "string" ? detail : JSON.stringify(detail));
    } finally {
      setCreating(false);
    }
  };

  return (
    <div className="max-w-6xl mx-auto mt-10 bg-white rounded-2xl shadow-lg p-6 border border-slate-200">
      <h2 className="text-2xl font-bold text-gray-800 mb-2">
        Expense Sheet → Accruals
      </h2>
      <p className="text-sm text-slate-600 mb-6">
        Upload a multi-line expense settlement (PDF or image). Each approved
        expense row becomes an Accrual / Other cashflow with the original sheet
        attached.
      </p>

      <form onSubmit={handleExtract} className="flex flex-col gap-4 mb-6">
        <input
          type="file"
          accept=".pdf,image/*,.png,.jpg,.jpeg"
          onChange={(e) => {
            setFile(e.target.files?.[0] || null);
            setError("");
            setPreview(null);
            setLines([]);
            setResult(null);
            setProperty(null);
            setContact(null);
            setNotes("");
          }}
          className="border border-slate-300 rounded-md px-3 py-2"
        />

        <button
          type="submit"
          disabled={loading || !file}
          className="bg-emerald-600 hover:bg-emerald-700 disabled:bg-slate-300 text-white font-medium rounded-md px-4 py-2 transition-colors w-fit"
        >
          {loading ? "Extracting…" : "Upload & preview"}
        </button>
      </form>

      {error && (
        <div className="rounded-lg border border-red-200 bg-red-50 text-red-800 px-4 py-3 mb-4 text-sm">
          {error}
        </div>
      )}

      {preview && (
        <div className="mb-6 space-y-4">
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-sm">
            <div className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-3 space-y-2">
              <PropertySearchCombobox
                label="Property"
                selectedProperties={property ? [property] : []}
                onChange={(list) => {
                  const next =
                    list.length === 0
                      ? null
                      : list[list.length - 1] || null;
                  syncEntities(next, contact);
                }}
              />
              {documentPropertyText ? (
                <p className="text-xs text-slate-500">
                  From document: {documentPropertyText}
                  {!property?.pid ? (
                    <span className="ml-1 text-amber-700">(unmatched)</span>
                  ) : null}
                </p>
              ) : null}
            </div>

            <div className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-3 space-y-2">
              <ContactSearchCombobox
                label="Contact"
                selectedContact={contact}
                onChange={(next) => syncEntities(property, next)}
              />
              {documentContactText ? (
                <p className="text-xs text-slate-500">
                  From document: {documentContactText}
                  {!contact?.pid ? (
                    <span className="ml-1 text-amber-700">(unmatched)</span>
                  ) : null}
                </p>
              ) : null}
            </div>

            <div className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-2">
              <div className="text-slate-500">Trx Ref. No</div>
              <div className="font-medium text-slate-800">
                {preview.refNo || "—"}
              </div>
            </div>
            <div className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-2">
              <div className="text-slate-500">Date</div>
              <div className="font-medium text-slate-800">
                {preview.trxDate || "—"}
              </div>
            </div>
            <div className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 md:col-span-2">
              <div className="text-slate-500">Invest Greece Notes</div>
              <div className="font-medium text-slate-800 break-all">
                {notes || "—"}
              </div>
            </div>
          </div>

          {(preview.warnings || []).length > 0 && (
            <div className="rounded-lg border border-amber-200 bg-amber-50 text-amber-900 px-4 py-3 text-sm">
              <ul className="list-disc pl-5 space-y-1">
                {preview.warnings.map((w) => (
                  <li key={w}>{w}</li>
                ))}
              </ul>
            </div>
          )}

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => setAllApproved(true)}
              className="border border-slate-300 rounded-md px-3 py-1.5 text-sm hover:bg-slate-50"
            >
              Approve all
            </button>
            <button
              type="button"
              onClick={() => setAllApproved(false)}
              className="border border-slate-300 rounded-md px-3 py-1.5 text-sm hover:bg-slate-50"
            >
              Reject all
            </button>
            <span className="text-sm text-slate-600 ml-auto">
              {approvedCount} of {lines.length} approved
            </span>
            <button
              type="button"
              onClick={handleCreate}
              disabled={creating || approvedCount === 0}
              className="bg-indigo-600 hover:bg-indigo-700 disabled:bg-slate-300 text-white font-medium rounded-md px-4 py-2 transition-colors text-sm"
            >
              {creating
                ? "Creating…"
                : `Create ${approvedCount} approved cashflow${
                    approvedCount === 1 ? "" : "s"
                  }`}
            </button>
          </div>

          <div className="overflow-x-auto border border-slate-200 rounded-lg">
            <table className="min-w-full text-sm">
              <thead className="bg-slate-100 text-slate-700">
                <tr>
                  <th className="text-left px-3 py-2 font-medium">Decision</th>
                  <th className="text-left px-3 py-2 font-medium">
                    Document description
                  </th>
                  <th className="text-left px-3 py-2 font-medium">
                    Matched description
                  </th>
                  <th className="text-right px-3 py-2 font-medium">Price</th>
                  <th className="text-right px-3 py-2 font-medium">VAT</th>
                  <th className="text-right px-3 py-2 font-medium">Total</th>
                </tr>
              </thead>
              <tbody>
                {lines.length === 0 ? (
                  <tr>
                    <td
                      colSpan={6}
                      className="px-3 py-6 text-center text-slate-500"
                    >
                      No expense lines extracted.
                    </td>
                  </tr>
                ) : (
                  lines.map((line) => {
                    const approved = line.approved !== false;
                    return (
                      <tr
                        key={line.id}
                        className={
                          approved
                            ? "border-t border-slate-100"
                            : "border-t border-slate-100 bg-slate-50 opacity-70"
                        }
                      >
                        <td className="px-3 py-2 whitespace-nowrap">
                          <div className="flex gap-1">
                            <button
                              type="button"
                              onClick={() =>
                                setLines((prev) =>
                                  prev.map((l) =>
                                    l.id === line.id
                                      ? { ...l, approved: true }
                                      : l
                                  )
                                )
                              }
                              className={`rounded px-2 py-1 text-xs font-medium ${
                                approved
                                  ? "bg-emerald-600 text-white"
                                  : "border border-slate-300 text-slate-600 hover:bg-slate-50"
                              }`}
                            >
                              Approve
                            </button>
                            <button
                              type="button"
                              onClick={() =>
                                setLines((prev) =>
                                  prev.map((l) =>
                                    l.id === line.id
                                      ? { ...l, approved: false }
                                      : l
                                  )
                                )
                              }
                              className={`rounded px-2 py-1 text-xs font-medium ${
                                !approved
                                  ? "bg-rose-600 text-white"
                                  : "border border-slate-300 text-slate-600 hover:bg-slate-50"
                              }`}
                            >
                              Reject
                            </button>
                          </div>
                        </td>
                        <td className="px-3 py-2 text-slate-800">
                          {line.rawDescription || "—"}
                        </td>
                        <td className="px-3 py-2 text-slate-700">
                          {line.description ? (
                            line.description
                          ) : (
                            <select
                              value=""
                              onChange={(e) =>
                                setLineDescription(line.id, e.target.value)
                              }
                              className="w-full min-w-[14rem] border border-amber-300 bg-amber-50 rounded-md px-2 py-1.5 text-sm text-slate-800"
                              aria-label="Select matched description"
                            >
                              <option value="">
                                (blank — no clear match)
                              </option>
                              {trxDescriptions.map((desc) => (
                                <option key={desc} value={desc}>
                                  {desc}
                                </option>
                              ))}
                            </select>
                          )}
                        </td>
                        <td className="px-3 py-2 text-right tabular-nums">
                          {formatEuro(line.price)}
                        </td>
                        <td className="px-3 py-2 text-right tabular-nums">
                          {formatEuro(line.vat)}
                        </td>
                        <td className="px-3 py-2 text-right tabular-nums font-medium">
                          {formatEuro(line.total)}
                        </td>
                      </tr>
                    );
                  })
                )}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {result && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/40"
          role="dialog"
          aria-modal="true"
          aria-labelledby="expense-sheet-result-title"
          onClick={() => setResult(null)}
        >
          <div
            className="w-full max-w-lg max-h-[85vh] overflow-y-auto rounded-2xl bg-white shadow-xl border border-slate-200 p-5 space-y-4"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-start justify-between gap-3">
              <h3
                id="expense-sheet-result-title"
                className="text-lg font-semibold text-slate-900"
              >
                Created {result.createdCount ?? result.created?.length ?? 0}{" "}
                cashflow
                {(result.createdCount ?? result.created?.length ?? 0) === 1
                  ? ""
                  : "s"}
              </h3>
              <button
                type="button"
                onClick={() => setResult(null)}
                className="text-slate-500 hover:text-slate-800 text-sm px-2 py-1"
              >
                Close
              </button>
            </div>

            {(result.created || []).length > 0 && (
              <ul className="space-y-2 text-sm text-slate-800">
                {result.created.map((row) => (
                  <li
                    key={row.cashflowId || row.id}
                    className="rounded-lg border border-emerald-100 bg-emerald-50 px-3 py-2"
                  >
                    <div>
                      {row.rawDescription || row.description || row.id}
                      {row.total != null && row.total !== ""
                        ? ` — €${row.total}`
                        : ""}
                    </div>
                    {row.url ? (
                      <a
                        href={row.url}
                        target="_blank"
                        rel="noreferrer"
                        className="text-indigo-700 underline text-xs"
                      >
                        Open in Prop360
                      </a>
                    ) : null}
                  </li>
                ))}
              </ul>
            )}

            {(result.errors || []).length > 0 && (
              <div className="rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-sm text-amber-900">
                <div className="font-medium mb-1">Errors</div>
                <ul className="list-disc pl-5 space-y-1">
                  {result.errors.map((errRow) => (
                    <li key={`${errRow.id}-${errRow.error}`}>
                      {errRow.rawDescription || errRow.id}: {errRow.error}
                    </li>
                  ))}
                </ul>
              </div>
            )}

            <button
              type="button"
              onClick={() => setResult(null)}
              className="w-full bg-slate-900 hover:bg-slate-800 text-white font-medium rounded-md px-4 py-2 text-sm"
            >
              Done
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
