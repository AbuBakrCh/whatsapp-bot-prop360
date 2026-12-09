import React, { useEffect, useMemo, useRef, useState } from "react";
import { searchContacts } from "../api";

/** Known company accounts used on ledgers (may not always rank in contact search). */
export const KNOWN_COMPANY_ACCOUNTS = [
  { pid: "8723074685083902", label: "solomon deco" },
  { pid: "1411189864006583", label: "solomon united" },
  { pid: "4045235964447361", label: "solomon partners" },
  { pid: "5488201415824626", label: "kns" },
  { pid: "9608276816853062", label: "kostas" },
];

function normalizePid(pid) {
  const raw = String(pid ?? "").trim();
  if (!raw) return "";
  // Mongo may return float-like strings; keep digits only for compare.
  if (/^\d+(\.0+)?$/.test(raw)) {
    return String(parseInt(raw, 10));
  }
  return raw;
}

function matchesQuery(account, query) {
  const q = query.trim().toLowerCase();
  if (q.length < 1) return true;
  const label = String(account.label || "").toLowerCase();
  const pid = normalizePid(account.pid);
  return label.includes(q) || pid.includes(q);
}

/**
 * Multi-select contact search. Selected items are { pid, label }.
 * Also matches built-in company suggestions (Prop360 company accounts).
 */
export default function ContactMultiSearchCombobox({
  label,
  help,
  selected = [],
  onChange,
  suggestions = KNOWN_COMPANY_ACCOUNTS,
  placeholder = "Search by name, email, phone, or PID (min 2 characters)",
}) {
  const [query, setQuery] = useState("");
  const [apiResults, setApiResults] = useState([]);
  const [isSearching, setIsSearching] = useState(false);
  const [searchError, setSearchError] = useState("");
  const [isOpen, setIsOpen] = useState(false);
  const containerRef = useRef(null);

  const selectedPids = useMemo(() => {
    return new Set(
      (selected || []).map((item) => normalizePid(item.pid)).filter(Boolean)
    );
  }, [selected]);

  useEffect(() => {
    const handleClickOutside = (event) => {
      if (containerRef.current && !containerRef.current.contains(event.target)) {
        setIsOpen(false);
      }
    };
    document.addEventListener("mousedown", handleClickOutside);
    return () => document.removeEventListener("mousedown", handleClickOutside);
  }, []);

  useEffect(() => {
    const trimmed = query.trim();
    if (trimmed.length < 2) {
      setApiResults([]);
      setIsSearching(false);
      setSearchError("");
      return;
    }

    setIsSearching(true);
    setSearchError("");
    const timer = setTimeout(async () => {
      const res = await searchContacts(trimmed, 15);
      if (res?.error) {
        setApiResults([]);
        setSearchError(res.error);
      } else {
        setApiResults(res?.data || []);
        setIsOpen(true);
      }
      setIsSearching(false);
    }, 300);

    return () => clearTimeout(timer);
  }, [query]);

  const visibleResults = useMemo(() => {
    const trimmed = query.trim();
    const byPid = new Map();

    const add = (item, source) => {
      const pid = normalizePid(item?.pid);
      if (!pid || selectedPids.has(pid)) return;
      if (!byPid.has(pid)) {
        byPid.set(pid, {
          pid,
          label: item.label || pid,
          source,
        });
      }
    };

    for (const item of suggestions || []) {
      if (trimmed.length === 0 || matchesQuery(item, trimmed)) {
        add(item, "suggested");
      }
    }
    if (trimmed.length >= 2) {
      for (const item of apiResults || []) {
        add(item, "search");
      }
    }

    return Array.from(byPid.values());
  }, [apiResults, query, selectedPids, suggestions]);

  const handleSelect = (contact) => {
    const pid = normalizePid(contact?.pid);
    if (!pid || selectedPids.has(pid)) {
      setQuery("");
      setApiResults([]);
      setIsOpen(false);
      return;
    }
    onChange([
      ...(selected || []),
      { pid, label: contact.label || pid },
    ]);
    setQuery("");
    setApiResults([]);
    setIsOpen(false);
  };

  const handleRemove = (pid) => {
    const target = normalizePid(pid);
    onChange(
      (selected || []).filter((item) => normalizePid(item.pid) !== target)
    );
  };

  const showDropdown =
    isOpen &&
    (visibleResults.length > 0 ||
      searchError ||
      (query.trim().length >= 2 && !isSearching));

  return (
    <div ref={containerRef} className="relative">
      {label ? (
        <label className="block text-sm font-medium text-slate-700 mb-1">
          {label}
        </label>
      ) : null}
      {help ? <p className="text-xs text-slate-500 mb-2">{help}</p> : null}

      {(selected || []).length > 0 && (
        <ul className="mb-2 space-y-1">
          {selected.map((item) => (
            <li
              key={normalizePid(item.pid)}
              className="flex items-start gap-2 border border-emerald-200 bg-emerald-50 rounded-lg px-3 py-2"
            >
              <div className="flex-1 min-w-0">
                <p className="text-sm font-medium text-gray-800 whitespace-normal break-words">
                  {item.label || item.pid}
                </p>
                <p className="text-xs text-gray-500">PID {item.pid}</p>
              </div>
              <button
                type="button"
                onClick={() => handleRemove(item.pid)}
                className="text-sm text-red-600 hover:text-red-800"
              >
                Remove
              </button>
            </li>
          ))}
        </ul>
      )}

      <input
        type="text"
        value={query}
        onChange={(e) => {
          setQuery(e.target.value);
          setIsOpen(true);
        }}
        onFocus={() => setIsOpen(true)}
        placeholder={placeholder}
        className="w-full border border-slate-300 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-green-500"
      />
      {isSearching && (
        <p className="text-xs text-gray-500 mt-1">Searching...</p>
      )}
      {searchError && (
        <p className="text-xs text-red-600 mt-1">{searchError}</p>
      )}
      {showDropdown && (
        <ul className="absolute z-20 mt-1 w-full bg-white border border-gray-200 rounded-lg shadow-lg max-h-60 overflow-y-auto">
          {visibleResults.length === 0 ? (
            <li className="px-3 py-2 text-sm text-gray-500">No matches</li>
          ) : (
            visibleResults.map((contact) => (
              <li key={contact.pid}>
                <button
                  type="button"
                  onClick={() => handleSelect(contact)}
                  className="w-full text-left px-3 py-2 hover:bg-green-50 border-b border-gray-100 last:border-b-0"
                >
                  <p className="text-sm font-medium text-gray-800">
                    {contact.label}
                  </p>
                  <p className="text-xs text-gray-500">
                    PID {contact.pid}
                    {contact.source === "suggested" ? " · company account" : ""}
                  </p>
                </button>
              </li>
            ))
          )}
        </ul>
      )}
    </div>
  );
}
