import React, { useCallback, useEffect, useMemo, useState } from 'react'
import { Shield } from 'lucide-react'
import PageShell, { PageIntro, ToolPanel } from '../components/PageShell'
import { COMPONENT_CATALOG } from '../config/components'
import {
  addSuperadmin,
  fetchAccessComponents,
  fetchSuperadmins,
  removeSuperadmin,
  searchAccessUsers,
  updateUserAccess,
} from '../api'

export default function AccessControl() {
  const [query, setQuery] = useState('')
  const [users, setUsers] = useState([])
  const [selectedEmail, setSelectedEmail] = useState('')
  const [selected, setSelected] = useState(null)
  const [draftIds, setDraftIds] = useState([])
  const [catalog, setCatalog] = useState(COMPONENT_CATALOG)
  const [superadmins, setSuperadmins] = useState([])
  const [newSuperadmin, setNewSuperadmin] = useState('')
  const [status, setStatus] = useState('')
  const [error, setError] = useState('')
  const [loadingUsers, setLoadingUsers] = useState(false)
  const [saving, setSaving] = useState(false)

  const loadMeta = useCallback(async () => {
    try {
      const [components, sa] = await Promise.all([
        fetchAccessComponents(),
        fetchSuperadmins(),
      ])
      if (components?.groups?.length) setCatalog(components.groups)
      setSuperadmins(sa.superadmins || [])
    } catch (err) {
      setError(err?.response?.data?.detail || err.message || 'Failed to load access data')
    }
  }, [])

  const loadUsers = useCallback(async (q) => {
    setLoadingUsers(true)
    setError('')
    try {
      const data = await searchAccessUsers(q, 40)
      setUsers(data.users || [])
    } catch (err) {
      setError(err?.response?.data?.detail || err.message || 'Failed to search users')
    } finally {
      setLoadingUsers(false)
    }
  }, [])

  useEffect(() => {
    loadMeta()
    loadUsers('')
  }, [loadMeta, loadUsers])

  useEffect(() => {
    const handle = setTimeout(() => loadUsers(query), 250)
    return () => clearTimeout(handle)
  }, [query, loadUsers])

  const selectUser = (user) => {
    setSelectedEmail(user.email)
    setSelected(user)
    setDraftIds(user.componentIds || [])
    setStatus('')
    setError('')
  }

  const toggleId = (id) => {
    setDraftIds((prev) =>
      prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]
    )
  }

  const allAssignableIds = useMemo(
    () =>
      catalog.flatMap((group) =>
        group.items
          .filter((item) => item.id !== 'access-control')
          .map((item) => item.id)
      ),
    [catalog]
  )

  const setAll = (on) => {
    setDraftIds(on ? [...allAssignableIds] : [])
  }

  const saveAccess = async () => {
    if (!selected || selected.isSuperadmin) return
    setSaving(true)
    setStatus('')
    setError('')
    try {
      const data = await updateUserAccess(selected.email, draftIds)
      setDraftIds(data.componentIds || [])
      setUsers((prev) =>
        prev.map((u) =>
          u.email === selected.email
            ? { ...u, componentIds: data.componentIds || [] }
            : u
        )
      )
      setSelected((prev) =>
        prev ? { ...prev, componentIds: data.componentIds || [] } : prev
      )
      setStatus('Access saved')
    } catch (err) {
      setError(err?.response?.data?.detail || err.message || 'Save failed')
    } finally {
      setSaving(false)
    }
  }

  const handleAddSuperadmin = async (e) => {
    e.preventDefault()
    setError('')
    setStatus('')
    try {
      await addSuperadmin(newSuperadmin)
      setNewSuperadmin('')
      await loadMeta()
      await loadUsers(query)
      setStatus('Superadmin added')
    } catch (err) {
      setError(err?.response?.data?.detail || err.message || 'Failed to add superadmin')
    }
  }

  const handleRemoveSuperadmin = async (email) => {
    setError('')
    setStatus('')
    try {
      await removeSuperadmin(email)
      await loadMeta()
      await loadUsers(query)
      if (selectedEmail === email) {
        setSelected(null)
        setSelectedEmail('')
      }
      setStatus('Superadmin removed')
    } catch (err) {
      setError(err?.response?.data?.detail || err.message || 'Failed to remove')
    }
  }

  return (
    <PageShell title="Access Control" backLabel="Home">
      <PageIntro
        eyebrow="Superadmin"
        title="Access Control"
        description="Assign dashboard sections and tools to Prop360 users, and manage superadmins."
      />

      {(error || status) && (
        <div className="mb-6 space-y-2">
          {error && (
            <p className="rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-700">
              {error}
            </p>
          )}
          {status && (
            <p className="rounded-lg border border-emerald-200 bg-emerald-50 px-3 py-2 text-sm text-emerald-800">
              {status}
            </p>
          )}
        </div>
      )}

      <div className="grid gap-6 lg:grid-cols-[minmax(0,0.9fr)_minmax(0,1.4fr)]">
        <ToolPanel>
          <h3 className="mb-3 flex items-center gap-2 text-sm font-semibold text-emerald-950">
            <Shield className="h-4 w-4 text-whatsapp-500" />
            Prop360 users
          </h3>
          <input
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search by name or email"
            className="mb-3 w-full rounded-lg border border-emerald-900/10 bg-white px-3 py-2 text-sm outline-none focus:border-whatsapp-500"
          />
          <div className="max-h-[28rem] space-y-1 overflow-y-auto">
            {loadingUsers && (
              <p className="px-2 py-3 text-sm text-slate-500">Loading…</p>
            )}
            {!loadingUsers && users.length === 0 && (
              <p className="px-2 py-3 text-sm text-slate-500">No users found</p>
            )}
            {users.map((user) => (
              <button
                key={user.email}
                type="button"
                onClick={() => selectUser(user)}
                className={`flex w-full flex-col rounded-lg px-3 py-2 text-left transition ${
                  selectedEmail === user.email
                    ? 'bg-whatsapp-500/10 ring-1 ring-whatsapp-500/30'
                    : 'hover:bg-emerald-50'
                }`}
              >
                <span className="text-sm font-medium text-emerald-950">
                  {user.displayName}
                </span>
                <span className="text-xs text-slate-500">{user.email}</span>
                {user.isSuperadmin && (
                  <span className="mt-1 text-[11px] font-semibold uppercase tracking-wide text-whatsapp-500">
                    Superadmin
                  </span>
                )}
              </button>
            ))}
          </div>
        </ToolPanel>

        <div className="space-y-6">
          <ToolPanel>
            <h3 className="mb-3 text-sm font-semibold text-emerald-950">
              Component access
            </h3>
            {!selected ? (
              <p className="text-sm text-slate-500">Select a user to edit access.</p>
            ) : selected.isSuperadmin ? (
              <p className="text-sm text-slate-600">
                <strong>{selected.displayName}</strong> is a superadmin and already
                has access to every module.
              </p>
            ) : (
              <>
                <div className="mb-4 flex flex-wrap items-center gap-2">
                  <p className="mr-auto text-sm text-slate-600">
                    Editing <strong>{selected.email}</strong>
                  </p>
                  <button
                    type="button"
                    onClick={() => setAll(true)}
                    className="rounded-md border border-emerald-900/10 px-2.5 py-1 text-xs font-medium text-emerald-900 hover:border-whatsapp-500/40"
                  >
                    Select all
                  </button>
                  <button
                    type="button"
                    onClick={() => setAll(false)}
                    className="rounded-md border border-emerald-900/10 px-2.5 py-1 text-xs font-medium text-emerald-900 hover:border-whatsapp-500/40"
                  >
                    Clear
                  </button>
                  <button
                    type="button"
                    disabled={saving}
                    onClick={saveAccess}
                    className="rounded-md bg-whatsapp-500 px-3 py-1.5 text-xs font-semibold text-white hover:brightness-110 disabled:opacity-60"
                  >
                    {saving ? 'Saving…' : 'Save'}
                  </button>
                </div>
                <div className="max-h-[28rem] space-y-5 overflow-y-auto pr-1">
                  {catalog.map((group) => (
                    <div key={group.group}>
                      <p className="mb-2 text-[11px] font-semibold uppercase tracking-[0.16em] text-whatsapp-500">
                        {group.group}
                      </p>
                      <div className="grid gap-2 sm:grid-cols-2">
                        {group.items
                          .filter((item) => item.id !== 'access-control')
                          .map((item) => (
                            <label
                              key={item.id}
                              className="flex cursor-pointer items-start gap-2 rounded-lg border border-emerald-900/8 bg-white/70 px-3 py-2 text-sm"
                            >
                              <input
                                type="checkbox"
                                className="mt-0.5"
                                checked={draftIds.includes(item.id)}
                                onChange={() => toggleId(item.id)}
                              />
                              <span>
                                <span className="font-medium text-emerald-950">
                                  {item.label}
                                </span>
                                <span className="mt-0.5 block font-mono text-[10px] text-slate-400">
                                  {item.id}
                                </span>
                              </span>
                            </label>
                          ))}
                      </div>
                    </div>
                  ))}
                </div>
              </>
            )}
          </ToolPanel>

          <ToolPanel>
            <h3 className="mb-3 text-sm font-semibold text-emerald-950">
              Superadmins
            </h3>
            <ul className="mb-4 space-y-2">
              {superadmins.map((email) => (
                <li
                  key={email}
                  className="flex items-center justify-between gap-3 rounded-lg border border-emerald-900/8 bg-white/70 px-3 py-2 text-sm"
                >
                  <span className="font-medium text-emerald-950">{email}</span>
                  <button
                    type="button"
                    onClick={() => handleRemoveSuperadmin(email)}
                    className="text-xs font-medium text-red-600 hover:underline"
                  >
                    Remove
                  </button>
                </li>
              ))}
            </ul>
            <form onSubmit={handleAddSuperadmin} className="flex flex-wrap gap-2">
              <input
                type="email"
                required
                value={newSuperadmin}
                onChange={(e) => setNewSuperadmin(e.target.value)}
                placeholder="email@example.com"
                className="min-w-[16rem] flex-1 rounded-lg border border-emerald-900/10 bg-white px-3 py-2 text-sm outline-none focus:border-whatsapp-500"
              />
              <button
                type="submit"
                className="rounded-md bg-emerald-900 px-3 py-2 text-sm font-semibold text-white hover:brightness-110"
              >
                Add superadmin
              </button>
            </form>
          </ToolPanel>
        </div>
      </div>
    </PageShell>
  )
}
