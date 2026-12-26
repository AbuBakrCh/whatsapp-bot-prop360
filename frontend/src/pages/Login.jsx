import React, { useState } from 'react'
import { Navigate, useLocation } from 'react-router-dom'
import { GoogleLogin } from '@react-oauth/google'
import { useAuth } from '../auth/AuthContext'
import Atmosphere from '../components/Atmosphere'

export default function Login() {
  const { isAuthenticated, loading, loginWithGoogle } = useAuth()
  const location = useLocation()
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)

  if (!loading && isAuthenticated) {
    const redirectTo = location.state?.from?.pathname || '/'
    return <Navigate to={redirectTo} replace />
  }

  const clientId = import.meta.env.VITE_GOOGLE_CLIENT_ID

  return (
    <div className="relative flex min-h-screen flex-col overflow-hidden bg-[#f3faf5] font-sans text-slate-800">
      <Atmosphere />
      <main className="relative z-10 mx-auto flex w-full max-w-md flex-1 flex-col justify-center px-5 py-16">
        <div className="rounded-2xl border border-emerald-900/8 bg-white/85 p-8 shadow-[0_12px_40px_-20px_rgba(6,78,59,0.25)] backdrop-blur-sm">
          <div className="mb-8 flex items-center gap-3">
            <span className="flex h-10 w-10 items-center justify-center rounded-full bg-whatsapp-500 text-sm font-bold text-white shadow-sm shadow-whatsapp-500/30">
              K
            </span>
            <div>
              <p className="text-[11px] font-semibold uppercase tracking-[0.16em] text-whatsapp-500">
                Sign in
              </p>
              <h1 className="font-display text-2xl font-semibold text-emerald-950">
                Kostas&apos; Dashboard
              </h1>
            </div>
          </div>

          <p className="mb-6 text-sm leading-relaxed text-slate-600">
            Use your Google account. Access is limited to people already in the
            Prop360 users list.
          </p>

          {!clientId ? (
            <p className="rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-sm text-amber-900">
              Set <code className="font-mono text-xs">VITE_GOOGLE_CLIENT_ID</code> in
              the frontend env to enable Google Sign-In.
            </p>
          ) : (
            <div className={busy ? 'pointer-events-none opacity-60' : ''}>
              <GoogleLogin
                onSuccess={async (response) => {
                  setError('')
                  setBusy(true)
                  try {
                    await loginWithGoogle(response.credential)
                  } catch (err) {
                    const detail =
                      err?.response?.data?.detail ||
                      err?.message ||
                      'Sign-in failed'
                    setError(detail)
                  } finally {
                    setBusy(false)
                  }
                }}
                onError={() => setError('Google Sign-In was cancelled or failed')}
                useOneTap={false}
                theme="outline"
                size="large"
                width="100%"
                text="signin_with"
              />
            </div>
          )}

          {error && (
            <p className="mt-4 rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-700">
              {error}
            </p>
          )}
        </div>
      </main>
    </div>
  )
}
