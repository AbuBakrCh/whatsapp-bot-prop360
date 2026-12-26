import React, {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
} from 'react'
import { fetchMe, loginWithGoogleCredential, logoutSession } from '../api'
import { clearToken, getToken, setToken } from './token'

const AuthContext = createContext(null)

export function AuthProvider({ children }) {
  const [user, setUser] = useState(null)
  const [loading, setLoading] = useState(true)

  const applySession = useCallback((payload) => {
    if (!payload?.token || !payload?.user) {
      clearToken()
      setUser(null)
      return
    }
    setToken(payload.token)
    setUser(payload.user)
  }, [])

  const refreshMe = useCallback(async () => {
    const token = getToken()
    if (!token) {
      setUser(null)
      setLoading(false)
      return null
    }
    try {
      const data = await fetchMe()
      setUser(data.user)
      return data.user
    } catch {
      clearToken()
      setUser(null)
      return null
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    refreshMe()
  }, [refreshMe])

  useEffect(() => {
    const onUnauthorized = () => {
      clearToken()
      setUser(null)
      if (!window.location.hash.includes('/login')) {
        window.location.hash = '#/login'
      }
    }
    window.addEventListener('console:unauthorized', onUnauthorized)
    return () => window.removeEventListener('console:unauthorized', onUnauthorized)
  }, [])

  const loginWithGoogle = useCallback(
    async (credential) => {
      const data = await loginWithGoogleCredential(credential)
      applySession(data)
      return data.user
    },
    [applySession]
  )

  const logout = useCallback(async () => {
    try {
      await logoutSession()
    } catch {
      // ignore
    }
    clearToken()
    setUser(null)
  }, [])

  const hasAccess = useCallback(
    (componentId) => {
      if (!user) return false
      if (user.isSuperadmin) return true
      if (!componentId) return true
      return (user.componentIds || []).includes(componentId)
    },
    [user]
  )

  const value = useMemo(
    () => ({
      user,
      loading,
      isAuthenticated: Boolean(user),
      isSuperadmin: Boolean(user?.isSuperadmin),
      loginWithGoogle,
      logout,
      refreshMe,
      hasAccess,
    }),
    [user, loading, loginWithGoogle, logout, refreshMe, hasAccess]
  )

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>
}

export function useAuth() {
  const ctx = useContext(AuthContext)
  if (!ctx) throw new Error('useAuth must be used within AuthProvider')
  return ctx
}
