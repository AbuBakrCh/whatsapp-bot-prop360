import React from 'react'
import { Navigate, useLocation } from 'react-router-dom'
import { useAuth } from './AuthContext'
import { SECTION_COMPONENT_BY_PATH } from '../config/components'

export default function ProtectedRoute({ children, componentId }) {
  const { loading, isAuthenticated, hasAccess } = useAuth()
  const location = useLocation()

  if (loading) {
    return (
      <div className="flex min-h-screen items-center justify-center bg-[#f3faf5] text-slate-600">
        Checking session…
      </div>
    )
  }

  if (!isAuthenticated) {
    return <Navigate to="/login" replace state={{ from: location }} />
  }

  const required =
    componentId ||
    SECTION_COMPONENT_BY_PATH[location.pathname] ||
    null

  if (required && !hasAccess(required)) {
    return <Navigate to="/" replace />
  }

  return children
}
