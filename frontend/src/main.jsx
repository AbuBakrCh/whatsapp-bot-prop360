import React from "react";
import { createRoot } from "react-dom/client";
import { HashRouter, Routes, Route, Navigate } from "react-router-dom";
import { GoogleOAuthProvider } from "@react-oauth/google";
import { AuthProvider } from "./auth/AuthContext";
import ProtectedRoute from "./auth/ProtectedRoute";
import App from "./App";
import Login from "./pages/Login";
import AccessControl from "./pages/AccessControl";
import WhatsAppMessenger from "./pages/WhatsAppMessenger";
import Utilities from "./pages/Utilities";
import ImportantLinks from './pages/ImportantLinks'
import Spitogatos from "./pages/Spitogatos";
import Ledger from "./pages/Ledger";
import MyLedger from "./pages/MyLedger";
import OurLedgerSettings from "./pages/OurLedgerSettings";
import MyLedgerSettings from "./pages/MyLedgerSettings";
import AccrualPaymentMatching from "./pages/AccrualPaymentMatching";
import Groups from "./pages/Groups";
import "./styles.css";

const googleClientId =
  import.meta.env.VITE_GOOGLE_CLIENT_ID || "missing-google-client-id";

createRoot(document.getElementById("root")).render(
  <GoogleOAuthProvider clientId={googleClientId}>
    <AuthProvider>
      <HashRouter>
        <Routes>
          <Route path="/login" element={<Login />} />
          <Route
            path="/"
            element={
              <ProtectedRoute>
                <App />
              </ProtectedRoute>
            }
          />
          <Route
            path="/access-control"
            element={
              <ProtectedRoute componentId="access-control">
                <AccessControl />
              </ProtectedRoute>
            }
          />
          <Route
            path="/messenger"
            element={
              <ProtectedRoute componentId="messenger">
                <WhatsAppMessenger />
              </ProtectedRoute>
            }
          />
          <Route
            path="/utilities"
            element={
              <ProtectedRoute componentId="utilities">
                <Utilities />
              </ProtectedRoute>
            }
          />
          <Route
            path="/important-links"
            element={
              <ProtectedRoute componentId="important-links">
                <ImportantLinks />
              </ProtectedRoute>
            }
          />
          <Route
            path="/spitogatos"
            element={
              <ProtectedRoute componentId="spitogatos">
                <Spitogatos />
              </ProtectedRoute>
            }
          />
          <Route
            path="/ledger"
            element={
              <ProtectedRoute componentId="ledger">
                <Ledger />
              </ProtectedRoute>
            }
          />
          <Route
            path="/ledger/settings"
            element={
              <ProtectedRoute componentId="ledger">
                <OurLedgerSettings />
              </ProtectedRoute>
            }
          />
          <Route
            path="/my-ledger"
            element={
              <ProtectedRoute componentId="my-ledger">
                <MyLedger />
              </ProtectedRoute>
            }
          />
          <Route
            path="/my-ledger/settings"
            element={
              <ProtectedRoute componentId="my-ledger">
                <MyLedgerSettings />
              </ProtectedRoute>
            }
          />
          <Route
            path="/cashflow-matching"
            element={
              <ProtectedRoute componentId="cashflow-matching">
                <AccrualPaymentMatching />
              </ProtectedRoute>
            }
          />
          <Route
            path="/groups"
            element={
              <ProtectedRoute componentId="groups">
                <Groups />
              </ProtectedRoute>
            }
          />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </HashRouter>
    </AuthProvider>
  </GoogleOAuthProvider>
);
