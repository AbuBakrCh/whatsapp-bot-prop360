import React from "react";
import { createRoot } from "react-dom/client";
import { HashRouter, Routes, Route } from "react-router-dom";
import App from "./App";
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

createRoot(document.getElementById("root")).render(
  <HashRouter>
    <Routes>
      <Route path="/" element={<App />} />
      <Route path="/messenger" element={<WhatsAppMessenger />} />
      <Route path="/utilities" element={<Utilities />} />
      <Route path="/important-links" element={<ImportantLinks />} />
      <Route path="/spitogatos" element={<Spitogatos />} />
      <Route path="/ledger" element={<Ledger />} />
      <Route path="/ledger/settings" element={<OurLedgerSettings />} />
      <Route path="/my-ledger" element={<MyLedger />} />
      <Route path="/my-ledger/settings" element={<MyLedgerSettings />} />
      <Route path="/cashflow-matching" element={<AccrualPaymentMatching />} />
      <Route path="/groups" element={<Groups />} />
    </Routes>
  </HashRouter>
);
