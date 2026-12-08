import React from 'react'
import PageShell, { PageIntro, ToolPanel } from '../components/PageShell'
import PropertyCashflowLedger from './PropertyCashflowLedger'

export default function Ledger() {
  return (
    <PageShell title="Our Ledger (Solomon)" maxWidthClass="max-w-screen-2xl">
      <PageIntro
        eyebrow="Our Ledger (Solomon)"
        title="Internal company ledger"
        description="Track client money flow: required client payments, company payouts, and third-party supplier invoices."
      />
      <ToolPanel className="animate-welcome-rise">
        <PropertyCashflowLedger ledgerType="our" />
      </ToolPanel>
    </PageShell>
  )
}
