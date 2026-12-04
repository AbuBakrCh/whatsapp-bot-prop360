import React from 'react'
import PageShell, { PageIntro, ToolPanel } from '../components/PageShell'
import PropertyCashflowLedger from './PropertyCashflowLedger'

export default function Ledger() {
  return (
    <PageShell title="OUR LEDGER" maxWidthClass="max-w-screen-2xl">
      <PageIntro
        eyebrow="OUR LEDGER"
        title="Cashflow report"
        description="Review all property cashflows, activities, and export ledger data."
      />
      <ToolPanel className="animate-welcome-rise">
        <PropertyCashflowLedger ledgerType="our" />
      </ToolPanel>
    </PageShell>
  )
}
