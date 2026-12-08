import React from 'react'
import PageShell, { PageIntro, ToolPanel } from '../components/PageShell'
import PropertyCashflowLedger from './PropertyCashflowLedger'

export default function MyLedger() {
  return (
    <PageShell title="Client's Ledger" maxWidthClass="max-w-screen-2xl">
      <PageIntro
        eyebrow="Client's Ledger"
        title="Client-facing balance view"
        description="Show what the client has been invoiced, what they have paid Solomon, and what they still owe."
      />
      <ToolPanel className="animate-welcome-rise">
        <PropertyCashflowLedger ledgerType="my" />
      </ToolPanel>
    </PageShell>
  )
}
