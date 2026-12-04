import React from 'react'
import PageShell, { PageIntro, ToolPanel } from '../components/PageShell'
import PropertyCashflowLedger from './PropertyCashflowLedger'

export default function MyLedger() {
  return (
    <PageShell title="MY LEDGER" maxWidthClass="max-w-screen-2xl">
      <PageIntro
        eyebrow="MY LEDGER"
        title="Cashflow report"
        description="Same as OUR LEDGER, excluding Third Party Invoice cashflows."
      />
      <ToolPanel className="animate-welcome-rise">
        <PropertyCashflowLedger ledgerType="my" />
      </ToolPanel>
    </PageShell>
  )
}
