/** Mirrors backend services/console_components.py — section + tool IDs. */

export const SECTION_COMPONENT_BY_PATH = {
  '/utilities': 'utilities',
  '/important-links': 'important-links',
  '/spitogatos': 'spitogatos',
  '/ledger': 'ledger',
  '/ledger/settings': 'ledger',
  '/my-ledger': 'my-ledger',
  '/my-ledger/settings': 'my-ledger',
  '/cashflow-matching': 'cashflow-matching',
  '/groups': 'groups',
  '/messenger': 'messenger',
  '/access-control': 'access-control',
}

export const COMPONENT_CATALOG = [
  {
    group: 'Sections',
    items: [
      { id: 'utilities', label: 'Utilities' },
      { id: 'important-links', label: 'Important links' },
      { id: 'spitogatos', label: 'Spitogatos' },
      { id: 'ledger', label: 'Our Ledger (Solomon)' },
      { id: 'my-ledger', label: "Client's Ledger" },
      { id: 'cashflow-matching', label: 'Accrual–Payment Matching' },
      { id: 'groups', label: 'Groups' },
      { id: 'messenger', label: 'WhatsApp Messenger' },
    ],
  },
  {
    group: 'Utilities — Messaging',
    items: [
      { id: 'bulk-email', label: 'Send Bulk Email' },
      { id: 'client-messages', label: 'Client Messages' },
      { id: 'activity-summaries', label: 'Activity Summaries' },
      { id: 'property-summaries', label: 'Property Summaries' },
      { id: 'incomplete-timetables', label: 'Incomplete Timetables' },
      { id: 'incomplete-cashflows', label: 'Incomplete Cashflows' },
    ],
  },
  {
    group: 'Utilities — Analytics',
    items: [{ id: 'operator-activity', label: 'Operator Activity' }],
  },
  {
    group: 'Utilities — Data',
    items: [
      { id: 'process-docs', label: 'Process Documents' },
      { id: 'duplicates', label: 'Duplicate Contacts' },
      { id: 'properties', label: 'Manage Properties' },
      { id: 'contacts', label: 'Manage Contacts' },
      { id: 'contact-from-invoice', label: 'Contact from Invoice' },
      { id: 'merge-contacts', label: 'Merge Contacts' },
      { id: 'unshare-entity', label: 'Unshare Entity' },
    ],
  },
  {
    group: 'Utilities — Finance',
    items: [
      { id: 'timetables', label: 'Manage Timetables' },
      { id: 'cashflows', label: 'Manage Cashflows' },
      { id: 'recurrent-accruals', label: 'Recurrent Accruals' },
      { id: 'expense-sheet-accruals', label: 'Expense Sheet Accruals' },
      { id: 'bank-statement-import', label: 'Bank Statement Import' },
      { id: 'generate-invoice', label: 'Generate Invoice' },
    ],
  },
  {
    group: 'Utilities — Jobs',
    items: [
      { id: 'daily-activity', label: 'Daily Activity Jobs' },
      { id: 'incomplete-timetables-email', label: 'Incomplete Timetables Email' },
      { id: 'incomplete-cashflows-email', label: 'Incomplete Cashflows Email' },
      { id: 'operator-activity-email', label: 'Operator Activity Email' },
      { id: 'sync-cashflow-refs', label: 'Sync Cashflow Refs' },
      { id: 'recurrent-accruals-job', label: 'Recurrent Accruals Job' },
      { id: 'sync-timetable-refs', label: 'Sync Timetable Refs' },
      { id: 'expiry-jobs', label: 'Expiry Jobs' },
      { id: 'job-email-recipients', label: 'Job Email Recipients' },
    ],
  },
  {
    group: 'Spitogatos tools',
    items: [
      { id: 'filters', label: 'Store Client Filters' },
      { id: 'crawler', label: 'Spitogatos Crawler' },
      { id: 'share-job', label: 'Share Property Job' },
      { id: 'saved-filters', label: 'Saved Filters' },
    ],
  },
  {
    group: 'Groups tools',
    items: [
      { id: 'form', label: 'Create / Edit Group' },
      { id: 'list', label: 'Groups List' },
      { id: 'share', label: 'Share with Groups' },
    ],
  },
]
