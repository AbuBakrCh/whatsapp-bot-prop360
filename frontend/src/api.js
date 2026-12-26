import axios from 'axios';
import { clearToken, getToken } from './auth/token';

const BASE = import.meta.env.VITE_API_BASE || 'http://127.0.0.1:8000';

function authHeaders(extra = {}) {
  const token = getToken();
  return token
    ? { ...extra, Authorization: `Bearer ${token}` }
    : { ...extra };
}

function notifyUnauthorized() {
  clearToken();
  window.dispatchEvent(new Event('console:unauthorized'));
}

axios.interceptors.request.use((config) => {
  const token = getToken();
  if (token) {
    config.headers = config.headers || {};
    config.headers.Authorization = `Bearer ${token}`;
  }
  return config;
});

axios.interceptors.response.use(
  (response) => response,
  (error) => {
    if (error?.response?.status === 401) {
      notifyUnauthorized();
    }
    return Promise.reject(error);
  }
);

async function apiFetch(path, options = {}) {
  const headers = authHeaders(options.headers || {});
  const res = await fetch(`${BASE}${path}`, { ...options, headers });
  if (res.status === 401) {
    notifyUnauthorized();
  }
  return res;
}

export async function loginWithGoogleCredential(idToken) {
  const response = await axios.post(`${BASE}/auth/google`, { idToken });
  return response.data;
}

export async function fetchMe() {
  const response = await axios.get(`${BASE}/auth/me`);
  return response.data;
}

export async function logoutSession() {
  const response = await axios.post(`${BASE}/auth/logout`);
  return response.data;
}

export async function fetchAccessComponents() {
  const response = await axios.get(`${BASE}/access/components`);
  return response.data;
}

export async function searchAccessUsers(q = '', limit = 30) {
  const response = await axios.get(`${BASE}/access/users`, {
    params: { q, limit },
  });
  return response.data;
}

export async function updateUserAccess(email, componentIds) {
  const response = await axios.put(
    `${BASE}/access/users/${encodeURIComponent(email)}`,
    { componentIds }
  );
  return response.data;
}

export async function fetchSuperadmins() {
  const response = await axios.get(`${BASE}/access/superadmins`);
  return response.data;
}

export async function addSuperadmin(email) {
  const response = await axios.post(`${BASE}/access/superadmins`, { email });
  return response.data;
}

export async function removeSuperadmin(email) {
  const response = await axios.delete(
    `${BASE}/access/superadmins/${encodeURIComponent(email)}`
  );
  return response.data;
}

export async function getConversations(page = 1, limit = 20) {
  const res = await apiFetch(`/conversations?page=${page}&limit=${limit}`);
  if (!res.ok) throw new Error('Failed to fetch conversations');
  return res.json();
}

export async function getChat(clientNumber) {
  return axios.get(`${BASE}/chats/${encodeURIComponent(clientNumber)}`).then(r => r.data);
}

export async function sendMessage(clientNumber, message, adminNumber) {
  return axios.post(`${BASE}/send`, { client_number: clientNumber, message, admin_number: adminNumber }).then(r => r.data);
}

export async function getClientConfig(clientNumber) {
  return axios.get(`${BASE}/get-client-config`, { params: { clientNumber } })
              .then(r => r.data);
}

export async function toggleClientBot(clientNumber, botEnabled) {
  return axios.post(`${BASE}/client-bot-toggle`, { clientNumber, botEnabled })
              .then(r => r.data);
}

export async function getDetails(client) {
  return axios
    .get(`${BASE}/details`, { params: { client } })
    .then((r) => r.data);
}

export async function updateDetails(client, name, info) {
  return axios
    .put(`${BASE}/details`, { client, name, info })
    .then((r) => r.data);
}

export async function sendBulkEmailFile(driveLink) {
  const formData = new FormData();
  formData.append("drive_link", driveLink);

  const response = await axios.post(`${BASE}/send-bulk-email`, formData, {
    headers: { "Content-Type": "multipart/form-data" },
  });

  return response.data;
}

export const processBankStatementsFromDrive = async (folderLink, authToken, mapping) => {
  const payload = {
    folder_link: folderLink,
    auth_token: authToken,
    mapping
  };

  const response = await axios.post(
    `${BASE}/bank-statements/from-drive-folder`,
    payload,
    {
      headers: {
        "Content-Type": "application/json",
        Accept: "application/json",
      },
    }
  );

  return response.data;
};

export async function getDuplicates() {
  try {
    const response = await axios.get(`${BASE}/utilities/duplicates-v2`);
    return response.data;
  } catch (err) {
    console.error("Error fetching duplicates:", err);
    throw err;
  }
}

export async function getIncompleteTimetables({
  period = "yesterday",
  page = 1,
  pageSize = 20,
  q = "",
} = {}) {
  try {
    const params = { period, page, page_size: pageSize };
    if (q && q.trim()) params.q = q.trim();
    const response = await axios.get(`${BASE}/utilities/incomplete-timetables`, {
      params,
    });
    return response.data;
  } catch (err) {
    return {
      error:
        err.response?.data?.error ||
        err.response?.data?.detail ||
        "Failed to fetch incomplete timetables",
    };
  }
}

export async function getIncompleteTimetablesForUser(
  userId,
  period = "yesterday"
) {
  try {
    const response = await axios.get(
      `${BASE}/utilities/incomplete-timetables/${encodeURIComponent(userId)}`,
      { params: { period } }
    );
    return response.data;
  } catch (err) {
    return {
      error:
        err.response?.data?.error ||
        err.response?.data?.detail ||
        "Failed to fetch user incomplete timetables",
    };
  }
}

export async function getIncompleteCashflows({
  period = "yesterday",
  page = 1,
  pageSize = 20,
  q = "",
} = {}) {
  try {
    const params = { period, page, page_size: pageSize };
    if (q && q.trim()) params.q = q.trim();
    const response = await axios.get(`${BASE}/utilities/incomplete-cashflows`, {
      params,
    });
    return response.data;
  } catch (err) {
    return {
      error:
        err.response?.data?.error ||
        err.response?.data?.detail ||
        "Failed to fetch incomplete cashflows",
    };
  }
}

export async function getIncompleteCashflowsForUser(
  userId,
  period = "yesterday"
) {
  try {
    const response = await axios.get(
      `${BASE}/utilities/incomplete-cashflows/${encodeURIComponent(userId)}`,
      { params: { period } }
    );
    return response.data;
  } catch (err) {
    return {
      error:
        err.response?.data?.error ||
        err.response?.data?.detail ||
        "Failed to fetch user incomplete cashflows",
    };
  }
}

export async function getOperatorActivity({ view = "day", date } = {}) {
  try {
    const params = { view };
    if (date) params.date = date;
    const response = await axios.get(`${BASE}/utilities/operator-activity`, {
      params,
    });
    return response.data;
  } catch (err) {
    return {
      error:
        err.response?.data?.error ||
        err.response?.data?.detail ||
        "Failed to fetch operator activity",
    };
  }
}

export async function getOperatorActivityDetail(
  firebaseId,
  { view = "day", date } = {}
) {
  try {
    const params = { view };
    if (date) params.date = date;
    const response = await axios.get(
      `${BASE}/utilities/operator-activity/${encodeURIComponent(firebaseId)}`,
      { params }
    );
    return response.data;
  } catch (err) {
    return {
      error:
        err.response?.data?.error ||
        err.response?.data?.detail ||
        "Failed to fetch operator activity detail",
    };
  }
}

export async function generateClientMessages(date, prompt, merchantId) {
  try {
    const response = await axios.post(`${BASE}/utilities/activity/client-messages`, {
      date,
      prompt,
      merchantId
    });
    return response.data;
  } catch (err) {
    console.error("Error generating client messages:", err);
    throw err;
  }
}

export async function sendActivityEmails(merchantId, date) {
  try {
    const response = await axios.post(
      `${BASE}/utilities/activity/send-emails`,
      {
        merchantId,
        date
      }
    );
    return response.data;
  } catch (err) {
    console.error("Error sending emails:", err);
    throw err;
  }
}

export async function getPrompt(promptId) {
  try {
    const response = await axios.get(`${BASE}/utilities/prompts/get`, { params: { prompt_id: promptId } });
    return response.data;
  } catch (err) {
    console.error("Error fetching prompt:", err);
    throw err;
  }
}

export async function savePrompt(promptId, promptText) {
  try {
    const response = await axios.post(`${BASE}/utilities/prompts/save`, { prompt_id: promptId, prompt_text: promptText });
    return response.data;
  } catch (err) {
    console.error("Error saving prompt:", err);
    throw err;
  }
}

export async function addProperties(payload) {
  try {
    const response = await axios.post(`${BASE}/properties/add`, payload);
    return response.data;
  } catch (err) {
    console.error("Error adding properties:", err);
    throw err;
  }
}

export async function deleteProperties(payload) {
  try {
    const response = await axios.post(`${BASE}/properties/delete`, payload);
    return response.data;
  } catch (err) {
    console.error("Error deleting properties:", err);
    throw err;
  }
}

export async function addContacts(payload) {
  try {
    const response = await axios.post(`${BASE}/contacts/add`, payload);
    return response.data;
  } catch (err) {
    console.error("Error adding contacts:", err);
    throw err;
  }
}

export async function createContactFromInvoice(file) {
  const formData = new FormData();
  formData.append("file", file);
  try {
    const response = await axios.post(`${BASE}/contacts/from-invoice`, formData, {
      headers: { "Content-Type": "multipart/form-data" },
    });
    return response.data;
  } catch (err) {
    console.error("Error creating contact from invoice:", err);
    throw err;
  }
}

export async function deleteContacts(payload) {
  try {
    const response = await axios.post(`${BASE}/contacts/delete`, payload);
    return response.data;
  } catch (err) {
    console.error("Error deleting contacts:", err);
    throw err;
  }
}


export async function generateActivitySummaries(payload) {
  const response = await axios.post(`${BASE}/forms/group-by-client-property`, payload);
  return response.data;
}

export async function getActivitySummaryProgress(jobId) {
  const response = await axios.get(`${BASE}/forms/activity-summary-progress/${jobId}`);
  return response.data;
}

export async function getPropertyActivitySummaries() {
  try {
    const response = await axios.get(`${BASE}/property-activity-summaries`);
    return response.data;
  } catch (err) {
    console.error("Error fetching property activity summaries:", err);
    throw err;
  }
}

export async function updateActivitySummaryStatus(summaryId, status) {
  try {
    const response = await axios.patch(`${BASE}/activity-summary/${summaryId}/status`, { status });
    return response.data;
  } catch (err) {
    console.error("Failed to update summary status:", err);
    return { error: err.message || "Failed to update status" };
  }
}

export async function addTimetables(payload) {
  try {
    const response = await axios.post(`${BASE}/timetables/add`, payload);
    return response.data;
  } catch (err) {
    console.error("Error adding timetables:", err);
    throw err;
  }
}

export async function deleteTimetables(payload) {
  try {
    const response = await axios.post(`${BASE}/timetables/delete`, payload);
    return response.data;
  } catch (err) {
    console.error("Error deleting timetables:", err);
    throw err;
  }
}

export async function addCashflows(payload) {
  try {
    const response = await axios.post(`${BASE}/cashflows/add`, payload);
    return response.data;
  } catch (err) {
    console.error("Error adding cashflows:", err);
    throw err;
  }
}

export async function deleteCashflows(payload) {
  try {
    const response = await axios.post(`${BASE}/cashflows/delete`, payload);
    return response.data;
  } catch (err) {
    console.error("Error deleting cashflows:", err);
    throw err;
  }
}


export async function getCashflowLedger(
  {
    groupType = "property",
    groupId,
    activityPage = 1,
    activityPageSize = 10,
    ledgerType = "our",
    settingId,
  } = {}
) {
  try {
    const params = { activityPage, activityPageSize, ledgerType };
    if (groupType === "contact") {
      params.contactId = groupId;
    } else {
      params.propertyId = groupId;
    }
    if (settingId) {
      params.settingId = settingId;
    }
    const response = await axios.get(`${BASE}/cashflows/ledger`, { params });
    return response.data;
  } catch (err) {
    console.error("Error fetching ledger report:", err);
    throw err;
  }
}

export async function exportCashflowLedger({
  groupType = "property",
  groupId,
  ledgerType = "our",
  settingId,
} = {}) {
  try {
    const params = { ledgerType };
    if (groupType === "contact") {
      params.contactId = groupId;
    } else {
      params.propertyId = groupId;
    }
    if (settingId) {
      params.settingId = settingId;
    }
    const response = await axios.get(`${BASE}/cashflows/ledger/export`, {
      params,
      responseType: "blob",
    });
    const url = window.URL.createObjectURL(new Blob([response.data]));
    const link = document.createElement("a");
    link.href = url;
    link.setAttribute(
      "download",
      `${ledgerType}-ledger-report-${groupType}-${groupId}.xlsx`
    );
    document.body.appendChild(link);
    link.click();
    link.remove();
    window.URL.revokeObjectURL(url);
  } catch (err) {
    console.error("Error exporting cashflow ledger:", err);
    throw err;
  }
}

export async function listLedgerSettings(ledgerType) {
  try {
    const params = {};
    if (ledgerType) params.ledgerType = ledgerType;
    const response = await axios.get(`${BASE}/ledger-settings`, { params });
    return response.data?.settings || [];
  } catch (err) {
    console.error("Error listing ledger settings:", err);
    throw err;
  }
}

export async function getLedgerSetting(settingId) {
  try {
    const response = await axios.get(
      `${BASE}/ledger-settings/${encodeURIComponent(settingId)}`
    );
    return response.data?.setting;
  } catch (err) {
    console.error("Error fetching ledger setting:", err);
    throw err;
  }
}

export async function createLedgerSetting(payload) {
  try {
    const response = await axios.post(`${BASE}/ledger-settings`, payload);
    return response.data?.setting;
  } catch (err) {
    console.error("Error creating ledger setting:", err);
    throw err;
  }
}

export async function updateLedgerSetting(settingId, payload) {
  try {
    const response = await axios.put(
      `${BASE}/ledger-settings/${encodeURIComponent(settingId)}`,
      payload
    );
    return response.data?.setting;
  } catch (err) {
    console.error("Error updating ledger setting:", err);
    throw err;
  }
}

export async function deleteLedgerSetting(settingId) {
  try {
    const response = await axios.delete(
      `${BASE}/ledger-settings/${encodeURIComponent(settingId)}`
    );
    return response.data;
  } catch (err) {
    console.error("Error deleting ledger setting:", err);
    throw err;
  }
}
export async function getAccrualPaymentMatches({
  accrualStartDate,
  accrualEndDate,
  paymentStartDate,
  paymentEndDate,
  page = 1,
  pageSize = 20,
} = {}) {
  try {
    const response = await axios.get(`${BASE}/cashflows/accrual-payment-matches`, {
      params: {
        accrualStartDate,
        accrualEndDate,
        paymentStartDate,
        paymentEndDate,
        page,
        pageSize,
      },
    });
    return response.data;
  } catch (err) {
    console.error("Error fetching accrual-payment matches:", err);
    throw err;
  }
}

export async function mergeContacts(payload) {
  try {
    const response = await axios.post(`${BASE}/contacts/merge`, payload);
    return response.data;
  } catch (err) {
    console.error("Error merging contacts:", err);
    throw err;
  }
}

export async function controlJob(jobId, action) {
  try {
    const res = await axios.post(`${BASE}/jobs/${jobId}`, null, {
      params: { action },
    });
    return res.data;
  } catch (err) {
    console.error(`Failed to ${action} job ${jobId}:`, err);
    return { error: err.response?.data?.error || "Failed to control job" };
  }
}

export async function getExpiryJobControls() {
  try {
    const res = await axios.get(`${BASE}/job-control/expiry`);
    return res.data;
  } catch (err) {
    console.error("Error fetching expiry job controls:", err);
    throw err;
  }
}

export async function upsertExpiryJobRecipients(jobId, emails) {
  try {
    const res = await axios.post(`${BASE}/job-control/expiry/email-recipients`, {
      job_id: jobId,
      emails,
    });
    return res.data;
  } catch (err) {
    console.error(`Error updating recipients for job ${jobId}:`, err);
    throw err;
  }
}

export async function getJobEmailRecipients() {
  try {
    const res = await axios.get(`${BASE}/job-control/email-recipients`);
    return res.data;
  } catch (err) {
    console.error("Error fetching job email recipients:", err);
    throw err;
  }
}

export async function upsertJobEmailRecipients(jobId, to, cc) {
  try {
    const res = await axios.post(`${BASE}/job-control/email-recipients`, {
      job_id: jobId,
      to: to ?? "",
      cc: cc ?? "",
    });
    return res.data;
  } catch (err) {
    console.error(`Error updating email recipients for job ${jobId}:`, err);
    throw err;
  }
}

export async function startSpitogatosCrawler(payload) {
  try {
    const response = await axios.post(`${BASE}/crawler/spitogatos`, payload);
    return response.data;
  } catch (err) {
    return { error: err.response?.data?.detail || "Failed to start crawler" };
  }
}

export async function stopSpitogatosCrawler() {
  try {
    const response = await axios.post(`${BASE}/crawler/spitogatos/stop`);
    return response.data;
  } catch (err) {
    return { error: err.response?.data?.detail || "Failed to stop crawler" };
  }
}

export async function addPropertyFilter(payload) {
  try {
    const response = await axios.post(
      `${BASE}/property-filters/add`,
      payload
    );
    return response.data;
  } catch (err) {
    return {
      error:
        err.response?.data?.error ||
        err.response?.data?.detail ||
        "Failed to save filters",
    };
  }
}

export async function getPropertyFilter(email) {
  try {
    const response = await axios.get(
      `${BASE}/property-filters/${email}`
    );
    return response.data;
  } catch (err) {
    return {
      error:
        err.response?.data?.error ||
        err.response?.data?.detail ||
        "Failed to fetch filter",
    };
  }
}

export async function getSharePropertyJobStatus() {
  try {
    const res = await axios.get(`${BASE}/jobs/share-property`);
    return res.data;
  } catch (err) {
    return { error: "Failed to fetch job status." };
  }
}

export async function updateSharePropertyJobStatus(status) {
  try {
    const res = await axios.patch(`${BASE}/jobs/share-property`, {
      status, // "enable" or "disable"
    });
    return res.data;
  } catch (err) {
    return { error: "Request failed." };
  }
}

export async function getAllPropertyFilters(page = 1, limit = 10) {
  try {
    const response = await axios.get(
      `${BASE}/property-filters`,
      {
        params: { page, page_size: limit }
      }
    );

    return response.data;
  } catch (err) {
    return {
      error:
        err.response?.data?.error ||
        err.response?.data?.detail ||
        "Failed to fetch filters",
    };
  }
}

export async function deletePropertyFilter(email) {
  try {
    const res = await axios.delete(`${BASE}/property-filters/${email}`);
    return res.data;
  } catch (err) {
    return { error: "Failed to delete filter" };
  }
}

export async function searchGroupUsers(q, limit = 10, excludeIds = []) {
  try {
    const response = await axios.get(`${BASE}/groups/users/search`, {
      params: {
        q,
        limit,
        exclude: excludeIds.length ? excludeIds.join(",") : undefined,
      },
    });
    return response.data;
  } catch (err) {
    return {
      error:
        err.response?.data?.error ||
        err.response?.data?.detail ||
        "Failed to search users",
    };
  }
}

export async function getGroups(page = 1, limit = 10) {
  try {
    const response = await axios.get(`${BASE}/groups`, {
      params: { page, page_size: limit },
    });
    return response.data;
  } catch (err) {
    return {
      error:
        err.response?.data?.error ||
        err.response?.data?.detail ||
        "Failed to fetch groups",
    };
  }
}

export async function getGroup(groupId) {
  try {
    const response = await axios.get(
      `${BASE}/groups/${encodeURIComponent(groupId)}`
    );
    return response.data;
  } catch (err) {
    return {
      error:
        err.response?.data?.error ||
        err.response?.data?.detail ||
        "Failed to fetch group",
    };
  }
}

export async function createGroup(payload) {
  try {
    const response = await axios.post(`${BASE}/groups`, payload);
    return response.data;
  } catch (err) {
    return {
      error:
        err.response?.data?.error ||
        err.response?.data?.detail ||
        "Failed to create group",
    };
  }
}

export async function updateGroup(groupId, payload) {
  try {
    const response = await axios.put(
      `${BASE}/groups/${encodeURIComponent(groupId)}`,
      payload
    );
    return response.data;
  } catch (err) {
    return {
      error:
        err.response?.data?.error ||
        err.response?.data?.detail ||
        "Failed to update group",
    };
  }
}

export async function deleteGroup(groupId) {
  try {
    const res = await axios.delete(
      `${BASE}/groups/${encodeURIComponent(groupId)}`
    );
    return res.data;
  } catch (err) {
    return { error: "Failed to delete group" };
  }
}

export async function searchGroups(q, limit = 500, excludeIds = []) {
  try {
    const response = await axios.get(`${BASE}/groups/search`, {
      params: {
        q,
        limit,
        exclude: excludeIds.length ? excludeIds.join(",") : undefined,
      },
    });
    return response.data;
  } catch (err) {
    return {
      error:
        err.response?.data?.error ||
        err.response?.data?.detail ||
        "Failed to search groups",
    };
  }
}

export async function shareWithGroups(payload) {
  try {
    const response = await axios.post(`${BASE}/groups/share`, payload);
    return response.data;
  } catch (err) {
    return {
      error:
        err.response?.data?.error ||
        err.response?.data?.detail ||
        "Failed to share",
    };
  }
}

export async function searchContacts(q, limit = 15) {
  try {
    const response = await axios.get(`${BASE}/contacts/search`, {
      params: { q, limit },
    });
    return response.data;
  } catch (err) {
    return {
      error:
        err.response?.data?.error ||
        err.response?.data?.detail ||
        "Failed to search contacts",
    };
  }
}

export async function searchProperties(q, limit = 15) {
  try {
    const response = await axios.get(`${BASE}/properties/search`, {
      params: { q, limit },
    });
    return response.data;
  } catch (err) {
    return {
      error:
        err.response?.data?.error ||
        err.response?.data?.detail ||
        "Failed to search properties",
    };
  }
}

export async function searchEntities(type, q, limit = 15) {
  try {
    const response = await axios.get(`${BASE}/utilities/entities/search`, {
      params: { type, q, limit },
    });
    return response.data;
  } catch (err) {
    return {
      error:
        err.response?.data?.error ||
        err.response?.data?.detail ||
        "Failed to search entities",
    };
  }
}

export async function unshareEntity(payload) {
  try {
    const response = await axios.post(
      `${BASE}/utilities/entities/unshare`,
      payload
    );
    return response.data;
  } catch (err) {
    return {
      error:
        err.response?.data?.error ||
        err.response?.data?.detail ||
        "Failed to unshare entity",
    };
  }
}

export async function getRecurrentAccrualDocumentTypes() {
  try {
    const response = await axios.get(`${BASE}/recurrent-accruals/document-types`);
    return response.data;
  } catch (err) {
    return {
      error:
        err.response?.data?.error ||
        err.response?.data?.detail ||
        "Failed to load document types",
    };
  }
}

export async function createRecurrentAccrualSchedule(payload) {
  try {
    const response = await axios.post(`${BASE}/recurrent-accruals`, payload);
    return response.data;
  } catch (err) {
    return {
      error:
        err.response?.data?.error ||
        err.response?.data?.detail ||
        "Failed to create schedule",
    };
  }
}

export async function listRecurrentAccrualSchedules(ownerPid = "") {
  try {
    const response = await axios.get(`${BASE}/recurrent-accruals`, {
      params: ownerPid ? { ownerPid } : {},
    });
    return response.data;
  } catch (err) {
    return {
      error:
        err.response?.data?.error ||
        err.response?.data?.detail ||
        "Failed to load schedules",
    };
  }
}

export async function exportRecurrentAccrualSchedules(ownerPid = "") {
  try {
    const response = await axios.get(`${BASE}/recurrent-accruals/export`, {
      params: ownerPid ? { ownerPid } : {},
      responseType: "blob",
    });
    const url = window.URL.createObjectURL(new Blob([response.data]));
    const link = document.createElement("a");
    link.href = url;
    link.setAttribute("download", "recurrent-accruals-report.xlsx");
    document.body.appendChild(link);
    link.click();
    link.remove();
    window.URL.revokeObjectURL(url);
  } catch (err) {
    console.error("Error exporting recurrent accruals:", err);
    throw err;
  }
}

export async function updateRecurrentAccrualSchedule(scheduleId, payload) {
  try {
    const response = await axios.patch(
      `${BASE}/recurrent-accruals/${encodeURIComponent(scheduleId)}`,
      payload
    );
    return response.data;
  } catch (err) {
    return {
      error:
        err.response?.data?.error ||
        err.response?.data?.detail ||
        "Failed to update schedule",
    };
  }
}

function bankImportError(err, fallback) {
  return {
    error:
      err.response?.data?.error ||
      err.response?.data?.detail ||
      fallback,
  };
}

export async function listBankImportAccounts() {
  try {
    const response = await axios.get(`${BASE}/bank-imports/accounts`);
    return response.data;
  } catch (err) {
    return bankImportError(err, "Failed to load bank accounts");
  }
}

export async function createBankImportAccount(payload) {
  try {
    const response = await axios.post(`${BASE}/bank-imports/accounts`, payload);
    return response.data;
  } catch (err) {
    return bankImportError(err, "Failed to create account");
  }
}

export async function listBankImportPayees() {
  try {
    const response = await axios.get(`${BASE}/bank-imports/payees`);
    return response.data;
  } catch (err) {
    return bankImportError(err, "Failed to load payees");
  }
}

export async function createBankImportPayee(payload) {
  try {
    const response = await axios.post(`${BASE}/bank-imports/payees`, payload);
    return response.data;
  } catch (err) {
    return bankImportError(err, "Failed to create payee");
  }
}

export async function deleteBankImportPayee(payeeId) {
  try {
    const response = await axios.delete(
      `${BASE}/bank-imports/payees/${encodeURIComponent(payeeId)}`
    );
    return response.data;
  } catch (err) {
    return bankImportError(err, "Failed to delete payee");
  }
}

export async function getBankImportTrxDescriptions() {
  try {
    const response = await axios.get(`${BASE}/bank-imports/trx-descriptions`);
    return response.data;
  } catch (err) {
    return bankImportError(err, "Failed to load categories");
  }
}

export async function listBankImports() {
  try {
    const response = await axios.get(`${BASE}/bank-imports`);
    return response.data;
  } catch (err) {
    return bankImportError(err, "Failed to list imports");
  }
}

export async function uploadBankImport(accountId, file, savedBy = "") {
  try {
    const formData = new FormData();
    formData.append("accountId", accountId);
    formData.append("file", file);
    if (savedBy) formData.append("savedBy", savedBy);
    const response = await axios.post(`${BASE}/bank-imports/upload`, formData, {
      headers: { "Content-Type": "multipart/form-data" },
    });
    return response.data;
  } catch (err) {
    return bankImportError(err, "Failed to upload statement");
  }
}

export async function getBankImport(importId) {
  try {
    const response = await axios.get(
      `${BASE}/bank-imports/${encodeURIComponent(importId)}`
    );
    return response.data;
  } catch (err) {
    return bankImportError(err, "Failed to load import");
  }
}

export async function deleteBankImport(importId) {
  try {
    const response = await axios.delete(
      `${BASE}/bank-imports/${encodeURIComponent(importId)}`
    );
    return response.data;
  } catch (err) {
    return bankImportError(err, "Failed to delete import");
  }
}

export async function patchBankImport(importId, payload) {
  try {
    const response = await axios.patch(
      `${BASE}/bank-imports/${encodeURIComponent(importId)}`,
      payload
    );
    return response.data;
  } catch (err) {
    return bankImportError(err, "Failed to update import");
  }
}

export async function saveBankImport(importId, savedBy = "") {
  try {
    const response = await axios.post(
      `${BASE}/bank-imports/${encodeURIComponent(importId)}/save`,
      { savedBy }
    );
    return response.data;
  } catch (err) {
    return bankImportError(err, "Failed to save import");
  }
}

export async function createBankImportContact(name) {
  try {
    const response = await axios.post(`${BASE}/bank-imports/contacts`, {
      name,
    });
    return response.data;
  } catch (err) {
    return bankImportError(err, "Failed to create contact");
  }
}

export async function extractExpenseSheetAccruals(file) {
  try {
    const formData = new FormData();
    formData.append("file", file);
    const response = await axios.post(
      `${BASE}/expense-sheet-accruals/extract`,
      formData,
      {
        headers: { "Content-Type": "multipart/form-data" },
        timeout: 180000,
      }
    );
    return response.data;
  } catch (err) {
    return {
      error:
        err.response?.data?.detail ||
        err.response?.data?.error ||
        err.message ||
        "Failed to extract expense sheet",
    };
  }
}

export async function createExpenseSheetAccruals(file, payload) {
  try {
    const formData = new FormData();
    formData.append("file", file);
    formData.append("lines", JSON.stringify(payload?.lines || []));
    const response = await axios.post(
      `${BASE}/expense-sheet-accruals/create`,
      formData,
      {
        headers: { "Content-Type": "multipart/form-data" },
        timeout: 300000,
      }
    );
    return response.data;
  } catch (err) {
    return {
      error:
        err.response?.data?.detail ||
        err.response?.data?.error ||
        err.message ||
        "Failed to create expense sheet accruals",
    };
  }
}