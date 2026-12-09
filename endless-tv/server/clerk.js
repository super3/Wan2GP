// SitBack's waitlist as Clerk keeps it (the My channels page adds to it with Clerk.joinWaitlist), read from Clerk's Backend
// API with CLERK_SECRET_KEY. Only the upload token can ask (GET /api/waitlist): the answer holds people's emails.
const { HttpError } = require('./store');

const API = 'https://api.clerk.com/v1';
const PAGE = 500;  // Clerk's largest page: the newest 500 are counted, total_count says how many there are in all
const STATUSES = ['pending', 'invited', 'completed', 'rejected'];
const DAY_MS = 86400000;

// { total, counted, byStatus, last24h, last7d, latest: [{ email, status, createdAt }] }, newest first.
async function waitlistSummary({ secretKey, fetcher, recent = 20, now = Date.now(), timeoutMs = 10000 }) {
  if (!secretKey) throw new HttpError(503, 'CLERK_SECRET_KEY is not set on the server');
  let response;
  try {
    response = await fetcher(`${API}/waitlist_entries?limit=${PAGE}&order_by=-created_at`, {
      headers: { Authorization: `Bearer ${secretKey}` },
      signal: AbortSignal.timeout(timeoutMs),
    });
  } catch (error) {
    throw new HttpError(503, `Clerk could not be reached (${error.name})`);
  }
  if (!response.ok) throw new HttpError(503, `Clerk answered ${response.status}`);
  const body = await response.json();
  const entries = Array.isArray(body.data) ? body.data : [];
  const byStatus = Object.fromEntries(STATUSES.map((status) => [status, 0]));
  for (const entry of entries) if (entry.status in byStatus) byStatus[entry.status] += 1;
  const since = (ms) => entries.filter((entry) => entry.created_at >= now - ms).length;
  return {
    total: typeof body.total_count === 'number' ? body.total_count : entries.length,
    counted: entries.length,
    byStatus,
    last24h: since(DAY_MS),
    last7d: since(7 * DAY_MS),
    latest: entries.slice(0, recent).map((entry) => ({
      email: entry.email_address, status: entry.status, createdAt: new Date(entry.created_at).toISOString(),
    })),
  };
}

module.exports = { waitlistSummary, API, PAGE };
