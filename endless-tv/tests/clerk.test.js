const request = require('supertest');
const { createApp } = require('../server/app');
const { Store } = require('../server/store');
const { waitlistSummary, API, PAGE } = require('../server/clerk');
const { tmpDir } = require('./helpers');

const NOW = Date.UTC(2026, 10, 30, 20, 0, 0);
const HOUR = 3600000;
const entries = [
  { id: 'w3', email_address: 'c@example.com', status: 'pending', created_at: NOW - 1 * HOUR },
  { id: 'w2', email_address: 'b@example.com', status: 'invited', created_at: NOW - 30 * HOUR },
  { id: 'w1', email_address: 'a@example.com', status: 'pending', created_at: NOW - 10 * 24 * HOUR },
  { id: 'w0', email_address: 'z@example.com', status: 'something-new', created_at: NOW - 11 * 24 * HOUR },
];
const answer = (body, status = 200) => jest.fn(async () => ({ ok: status < 400, status, json: async () => body }));

test('asks Clerk for the newest page of waitlist entries with the secret key', async () => {
  const fetcher = answer({ data: entries, total_count: 4 });
  await waitlistSummary({ secretKey: 'sk_live_x', fetcher, now: NOW });
  const [url, options] = fetcher.mock.calls[0];
  expect(url).toBe(`${API}/waitlist_entries?limit=${PAGE}&order_by=-created_at`);
  expect(options.headers).toEqual({ Authorization: 'Bearer sk_live_x' });
  expect(options.signal).toBeDefined();
});

test('sums the waitlist up: total, by status, the last day and week, and the newest sign-ups', async () => {
  const summary = await waitlistSummary({ secretKey: 'sk', fetcher: answer({ data: entries, total_count: 1234 }), now: NOW, recent: 2 });
  expect(summary).toEqual({
    total: 1234,  // Clerk's count, even when only the newest page is counted below
    counted: 4,
    byStatus: { pending: 2, invited: 1, completed: 0, rejected: 0 },
    last24h: 1,
    last7d: 2,
    latest: [
      { email: 'c@example.com', status: 'pending', createdAt: new Date(NOW - HOUR).toISOString() },
      { email: 'b@example.com', status: 'invited', createdAt: new Date(NOW - 30 * HOUR).toISOString() },
    ],
  });
});

test('copes with an answer without a total or entries', async () => {
  expect(await waitlistSummary({ secretKey: 'sk', fetcher: answer({ data: entries.slice(0, 1) }), now: NOW })).toMatchObject({ total: 1, counted: 1 });
  expect(await waitlistSummary({ secretKey: 'sk', fetcher: answer({}), now: NOW })).toMatchObject({ total: 0, counted: 0, latest: [] });
});

test('says what is wrong: no secret key, Clerk refusing, Clerk unreachable', async () => {
  await expect(waitlistSummary({ secretKey: '', fetcher: answer({}) })).rejects.toMatchObject({ status: 503, message: 'CLERK_SECRET_KEY is not set on the server' });
  await expect(waitlistSummary({ secretKey: 'sk', fetcher: answer({}, 401) })).rejects.toMatchObject({ status: 503, message: 'Clerk answered 401' });
  const offline = jest.fn(async () => { throw Object.assign(new Error('timed out'), { name: 'TimeoutError' }); });
  await expect(waitlistSummary({ secretKey: 'sk', fetcher: offline })).rejects.toMatchObject({ status: 503, message: 'Clerk could not be reached (TimeoutError)' });
});

describe('GET /api/waitlist', () => {
  async function app(options) {
    const store = await new Store(tmpDir()).init();
    return createApp({ store, token: 'tok', ...options });
  }
  const auth = { Authorization: 'Bearer tok' };

  test('is for the upload token only: it holds people\'s emails', async () => {
    const fetcher = answer({ data: entries, total_count: 4 });
    const server = await app({ clerkSecretKey: 'sk', fetcher });
    await request(server).get('/api/waitlist').expect(401);
    await request(server).get('/api/waitlist').set('Authorization', 'Bearer wrong').expect(401);
    expect(fetcher).not.toHaveBeenCalled();
  });

  test('answers the summary, never cached, with up to `recent` sign-ups (0-100, 20 by default; 0: counts alone)', async () => {
    const server = await app({ clerkSecretKey: 'sk', fetcher: answer({ data: entries, total_count: 4 }) });
    const res = await request(server).get('/api/waitlist').set(auth).expect(200);
    expect(res.headers['cache-control']).toBe('no-store');
    expect(res.body).toMatchObject({ total: 4, counted: 4, byStatus: { pending: 2, invited: 1 } });
    expect(res.body.latest).toHaveLength(4);
    expect((await request(server).get('/api/waitlist?recent=1').set(auth)).body.latest).toHaveLength(1);
    const countsOnly = (await request(server).get('/api/waitlist?recent=0').set(auth)).body;
    expect(countsOnly).toMatchObject({ total: 4, latest: [] });
    expect((await request(server).get('/api/waitlist?recent=-3').set(auth)).body.latest).toHaveLength(0);
    expect((await request(server).get('/api/waitlist?recent=500').set(auth)).body.latest).toHaveLength(4);
    expect((await request(server).get('/api/waitlist?recent=abc').set(auth)).body.latest).toHaveLength(4);
  });

  test('without the secret key it says so (503)', async () => {
    const res = await request(await app({})).get('/api/waitlist').set(auth).expect(503);
    expect(res.body).toEqual({ error: 'CLERK_SECRET_KEY is not set on the server' });
  });
});
