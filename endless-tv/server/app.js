// The Express app: the public guide and watch pages, the read API they use, and the upload API the GPU boxes use.
const crypto = require('crypto');
const fs = require('fs');
const fsp = require('fs/promises');
const path = require('path');
const express = require('express');
const { Store, HttpError } = require('./store');
const { receive, imageExtension } = require('./upload');
const { looksLikeMp4, mp4Duration } = require('./mp4');
const { Fragmenter } = require('./fmp4');
const { waitlistSummary } = require('./clerk');
const Api = require('../public/js/api.js');

const PUBLIC_DIR = path.join(__dirname, '..', 'public');
const CSP = [
  "default-src 'self'",
  "script-src 'self' https://cloud.umami.is",  // Umami analytics (public/js/analytics.js), which reports to gateway.umami.is
  "style-src 'self' https://fonts.googleapis.com",
  'font-src https://fonts.gstatic.com',
  "img-src 'self' data:",
  "media-src 'self' blob:",  // blob: the players that join clips with Media Source Extensions
  "connect-src 'self' https://gateway.umami.is",
  "object-src 'none'",
  "base-uri 'none'",
  "frame-ancestors 'none'",
].join('; ');

// sitback.tv is GitHub Pages: its pages read the channel list from here, cross-origin, so those origins (and a local copy
// of the pages) may. The GPU boxes' upload scripts send no Origin and need no CORS; it never gates them.
const PAGE_ORIGINS = new Set(['https://sitback.tv', 'https://www.sitback.tv']);
const pageOrigin = (origin) => PAGE_ORIGINS.has(origin) || /^http:\/\/(localhost|127\.0\.0\.1)(:\d+)?$/.test(origin || '');

const mediaUrl = (channel, file) => (file ? `/media/${channel.id}/${file}` : null);
// A clip in fragments, for the players that join clips without a gap (server/fmp4.js): index.json, init.mp4, <n>.m4s.
// `f1` versions the cutting, so a change to it gets new URLs past the caches.
const streamUrl = (channel, file) => `/media/${channel.id}/${file}/f1/`;

// A channel as the public pages see it.
function publicChannel(channel) {
  return {
    id: channel.id,
    number: channel.number,
    name: channel.name,
    genre: channel.genre,
    live: channel.live === true,
    loopStart: channel.loopStart || null,
    blurb: channel.blurb,
    schedule: channel.schedule,
    logo: mediaUrl(channel, channel.logo),
    poster: mediaUrl(channel, channel.poster),
    clips: channel.clips.map((clip) => ({
      id: clip.id, url: mediaUrl(channel, clip.file), stream: streamUrl(channel, clip.file), duration: clip.duration, title: clip.title, prompt: clip.prompt,
      seed: clip.seed, generateS: clip.generateS, run: clip.run, createdAt: clip.createdAt,
    })),
    updatedAt: channel.updatedAt,
  };
}

function finiteOrUndefined(value) {
  const number = Number(value);
  return value === undefined || value === '' || !Number.isFinite(number) ? undefined : number;
}

// Only requests carrying the upload token may write. Without a token configured, nothing may.
function requireToken(token) {
  const expected = token ? crypto.createHash('sha256').update(token).digest() : null;
  return (req, res, next) => {
    if (!expected) return next(new HttpError(503, 'uploads are off: set INGEST_TOKEN on the server'));
    const match = /^Bearer (.+)$/.exec(req.headers.authorization || '');
    const given = crypto.createHash('sha256').update(match ? match[1] : '').digest();
    if (!match || !crypto.timingSafeEqual(given, expected)) return next(new HttpError(401, 'wrong or missing token'));
    return next();
  };
}

// Clip uploads to one channel: the upload token, or that channel's own upload key (handed to a GPU box rendering it live,
// so the box never holds the token, and revoked when the render is done).
function requireTokenOrChannelKey(auth, store, channelParam) {
  return (req, res, next) => {
    const match = /^Bearer (.+)$/.exec(req.headers.authorization || '');
    const channel = match && store.get(channelParam(req));
    if (channel && channel.uploadKeyHash) {
      const given = crypto.createHash('sha256').update(match[1]).digest();
      if (crypto.timingSafeEqual(given, Buffer.from(channel.uploadKeyHash, 'hex'))) return next();
    }
    return auth(req, res, next);
  };
}

// A link the site may show (the Discord invite): only an https URL, anything else shows nothing.
function httpsUrl(value) {
  return typeof value === 'string' && /^https:\/\/[^\s"'<>]+$/.test(value) ? value : null;
}

function createApp({ store, token = '', maxUploadBytes = 300e6, persistent = false, discordUrl = '', clerkSecretKey = '', fetcher = fetch }) {
  const app = express();
  app.disable('x-powered-by');
  app.set('trust proxy', true);  // behind Railway's proxy
  const auth = requireToken(token);
  const json = express.json({ limit: '1mb' });
  const site = { discord: httpsUrl(discordUrl) };  // what the pages show besides the channels
  const fragmenter = new Fragmenter();

  app.use((req, res, next) => {
    res.set({ 'X-Content-Type-Options': 'nosniff', 'Referrer-Policy': 'strict-origin-when-cross-origin', 'Content-Security-Policy': CSP });
    next();
  });

  app.use('/api', (req, res, next) => {
    res.vary('Origin');
    const origin = req.get('Origin');
    if ((req.method === 'GET' || req.method === 'HEAD') && pageOrigin(origin)) res.set('Access-Control-Allow-Origin', origin);
    next();
  });

  const channelParam = (req) => {
    if (!Store.validId(req.params.id)) throw new HttpError(400, 'channel ids are lowercase letters, digits and dashes');
    return req.params.id;
  };

  app.get('/health', async (req, res) => {
    // uptime and memory show restarts and memory pressure from outside (Railway restarts the app when it crashes)
    res.json({ status: 'ok', persistent, uploads: Boolean(token), ...(await store.usage()), uptimeS: Math.round(process.uptime()),
      memoryMB: Math.round(process.memoryUsage().rss / 1e6), timestamp: new Date().toISOString() });
  });

  // --- read API (public) -------------------------------------------------------------------------------------------
  app.get('/api/channels', (req, res) => {
    res.set('Cache-Control', 'no-cache');
    res.json({ now: Date.now(), site, channels: store.list().map(publicChannel) });
  });

  app.get('/api/channels/:id', (req, res) => {
    res.set('Cache-Control', 'no-cache');
    res.json({ now: Date.now(), channel: publicChannel(store.require(channelParam(req))) });
  });

  // Polls between two new runs share one listing (store.listRuns) and so one JSON body: listings can be tens of MB.
  const runsBodies = new WeakMap();
  app.get('/api/runs', async (req, res) => {
    res.set('Cache-Control', 'no-cache');
    const runs = await store.listRuns();
    if (!runsBodies.has(runs)) runsBodies.set(runs, Buffer.from(JSON.stringify({ runs })));  // bytes, so no response copies them
    res.type('json').send(runsBodies.get(runs));
  });

  // --- upload API (token) ------------------------------------------------------------------------------------------
  app.put('/api/channels/:id', auth, json, async (req, res) => {
    const channel = await store.upsertChannel(channelParam(req), req.body || {});
    res.json({ channel: publicChannel(channel) });
  });

  app.delete('/api/channels/:id', auth, async (req, res) => {
    await store.removeChannel(channelParam(req));
    res.status(204).end();
  });

  app.put('/api/channels/:id/:kind', auth, async (req, res) => {
    const id = channelParam(req);
    if (!['logo', 'poster'].includes(req.params.kind)) throw new HttpError(404, 'not found');
    store.require(id);
    const upload = await receive(req, store.tmpDir, Math.min(maxUploadBytes, 10e6));
    try {
      const extension = await imageExtension(upload.path, upload.head);
      if (!extension) throw new HttpError(415, 'send a PNG, JPEG, WebP or script-free SVG');
      const channel = await store.setImage(id, req.params.kind, upload.path, extension);
      res.json({ channel: publicChannel(channel) });
    } finally {
      await fsp.rm(upload.path, { force: true });
    }
  });

  // A clip: the MP4 as the body, its details in the query string (and a long prompt in X-Clip-Prompt, URI-encoded).
  app.post('/api/channels/:id/clips', requireTokenOrChannelKey(auth, store, channelParam), async (req, res) => {
    const id = channelParam(req);
    store.require(id);
    const upload = await receive(req, store.tmpDir, maxUploadBytes);
    try {
      if (!looksLikeMp4(upload.head)) throw new HttpError(415, 'send an MP4');
      const duration = await mp4Duration(upload.path);
      if (!(duration > 0)) throw new HttpError(422, 'could not read the MP4 duration');
      let prompt = req.query.prompt;
      if (req.headers['x-clip-prompt']) {
        try {
          prompt = decodeURIComponent(req.headers['x-clip-prompt']);
        } catch {
          throw new HttpError(400, 'X-Clip-Prompt must be URI-encoded');
        }
      }
      const clip = await store.addClip(id, upload.path, {
        duration, bytes: upload.bytes, title: req.query.title, prompt, run: req.query.run,
        seed: finiteOrUndefined(req.query.seed), sequence: finiteOrUndefined(req.query.sequence), generateS: finiteOrUndefined(req.query.generate_s),
      });
      res.status(201).json({ clip: publicChannel({ ...store.get(id), clips: [clip] }).clips[0] });
    } finally {
      await fsp.rm(upload.path, { force: true });
    }
  });

  app.delete('/api/channels/:id/clips/:clipId', auth, async (req, res) => {
    await store.removeClip(channelParam(req), req.params.clipId);
    res.status(204).end();
  });

  // The personal-channels waitlist (Clerk's), for the owner: how many, by status, how many lately, and the newest sign-ups
  // (`recent` of them, 0-100, 20 by default; 0 for the counts alone).
  app.get('/api/waitlist', auth, async (req, res) => {
    const asked = Math.floor(Number(req.query.recent));
    const recent = Number.isFinite(asked) ? Math.min(100, Math.max(0, asked)) : 20;
    res.set('Cache-Control', 'no-store');
    res.json(await waitlistSummary({ secretKey: clerkSecretKey, fetcher, recent }));
  });

  app.post('/api/runs', auth, json, async (req, res) => {
    if (!req.body || typeof req.body !== 'object' || Array.isArray(req.body)) throw new HttpError(400, 'send the run as a JSON object');
    res.status(201).json({ run: await store.addRun(req.body) });
  });

  // --- media and pages ---------------------------------------------------------------------------------------------
  // A clip's fragments (streamUrl), cut from the stored file when asked for. The pages on sitback.tv fetch them, so
  // those origins may read them; like the files, they never change.
  app.get('/media/:id/:file/f1/:piece', async (req, res) => {
    const channel = store.get(channelParam(req));
    const clip = channel && channel.clips.find((c) => c.file === req.params.file);
    if (!clip) throw new HttpError(404, 'not found');
    res.vary('Origin');
    const origin = req.get('Origin');
    if (pageOrigin(origin)) res.set('Access-Control-Allow-Origin', origin);
    const file = path.join(store.mediaDir, channel.id, clip.file);
    const piece = /^(?:(index)\.json|(init)\.mp4|(\d{1,6})\.m4s)$/.exec(req.params.piece) || [];
    let body = null;
    if (piece[1]) body = await fragmenter.index(file);
    else if (piece[2]) body = await fragmenter.init(file);
    else if (piece[3]) body = await fragmenter.fragment(file, Number(piece[3]));
    if (!body) throw new HttpError(404, 'not found');
    res.set({ 'Cache-Control': 'public, max-age=31536000, immutable', 'Content-Security-Policy': "default-src 'none'; sandbox" });
    if (piece[1]) res.json(body);
    else res.type('video/mp4').send(body);
  });

  // Every media file name is new, so browsers and Railway's edge cache may keep them for good. Uploaded files are
  // sandboxed: an SVG opened on its own can't run anything.
  app.use('/media', express.static(store.mediaDir, {
    immutable: true,
    maxAge: '365d',
    index: false,
    dotfiles: 'ignore',
    setHeaders: (res) => res.set('Content-Security-Policy', "default-src 'none'; style-src 'unsafe-inline'; sandbox"),
  }));

  app.get('/watch/:id', (req, res) => {
    channelParam(req);
    res.sendFile(path.join(PUBLIC_DIR, 'watch.html'));
  });

  // A channel's own link, /<id> (the guide's address when a channel is picked): on GitHub Pages a page with the channel's
  // link preview (server/share.js) sends the browser on; here the guide is one redirect away, keeping ?at= and ?genre=.
  // Those pages (public/<id>.html) are never served from here: their script is inline, which this site's CSP blocks.
  const sharePages = new Set(fs.readdirSync(PUBLIC_DIR).map((name) => (/^(.+)\.html$/.exec(name) || [])[1]).filter(Api.channelPath));
  app.get('/:id', (req, res, next) => {
    const id = req.params.id;
    if (!Api.channelPath(id) || !(store.get(id) || sharePages.has(id))) return next();
    const query = req.originalUrl.split('?')[1];
    res.redirect(302, `/?ch=${id}${query ? `&${query}` : ''}`);
  });

  // The pages, scripts and styles: browsers check for a newer copy on every load (a cheap 304 when nothing changed), so a
  // deploy reaches everyone at once. A TV that kept a 5-minute copy of one old script broke on a new page.
  app.use(express.static(PUBLIC_DIR, { extensions: ['html'], maxAge: 0 }));

  app.use((req, res) => res.status(404).json({ error: 'not found' }));

  // eslint-disable-next-line no-unused-vars
  app.use((error, req, res, next) => {
    const status = error.status || error.statusCode || 500;
    if (status >= 500 && status !== 503) console.error(error);
    res.status(status).json({ error: status >= 500 && status !== 503 ? 'server error' : error.message });
  });

  return app;
}

module.exports = { createApp, publicChannel };
